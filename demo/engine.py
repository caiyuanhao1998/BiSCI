"""Local RGB-to-CASSI simulation for the released BiSCI checkpoints."""

import hashlib
import os
from contextlib import nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.request import urlopen

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image, ImageOps
from scipy.io import loadmat

from simulation.test_code import architecture

ROOT = Path(__file__).resolve().parents[1]
MASK = ROOT / "datasets/TSA_simu_data/mask.mat"
ZOO = ROOT / "simulation/test_code/model_zoo"
REVISION = "d7c8aaac7c5180dd6334edc602120b43afa5817c"
MASK_URL = (
    "https://raw.githubusercontent.com/TaoHuang95/DGSMP/"
    "ec5c6ca75428530dae4ef3609eea3ec6b20b525e/Simulation/Data/mask.mat"
)
MASK_DIGEST = "29f528668225484a833ddaacbe071166236f430277e000f876bc4ceda92b74c7"
MODELS = {
    "bisrnet": ("BiSRNet", architecture.BiSRNet),
    "btm": ("BTM", architecture.BTM),
    "bbcu": ("BBCU", architecture.BBCU),
    "reactnet": ("ReActNet", architecture.ReActNet),
    "irnet": ("IRNet", architecture.IRNet),
    "bireal": ("Bi-Real", architecture.BirealNet),
    "bnn": ("BNN", architecture.BNN),
    "biconnect": ("BiConnect", architecture.BiConnect),
}
# Band centers from visualization/show_simulation.m, in nanometers.
WAVELENGTHS = np.array(
    [
        453.5,
        457.5,
        462,
        466,
        471.5,
        476.5,
        481.5,
        487,
        492.5,
        498,
        504,
        510,
        516,
        522.5,
        529.5,
        536.5,
        544,
        551.5,
        558.5,
        567.5,
        575.5,
        584.5,
        594.5,
        604,
        614.5,
        625,
        636.5,
        648,
    ],
    dtype=np.float32,
)


def prepare_assets(keys):
    """Reuse the testing layout. Fetch only missing assets, before any inference."""
    if not MASK.is_file():
        MASK.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(MASK_URL, timeout=30) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != MASK_DIGEST:
            raise ValueError("The downloaded sensing mask failed its SHA-256 check.")
        with NamedTemporaryFile(dir=MASK.parent, delete=False) as tmp:
            tmp.write(data)
        os.replace(tmp.name, MASK)
    missing = [
        f"Simu_models/{key}.pth" for key in keys if not (ZOO / "Simu_models" / f"{key}.pth").is_file()
    ]
    if missing:
        if not (ZOO / "config.json").is_file():
            missing.append("config.json")
        snapshot_download(
            "CaiYuanhao/BiSCI",
            revision=REVISION,
            local_dir=ZOO,
            allow_patterns=missing,
            max_workers=4,
        )


def read_mask(path):
    mask = loadmat(path, variable_names=["mask"]).get("mask")
    if (
        mask is None
        or mask.shape != (256, 256)
        or not np.isfinite(mask).all()
        or mask.min() < 0
        or mask.max() > 1
        or not mask.any()
    ):
        raise ValueError("mask.mat must contain a nonempty 256 × 256 'mask' in [0, 1].")
    return np.ascontiguousarray(mask, dtype=np.float32)


def simulate_rgb(image):
    """Use the MST demo's normalized Gaussian basis and edge padding."""
    if image is None:
        raise ValueError("Choose an example or upload an RGB image.")
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((256, 256), Image.Resampling.LANCZOS)
    width, height = image.size
    top, left = (256 - height) // 2, (256 - width) // 2
    rgb = np.asarray(image, dtype=np.float32) / 255
    padded = np.pad(rgb, ((top, 256 - height - top), (left, 256 - width - left), (0, 0)), "edge")
    centers = np.array([610, 550, 460], dtype=np.float32)
    basis = np.exp(-0.5 * ((WAVELENGTHS[:, None] - centers) / 40) ** 2)
    basis /= basis.sum(axis=1, keepdims=True)
    return padded @ basis.T, (top, left, height, width)


def cassi_inputs(cube, mask):
    """BCHW tensors. Match the H and Mask settings in simulation/test_code."""
    b, n, h, w = cube.shape
    shifted = cube.new_zeros(b, n, h, w + 2 * (n - 1))
    for i in range(n):
        shifted[:, i, :, 2 * i : 2 * i + w] = cube[:, i] * mask[:, i]
    measurement = shifted.sum(dim=1)
    scaled = measurement / n * 2
    unshifted = torch.stack([scaled[:, :, 2 * i : 2 * i + w] for i in range(n)], dim=1)
    return measurement, unshifted


class Reconstructor:
    def __init__(self, device="auto"):
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda":
            if (self.device.index or 0) >= torch.cuda.device_count():
                raise ValueError(f"{device} is unavailable. Try --device cpu.")
            self.device = torch.device("cuda", self.device.index or 0)
            # Binary activations are sensitive to reduced precision.
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
        elif self.device.type != "cpu":
            raise ValueError("Use auto, cpu, cuda or cuda:N for --device.")
        # The upstream IRNet creates its quantization constants directly on CUDA.
        self.choices = [
            (label, key)
            for key, (label, _) in MODELS.items()
            if key != "irnet" or self.device.type == "cuda"
        ]
        self.key = self.model = None
        self.lock = Lock()

    def load(self, key):
        if key != self.key:
            path = ZOO / "Simu_models" / f"{key}.pth"
            weights = torch.load(path, map_location="cpu", weights_only=True)
            model = MODELS[key][1](stage=1, num_blocks=[1, 1, 1])
            model.load_state_dict({k.removeprefix("module."): v for k, v in weights.items()})
            self.model = model.eval().to(self.device)
            self.key = key
        return self.model

    @torch.inference_mode()
    def reconstruct(self, image, key):
        if key not in dict(self.choices).values():
            raise ValueError("Choose a model supported on this device.")
        hsi, bounds = simulate_rgb(image)
        context = torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext()
        with self.lock, context:
            prepare_assets([key])
            mask = read_mask(MASK)
            phi = torch.from_numpy(mask).to(self.device)[None, None].expand(1, 28, -1, -1)
            cube = torch.from_numpy(hsi).permute(2, 0, 1)[None].to(self.device).contiguous()
            measurement, inputs = cassi_inputs(cube, phi)
            output = self.load(key)(inputs, phi)
            if output.shape != cube.shape or not torch.isfinite(output).all():
                raise RuntimeError(f"Invalid reconstruction from {MODELS[key][0]}.")
            pred = output[0].permute(1, 2, 0).cpu().numpy()
        top, left, height, width = bounds
        crop = np.s_[top : top + height, left : left + width]
        return {
            "pred": pred[crop].copy(),
            "synthetic_hsi": hsi[crop].copy(),
            "measurement": measurement[0].cpu().numpy(),
            "mask": mask,
            "wavelengths_nm": WAVELENGTHS,
            "crop_top_left_height_width": bounds,
            "model": key,
        }
