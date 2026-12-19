"""Offline checks for the RGB simulation and the BiSCI demo's model inputs."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from scipy.io import savemat

from demo import engine
from simulation.test_code.utils import init_meas


class DemoTests(unittest.TestCase):
    def test_neutral_rgb_stays_flat_across_wavelengths_and_padding(self):
        cube, bounds = engine.simulate_rgb(Image.new("RGB", (512, 256), (128, 128, 128)))
        self.assertEqual(bounds, (64, 0, 128, 256))
        self.assertEqual(cube.shape, (256, 256, 28))
        self.assertEqual(cube.dtype, np.float32)
        np.testing.assert_allclose(cube, 128 / 255, atol=2e-7)

    def test_cassi_measurement_and_model_input_match_simulation_testing(self):
        cube = torch.rand((1, 28, 9, 256), generator=torch.Generator().manual_seed(42))
        mask = (cube > 0.5).float()
        measurement, inputs = engine.cassi_inputs(cube, mask)
        self.assertEqual(tuple(measurement.shape), (1, 9, 310))
        # The reference functions allocate CUDA buffers even for CPU inputs.
        with patch.object(torch.Tensor, "cuda", lambda tensor: tensor):
            torch.testing.assert_close(measurement, init_meas(cube, mask, "Y"))
            torch.testing.assert_close(inputs, init_meas(cube, mask, "H"))

    def test_existing_assets_are_reused_without_network_access(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            mask_path = root / "mask.mat"
            savemat(mask_path, {"mask": np.ones((256, 256))})
            (root / "Simu_models").mkdir()
            (root / "Simu_models/bisrnet.pth").touch()
            with (
                patch.object(engine, "MASK", mask_path),
                patch.object(engine, "ZOO", root),
                patch.object(engine, "urlopen") as fetch,
                patch.object(engine, "snapshot_download") as download,
            ):
                engine.prepare_assets(["bisrnet"])
                fetch.assert_not_called()
                download.assert_not_called()
            self.assertEqual(engine.read_mask(mask_path).dtype, np.float32)
            savemat(mask_path, {"mask": np.zeros((256, 256))})
            with self.assertRaisesRegex(ValueError, "mask.mat"):
                engine.read_mask(mask_path)

    def test_cpu_excludes_irnet_and_rejects_empty_input_before_download(self):
        engine_cpu = engine.Reconstructor("cpu")
        self.assertEqual({key for _, key in engine_cpu.choices}, set(engine.MODELS) - {"irnet"})
        with self.assertRaisesRegex(ValueError, "RGB image"):
            engine_cpu.reconstruct(None, "bisrnet")
