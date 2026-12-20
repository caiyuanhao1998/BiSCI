"""Run the local BiSCI Gradio demo from the repository root."""

import argparse
import logging
import os
from base64 import b64encode
from pathlib import Path
from tempfile import NamedTemporaryFile

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import torch
from PIL import Image, ImageOps
from scipy.io import savemat

from demo.display import DEFAULT_BAND, band_image, measurement_image, spectrum
from demo.engine import MODELS, ROOT, WAVELENGTHS, Reconstructor, prepare_assets

logger = logging.getLogger(__name__)
EXAMPLES = sorted((ROOT / "demo/examples/simulation").glob("scene_*.png"))
EMPTY_PLOT = '<div class="waiting">Reconstruct an image to compare spectra.</div>'


def project_header():
    """The badge artwork is bundled so the entire header works offline."""

    def image(name):
        data = (ROOT / "demo/badges" / f"{name}.svg").read_bytes()
        return f'<img src="data:image/svg+xml;base64,{b64encode(data).decode("ascii")}" alt="">'

    face = image("huggingface")
    resources = (
        ("BiSCI on GitHub", "https://github.com/caiyuanhao1998/BiSCI", image("github")),
        ("BiSCI on Zhihu", "https://zhuanlan.zhihu.com/p/668862020", image("zhihu")),
        ("BiSCI paper on arXiv", "https://arxiv.org/abs/2305.10299", image("arxiv")),
        (
            "Hugging Face Dataset",
            "https://huggingface.co/datasets/CaiYuanhao/MST",
            f"<span>{face}Hugging Face</span><span>Dataset</span>",
        ),
        (
            "BiSCI models on Hugging Face",
            "https://huggingface.co/CaiYuanhao/BiSCI",
            f"<span>{face}Hugging Face</span><span>models</span>",
        ),
        (
            "MST++ RGB-to-HSI demo",
            "https://huggingface.co/spaces/CaiYuanhao/MST-plus-plus",
            f"<span>{face}Demo</span><span>RGB-to-HSI</span>",
        ),
        (
            "MST SCI reconstruction demo",
            "https://huggingface.co/spaces/CaiYuanhao/MST",
            f"<span>{face}Demo</span><span>SCI Reconstruction</span>",
        ),
    )
    badges = "".join(
        f'<a href="{url}" title="{label}" aria-label="{label}" target="_blank" '
        f'rel="noopener noreferrer">{art}</a>'
        for label, url, art in resources
    )
    return f"""
    <header>
      <div class="brand">
        <span class="prism" aria-hidden="true"></span>
        <h1>BiSCI <span>· NeurIPS 2023</span></h1>
      </div>
      <nav aria-label="Project resources">{badges}</nav>
    </header>
    """


def discard(record):
    if record:
        Path(record["file"]).unlink(missing_ok=True)


def preview(record, band):
    label = f"{WAVELENGTHS[band]:g} nm  ·  Band {band + 1:02d}"
    return gr.update(value=band_image(record["pred"], band), label=label)


def build_demo(engine):
    gallery = {
        "interactive": False,
        "show_label": False,
        "height": "auto",
        "min_width": 0,
        "format": "png",
        "allow_preview": False,
        "preview": False,
        "show_share_button": False,
        "show_download_button": False,
        "show_fullscreen_button": False,
    }
    image = {
        "height": "var(--photo)",
        "format": "png",
        "elem_classes": "photo",
        "min_width": 0,
        "show_share_button": False,
        "show_download_button": True,
    }
    theme = gr.themes.Base(
        primary_hue="teal",
        neutral_hue="slate",
        font=("Inter", "system-ui", "sans-serif"),
        font_mono=("Consolas", "monospace"),
    ).set(
        body_background_fill="#f3f6f8",
        body_text_color="#152738",
        border_color_primary="#d7e0e6",
        button_primary_background_fill="#086c6b",
        button_primary_background_fill_hover="#075754",
        button_primary_text_color="white",
        block_shadow="none",
        block_radius="8px",
        button_large_radius="8px",
        layout_gap="12px",
    )
    with gr.Blocks(
        title="BiSCI · Spectral reconstruction",
        theme=theme,
        analytics_enabled=False,
        css_paths=ROOT / "demo/style.css",
        delete_cache=(3600, 3600),
    ) as demo:
        result = gr.State(None, time_to_live=3600, delete_callback=discard)
        band = gr.State(DEFAULT_BAND)
        pixel = gr.State(None)
        gr.HTML(project_header(), elem_id="masthead", padding=False)

        with gr.Row(elem_id="workspace"):
            with gr.Column(min_width=0, elem_classes="pane"):
                source = gr.Image(
                    value=str(EXAMPLES[7]),
                    label="RGB input",
                    type="pil",
                    sources=["upload"],
                    interactive=True,
                    elem_id="rgb",
                    **image,
                )
                gr.HTML(
                    "<b>Examples</b><span>Choose a scene or upload a photo</span>",
                    elem_classes="subtitle",
                    padding=False,
                )
                examples = gr.Gallery(
                    value=[(str(p), f"Scene {i:02d}") for i, p in enumerate(EXAMPLES, 1)],
                    columns=5,
                    rows=2,
                    object_fit="cover",
                    selected_index=7,
                    elem_id="examples",
                    **gallery,
                )
                with gr.Row(elem_id="options"):
                    model = gr.Dropdown(
                        choices=engine.choices,
                        value="bisrnet",
                        label="Model",
                        min_width=0,
                        elem_id="model",
                        filterable=False,
                    )
                    upload = gr.UploadButton("Upload RGB", file_types=["image"], min_width=0)
                with gr.Row(elem_id="actions"):
                    run = gr.Button("Reconstruct", variant="primary", min_width=0, elem_id="run")
                    clear = gr.Button("Clear", min_width=0, elem_id="clear")
                    save = gr.DownloadButton("Save .mat", interactive=False, min_width=0, elem_id="save")
            with gr.Column(min_width=0, elem_classes="pane"):
                measurement = gr.Image(
                    label="CASSI measurement",
                    interactive=False,
                    elem_id="measurement",
                    **image,
                )
                with gr.Row(elem_id="plot-heading"):
                    gr.HTML("<b>Spectrum</b>", padding=False)
                    reset = gr.Button("Reset to mean", size="sm", min_width=0, elem_id="mean")
                plot = gr.HTML(EMPTY_PLOT, elem_id="curve", padding=False)
            with gr.Column(min_width=0, elem_classes="pane"):
                output = gr.Image(
                    label="Reconstructed band",
                    interactive=False,
                    elem_id="preview",
                    **image,
                )
                gr.HTML(
                    "<b>Spectral bands</b><span>Click a pixel to see its spectrum</span>",
                    elem_classes="subtitle",
                    padding=False,
                )
                bands = gr.Gallery(
                    columns=7,
                    rows=4,
                    object_fit="contain",
                    elem_id="bands",
                    **gallery,
                )

        def reconstruct(photo, key, old):
            path = None
            try:
                data = engine.reconstruct(photo, key)
                # Keep one copy in Gradio's cache so it is also removed on shutdown.
                with NamedTemporaryFile(
                    prefix=f"bisci-{key}-", suffix=".mat", dir=save.GRADIO_CACHE, delete=False
                ) as f:
                    path = Path(f.name)
                    savemat(f.file, data)
                data["file"] = f.name
                tiles = [
                    (band_image(data["pred"], i), f"Band {i + 1:02d} · {w:g} nm")
                    for i, w in enumerate(WAVELENGTHS)
                ]
                if key == "bireal":
                    gr.Warning(
                        "The released Bi-Real checkpoint has a known reconstruction quality issue."
                    )
                response = (
                    data,
                    DEFAULT_BAND,
                    None,
                    measurement_image(data["measurement"]),
                    preview(data, DEFAULT_BAND),
                    tiles,
                    spectrum(data, DEFAULT_BAND),
                    gr.update(value=f.name, interactive=True),
                )
                discard(old)
                return response
            except Exception as exc:
                if path is not None:
                    path.unlink(missing_ok=True)
                logger.exception("Could not reconstruct the input")
                raise gr.Error(str(exc)) from exc

        def clear_result(old):
            discard(old)
            return (
                None,
                DEFAULT_BAND,
                None,
                None,
                gr.update(value=None, label="Reconstructed band"),
                None,
                EMPTY_PLOT,
                gr.update(value=None, interactive=False),
            )

        def select_scene(event: gr.SelectData):
            return str(EXAMPLES[event.index])

        def upload_photo(path):
            with Image.open(path) as photo:
                return ImageOps.exif_transpose(photo).convert("RGB")

        def select_band(data, xy, event: gr.SelectData):
            if data is None:
                return gr.skip()
            i = int(event.index)
            return preview(data, i), i, spectrum(data, i, xy)

        def inspect(data, i, event: gr.SelectData):
            if data is None:
                return gr.skip()
            x, y = event.index
            h, w = data["pred"].shape[:2]
            if not (0 <= x < w and 0 <= y < h):
                return gr.skip()
            return spectrum(data, i, (x, y)), (x, y)

        outputs = [result, band, pixel, measurement, output, bands, plot, save]
        serial = {"concurrency_id": "reconstruction", "concurrency_limit": 1}
        quick = dict(**serial, api_name=False, show_progress="hidden", trigger_mode="always_last")
        inference = run.click(
            reconstruct,
            [source, model, result],
            outputs,
            api_name="reconstruct",
            show_progress="minimal",
            **serial,
        )
        # Gradio clears the selection when a previously empty gallery receives images.
        inference.success(lambda: gr.update(selected_index=DEFAULT_BAND), outputs=bands, **quick)
        examples.select(select_scene, outputs=source, **quick)
        upload.upload(upload_photo, upload, source, **quick)
        gr.on([source.change, model.input], clear_result, result, outputs, **quick)
        clear.click(lambda: None, outputs=source, **quick)
        gr.on(
            [source.clear, source.upload, upload.upload, clear.click],
            lambda: gr.Gallery(selected_index=None),
            outputs=examples,
            **quick,
        )
        bands.select(select_band, [result, pixel], [output, band, plot], **quick)
        output.select(inspect, [result, band], [plot, pixel], **quick)
        reset.click(
            lambda data, i: (spectrum(data, i) if data else EMPTY_PLOT, None),
            [result, band],
            [plot, pixel],
            **quick,
        )
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7876)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--download-all", action="store_true", help="Fetch all demo assets and exit")
    args = parser.parse_args()
    if args.download_all:
        prepare_assets(MODELS)
        print("The simulation mask and all eight BiSCI checkpoints are ready.")
        return
    engine = Reconstructor(args.device)
    if engine.device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    build_demo(engine).queue(max_size=10).launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=False,
        show_api=False,
    )


if __name__ == "__main__":
    main()
