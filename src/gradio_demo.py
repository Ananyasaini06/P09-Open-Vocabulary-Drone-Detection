"""Compare saved P09 detectors locally or through a temporary Colab link."""
import argparse
from base64 import b64encode
from collections import Counter
import csv
from html import escape
from io import BytesIO
import json
import os
import shutil
from pathlib import Path
from time import perf_counter

# Both launch modes load weights from disk.
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  GRADIO_ANALYTICS_ENABLED="False", YOLO_AUTOINSTALL="False",
                  YOLO_OFFLINE="true")

import gradio as gr
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch

from infer import dino_predictor, yolo_predictor
from torchvision.ops import nms


def select_device(requested):
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        try:
            boxes = torch.tensor([[0., 0., 2., 2.]], device="cuda:0")
            nms(boxes, torch.ones(1, device="cuda:0"), 0.5).cpu()
            return "cuda:0"
        except (RuntimeError, OSError) as error:
            print(f"CUDA probe failed; using CPU: {error}", flush=True)
    return "cpu"


PROJECT = Path(__file__).resolve().parents[1]
METHOD_NAMES = {"yolo": "YOLOv8n", "A": "GroundingDINO · A (class names)",
                "B": "GroundingDINO · B (photo phrase)", "C": "GroundingDINO · C (drone-view phrase)"}
CSS = """
.gradio-container {max-width: 1320px !important;}
#p09-header {border-left: 5px solid #087f8c; padding: .9rem 1.15rem;
            background: var(--block-background-fill); border-radius: .6rem;}
#p09-header h1 {font-size: clamp(1.65rem, 4vw, 2.5rem); margin: .1rem 0 .5rem;}
#analyze {min-height: 3rem; font-weight: 650;}
.p09-panel {border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 14px !important;}
.p09-figure {margin: 0; background: #111927; border-radius: 8px; overflow: hidden;}
.p09-figure img {display: block; width: 100%; max-height: 540px; object-fit: contain;}
#p09-benchmark .p09-figure {background: white;}
.p09-placeholder {display: grid; place-items: center; min-height: 180px; padding: 1rem;
                  color: var(--body-text-color-subdued); border: 1px dashed var(--border-color-primary); border-radius: 8px;}
#p09-preview .p09-placeholder {min-height: 280px;}
#p09-samples button.p09-sample {min-height: 92px; align-items: end; color: white;
    border-color: #4a6379; background-size: cover; background-position: center;
    text-shadow: 0 1px 4px #000, 0 1px 2px #000; box-shadow: inset 0 -31px 15px -8px #000c;}
#p09-samples button.p09-sample:focus-visible {outline: 3px solid #1696a0; outline-offset: 2px;}
@media(max-width: 540px){.p09-panel {padding: 10px !important;} #p09-samples button.p09-sample {font-size:.75rem;}}
"""


def local_weights(run, cache):
    checkpoint = run / "training/yolov8n/weights/best.pt"
    dino = run / "models/grounding-dino-tiny"
    for path in (checkpoint, dino / "model.safetensors", dino / "config.json",
                 dino / "preprocessor_config.json", dino / "tokenizer.json"):
        if not path.is_file():
            raise FileNotFoundError(f"Missing saved model asset: {path}")
    if cache is None:
        return checkpoint, dino

    files = [(checkpoint, cache / "yolov8n-best.pt")]
    files.extend((source, cache / "grounding-dino-tiny" / source.name)
                 for source in sorted(dino.iterdir()) if source.is_file() and not source.name.startswith("."))
    for source, destination in files:
        info = source.stat()
        if destination.exists():
            saved = destination.stat()
            if (saved.st_size, saved.st_mtime_ns) == (info.st_size, info.st_mtime_ns):
                continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".partial")
        print(f"Staging {source.name} from Drive ({info.st_size / 1e6:.1f} MB)", flush=True)
        shutil.copy2(source, temporary)
        if temporary.stat().st_size != info.st_size:
            raise OSError(f"Incomplete cache copy of {source}")
        temporary.replace(destination)
    return cache / "yolov8n-best.pt", cache / "grounding-dino-tiny"


def benchmark_rows():
    with (PROJECT / "results/t4-v2/held_out_main.csv").open(newline="") as file:
        return [
            [METHOD_NAMES[row["method"]],
             *(f"{100 * float(row[key]):.2f}%" for key in ("AP50", "AP50_95", "precision", "recall")),
             f"{float(row['ms_per_image']):.1f}"]
            for row in csv.DictReader(file)
        ]


SAMPLES = (
    ("lodi-academy.jpg", "Lodi Academy"),
    ("morejarl.jpg", "Mørejarl waterfront"),
    ("sea-point.jpg", "Sea Point"),
)
EMPTY_PREVIEW = '<div class="p09-placeholder">Choose a sample or upload a drone image.</div>'
EMPTY_RESULT = '<div class="p09-placeholder">Run Analyze Image to see detections.</div>'


def image_data(image, *, png=False):
    """Embed image bytes so the browser never needs a Gradio file URL."""
    buffer = BytesIO()
    if png:
        image.save(buffer, format="PNG")
        media = "png"
    else:
        image.convert("RGB").save(buffer, format="JPEG", quality=90, optimize=True)
        media = "jpeg"
    return f"data:image/{media};base64," + b64encode(buffer.getvalue()).decode("ascii")


def image_markup(image, label, *, png=False):
    return (f'<figure class="p09-figure"><img src="{image_data(image, png=png)}" '
            f'alt="{escape(label, quote=True)}"></figure>')


def read_image(path):
    try:
        with Image.open(path) as source:
            if source.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Unsupported image format")
            if source.width * source.height > 40_000_000:
                raise ValueError("Image is larger than 40 megapixels")
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise gr.Error("Choose a readable JPG, PNG or WebP image under 40 megapixels.") from error
    image.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
    return image


def annotated(image, detections, color):
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=max(15, image.width // 68))
    for score, name, box in detections:
        draw.rectangle(box, outline="#101826", width=6)
        draw.rectangle(box, outline=color, width=3)
        label = f"{name} {score:.1%}"
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        width, height = right - left + 8, bottom - top + 6
        x = max(0, min(box[0], image.width - width))
        y = max(0, box[1] - height)
        draw.rectangle((x, y, x + width, y + height), fill="#101826")
        draw.text((x + 4, y + 3 - top), label, fill="#ffffff", font=font)
    return canvas


def result_panel(name, key):
    with gr.Column(min_width=280, elem_classes=["p09-panel"]):
        gr.Markdown(f"### {name}")
        panel = gr.HTML(EMPTY_RESULT, elem_id=f"p09-result-{key}")
        summary = gr.Markdown(elem_id=f"p09-summary-{key}")
        with gr.Accordion("Class counts and confidence scores", open=True):
            counts = gr.Dataframe(headers=["Class", "Count"], label="Counts by class",
                                  datatype=["str", "number"], interactive=False)
            scores = gr.Dataframe(headers=["Class", "Confidence %"], label="Individual detections",
                                  datatype=["str", "number"], interactive=False)
    return panel, summary, counts, scores


def build_app(run, device, cache=None):
    start = perf_counter()
    device = select_device(device)
    label = torch.cuda.get_device_name(0) if device == "cuda:0" else "CPU"
    print(f"P09 demo device: {label}", flush=True)
    config = json.loads((run / "config.json").read_text())
    checkpoint, dino_path = local_weights(run, cache)
    print(f"Model files ready ({perf_counter() - start:.1f}s). Loading YOLOv8n…", flush=True)
    os.environ["P09_DINO_PATH"] = str(dino_path)
    torch.set_num_threads(config["threads"])
    names = [name for name, _ in config["classes"]]
    yolo = yolo_predictor(checkpoint, config, device)
    print(f"YOLOv8n loaded ({perf_counter() - start:.1f}s total). Loading GroundingDINO…", flush=True)
    dino = dino_predictor(dino_path.parent, [(name, name) for name in names], config, device)
    print(f"Both detectors ready ({perf_counter() - start:.1f}s total).", flush=True)

    models = ((yolo, "YOLOv8n detections", "#33dcab"),
              (dino, "GroundingDINO detections", "#62e3ff"))

    def compare(image, confidence):
        if image is None:
            raise gr.Error("Choose a sample or upload a drone image, then select Analyze Image.")
        outputs = []
        for predict, title, color in models:
            began = perf_counter()
            try:
                boxes, scores, classes = (value.cpu().tolist() for value in predict(image))
            except (RuntimeError, ValueError) as error:
                print(f"{title}: {error}", flush=True)
                raise gr.Error(f"{title} could not run. Try a smaller image and check the runtime log.") from error
            elapsed_ms = (perf_counter() - began) * 1000
            selected = sorted(((score, names[category - 1], box)
                               for box, score, category in zip(boxes, scores, classes)
                               if score >= confidence), reverse=True)
            counts = Counter(name for _, name, _ in selected)
            outputs.extend((image_markup(annotated(image, selected, color), title),
                            f"**{len(selected)} detections** · **{elapsed_ms:.1f} ms**",
                            [list(row) for row in counts.most_common()],
                            [[name, round(score * 100, 2)] for score, name, _ in selected]))
        return outputs

    empty_results = [EMPTY_RESULT, "", [], []] * 2

    def select_image(path):
        image = read_image(path)
        return image, image_markup(image, "Selected drone image"), *empty_results

    sample_dir = PROJECT / "demo/samples"
    thumb_css = []
    for index, (filename, _) in enumerate(SAMPLES):
        with Image.open(sample_dir / filename) as source:
            thumb = source.convert("RGB")
        thumb.thumbnail((360, 220))
        # Background bytes avoid the proxy-sensitive Gradio file route.
        thumb_css.append(f'#p09-sample-{index} {{background-image: url("{image_data(thumb)}");}}')

    theme = gr.themes.Base(font=["system-ui", "sans-serif"], font_mono=["monospace"])
    with gr.Blocks(title="P09 · Drone Detection", theme=theme,
                   css=CSS + "\n".join(thumb_css), analytics_enabled=False) as app:
        gr.Markdown(f"# P09 · Drone object detection\n"
                    f"UCS532 Computer Vision · YOLOv8n and zero-shot GroundingDINO · {label}",
                    elem_id="p09-header")
        active_image = gr.State(None)
        with gr.Row():
            with gr.Column(scale=3, min_width=280, elem_classes=["p09-panel"]):
                gr.Markdown("### Input image")
                preview = gr.HTML(EMPTY_PREVIEW, elem_id="p09-preview")
            with gr.Column(scale=2, min_width=265, elem_classes=["p09-panel"]):
                gr.Markdown("### Select an aerial image")
                with gr.Row(elem_id="p09-samples"):
                    samples = [gr.Button(name, elem_id=f"p09-sample-{index}", elem_classes=["p09-sample"],
                                         min_width=74)
                               for index, (_, name) in enumerate(SAMPLES)]
                upload = gr.UploadButton("Upload drone image", file_types=[".jpg", ".jpeg", ".png", ".webp"])
                confidence = gr.Slider(config["score_floor"], 1, 0.20, step=0.001, label="Confidence cutoff")
                gr.Markdown("A higher cutoff hides lower-confidence boxes in both models.")
                with gr.Row():
                    button = gr.Button("Analyze Image", variant="primary", elem_id="analyze")
                    reset = gr.Button("Reset", elem_id="p09-reset")
        with gr.Row():
            panels = [*result_panel("YOLOv8n", "yolo"), *result_panel("GroundingDINO", "dino")]
        for sample, (filename, _) in zip(samples, SAMPLES):
            sample.click(lambda path=sample_dir / filename: select_image(path),
                         outputs=[active_image, preview, *panels], queue=False)
        upload.upload(select_image, upload, [active_image, preview, *panels], queue=False)
        button.click(compare, [active_image, confidence], panels, api_name="compare", concurrency_limit=1)
        reset.click(lambda: (None, EMPTY_PREVIEW, 0.20, *empty_results),
                    outputs=[active_image, preview, confidence, *panels], queue=False)
        with gr.Accordion("Benchmark results · t4-v2", open=True, elem_id="p09-benchmark"):
            gr.Markdown("These fixed metrics come from the **200-image held-out VisDrone validation experiment**. "
                        "The uploaded image has no mAP. Precision and recall use development-selected cutoffs, "
                        "and latency is the recorded T4 mean.")
            gr.Dataframe(benchmark_rows(), headers=["Detector / prompt", "mAP50", "mAP50–95",
                                                   "Precision", "Recall", "ms / image"], interactive=False)
            with gr.Row():
                for filename, title in (("per_class_ap.png", "Per-class AP50"),
                                        ("prompt_ap.png", "Three-prompt comparison")):
                    with gr.Column(min_width=280, elem_classes=["p09-panel"]):
                        gr.Markdown(f"### {title}")
                        with Image.open(PROJECT / "results/t4-v2" / filename) as chart:
                            gr.HTML(image_markup(chart, title, png=True))
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Downloaded Drive run directory.")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda:0"))
    parser.add_argument("--share", action="store_true", help="Create a temporary public Gradio link.")
    parser.add_argument("--open-browser", action="store_true")
    parser.add_argument("--cache-dir", type=Path, help="Optional local copy of Drive model assets.")
    args = parser.parse_args()
    app = build_app(args.run_dir.resolve(), args.device, args.cache_dir)
    print("Starting Gradio and requesting the public tunnel…" if args.share else "Starting local Gradio…", flush=True)
    app.launch(
        server_name="127.0.0.1", share=args.share, inbrowser=args.open_browser,
        show_error=True,
    )
