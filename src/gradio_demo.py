"""Compare saved P09 detectors locally or through a temporary Colab link."""
import argparse
from collections import Counter
import csv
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
from PIL import ImageDraw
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


def result_panel(name):
    with gr.Column(min_width=300):
        panel = gr.Image(label=name, interactive=False, height=330)
        summary = gr.Textbox(label=f"{name} · image summary", interactive=False)
        with gr.Accordion("Class counts and detection confidences", open=False):
            counts = gr.Dataframe(headers=["Class", "Count"], datatype=["str", "number"], interactive=False)
            scores = gr.Dataframe(headers=["Class", "Confidence %"], datatype=["str", "number"], interactive=False)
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

    def compare(image, confidence):
        if image is None:
            raise gr.Error("Select a sample or upload a drone image.")
        image = image.convert("RGB")
        outputs = []
        for predict, color in ((yolo, "#34d399"), (dino, "#67e8f9")):
            began = perf_counter()
            boxes, scores, classes = (value.cpu().tolist() for value in predict(image))
            elapsed_ms = (perf_counter() - began) * 1000
            panel = image.copy()
            draw = ImageDraw.Draw(panel)
            selected = sorted(((score, names[category - 1], box)
                               for box, score, category in zip(boxes, scores, classes)
                               if score >= confidence), reverse=True)
            for score, name, box in selected:
                draw.rectangle(box, outline=color, width=max(2, image.width // 450))
                draw.text(box[:2], f"{name} {score:.1%}", fill=color, stroke_width=2, stroke_fill="black")
            counts = Counter(name for _, name, _ in selected)
            outputs.extend((panel, f"{len(selected)} detections · {elapsed_ms:.1f} ms",
                            [list(row) for row in counts.most_common()],
                            [[name, round(score * 100, 2)] for score, name, _ in selected]))
        return outputs

    theme = gr.themes.Base(font=["system-ui", "sans-serif"], font_mono=["monospace"])
    with gr.Blocks(title="P09 · Drone Detection", theme=theme, css=CSS, analytics_enabled=False) as app:
        gr.Markdown(f"# P09 · Drone object detection\n"
                    f"UCS532 Computer Vision · YOLOv8n vs. zero-shot GroundingDINO · {label}",
                    elem_id="p09-header")
        with gr.Row():
            image = gr.Image(type="pil", sources=["upload"], label="Drone image", height=260)
            with gr.Column(min_width=280):
                confidence = gr.Slider(config["score_floor"], 1, 0.20, step=0.001, label="Confidence cutoff")
                gr.Markdown("The same cutoff filters both models. Counts and inference time are for this image.")
                button = gr.Button("Analyze Image", variant="primary", elem_id="analyze")
                gr.Examples(examples=[[str(path)] for path in sorted((PROJECT / "demo/samples").glob("*.jpg"))],
                            inputs=[image], cache_examples=False, label="Drone samples")
        with gr.Row():
            panels = [*result_panel("YOLOv8n"), *result_panel("GroundingDINO · class names")]
        button.click(compare, [image, confidence], panels, api_name="compare", concurrency_limit=1)
        with gr.Accordion("T4 benchmark", open=True):
            gr.Markdown("## Fixed benchmark · t4-v2\n"
                        "These scores are from 200 held-out VisDrone images. The slider does not change them. "
                        "Precision and recall use each method’s development-selected cutoff. Latency is the recorded T4 mean.")
            gr.Dataframe(benchmark_rows(), headers=["Detector / prompt", "mAP50", "mAP50–95",
                                                   "Precision", "Recall", "ms / image"], interactive=False)
            with gr.Row():
                gr.Image(str(PROJECT / "results/t4-v2/per_class_ap.png"), label="Held-out class AP50",
                         interactive=False, height=440)
                gr.Image(str(PROJECT / "results/t4-v2/prompt_ap.png"), label="Prompt template ablation",
                         interactive=False, height=440)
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
