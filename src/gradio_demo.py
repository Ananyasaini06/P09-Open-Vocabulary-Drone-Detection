"""Compare saved P09 detectors locally or through a temporary Colab link."""
import argparse
import json
import os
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


def build_app(run, device):
    device = select_device(device)
    print(f"P09 demo device: {device}", flush=True)
    config = json.loads((run / "config.json").read_text())
    checkpoint = run / "training/yolov8n/weights/best.pt"
    dino_path = run / "models/grounding-dino-tiny"
    for file in (checkpoint, dino_path / "model.safetensors", dino_path / "config.json",
                 dino_path / "preprocessor_config.json", dino_path / "tokenizer.json"):
        if not file.is_file():
            raise FileNotFoundError(f"Missing local model asset: {file}")
    os.environ["P09_DINO_PATH"] = str(dino_path)
    torch.set_num_threads(config["threads"])
    names = [name for name, _ in config["classes"]]
    predictors = [
        yolo_predictor(checkpoint, config, device),
        dino_predictor(dino_path.parent, [(name, name) for name in names], config, device),
    ]

    print("Loaded YOLOv8n and GroundingDINO from local weights.", flush=True)

    def compare(image, confidence):
        if image is None:
            raise gr.Error("Upload a drone image first.")
        image = image.convert("RGB")
        panels, summaries = [], []
        for predict, color in zip(predictors, ("#34d399", "#67e8f9")):
            start = perf_counter()
            boxes, scores, classes = (value.cpu().tolist() for value in predict(image))
            elapsed_ms = (perf_counter() - start) * 1000
            panel = image.copy()
            draw = ImageDraw.Draw(panel)
            count = 0
            for box, score, category in zip(boxes, scores, classes):
                if score >= confidence:
                    count += 1
                    draw.rectangle(box, outline=color, width=2)
                    draw.text(box[:2], f"{names[category - 1]} {score:.2f}", fill=color,
                              stroke_width=2, stroke_fill="black")
            panels.append(panel)
            summaries.append(f"{count} detections · {elapsed_ms:.1f} ms")
        return panels[0], summaries[0], panels[1], summaries[1]

    theme = gr.themes.Base(font=["system-ui", "sans-serif"], font_mono=["monospace"])
    with gr.Blocks(title="P09 Drone Detection", theme=theme, analytics_enabled=False) as app:
        gr.Markdown("# P09 Drone Detection\nCompare saved YOLOv8n and GroundingDINO models on one image.")
        with gr.Row():
            image = gr.Image(type="pil", sources=["upload"], label="Drone image")
            with gr.Column():
                confidence = gr.Slider(minimum=config["score_floor"], maximum=1, value=0.20,
                                       step=0.001, label="Confidence cutoff")
                gr.Markdown("Counts use the same cutoff for both models. Time includes preprocessing and inference, excluding box drawing.")
                button = gr.Button("Compare models", variant="primary")
        with gr.Row():
            with gr.Column():
                yolo_image = gr.Image(label="YOLOv8n", interactive=False)
                yolo_stats = gr.Textbox(label="YOLOv8n counts and time", interactive=False)
            with gr.Column():
                dino_image = gr.Image(label="GroundingDINO · class names", interactive=False)
                dino_stats = gr.Textbox(label="GroundingDINO counts and time", interactive=False)
        samples = Path(__file__).resolve().parents[1] / "demo/samples"
        gr.Examples(examples=[[str(path)] for path in sorted(samples.glob("*.jpg"))],
                    inputs=[image], cache_examples=False, label="Aerial samples")
        button.click(compare, [image, confidence], [yolo_image, yolo_stats, dino_image, dino_stats],
                     api_name="compare", concurrency_limit=1)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Downloaded Drive run directory.")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda:0"))
    parser.add_argument("--share", action="store_true", help="Create a temporary public Gradio link.")
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    build_app(args.run_dir.resolve(), args.device).launch(
        server_name="127.0.0.1", share=args.share, inbrowser=args.open_browser,
        show_error=True,
    )
