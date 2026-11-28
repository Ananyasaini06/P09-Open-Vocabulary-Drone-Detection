"""Run both detectors on a local image and draw high-confidence predictions."""
import argparse
from settings import load_config
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw
import torch

from infer import dino_predictor, yolo_predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("runs/p09/training/yolov8n/weights/best.pt"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runs/demo.jpg"))
    parser.add_argument("--thresholds", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    thresholds = json.loads(args.thresholds.read_text()) if args.thresholds else {}
    dino_path = Path(os.environ.get("P09_DINO_PATH", args.data_root / "grounding-dino-tiny"))
    config = load_config()
    torch.set_num_threads(config["threads"])
    if not (dino_path / "model.safetensors").is_file():
        parser.error("Place GroundingDINO's pinned model files in data/grounding-dino-tiny for offline use.")
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    names = [name for name, _ in config["classes"]]
    predictors = [
        ("GroundingDINO A", "A", dino_predictor(args.data_root, [(name, name) for name in names], config, args.device)),
        ("YOLOv8n", "yolo", yolo_predictor(args.weights, config, args.device)),
    ]
    board = Image.new("RGB", (2 * image.width, image.height + 28), "white")
    for panel, (name, method, predict) in enumerate(predictors):
        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)
        boxes, scores, classes = (values.cpu().tolist() for values in predict(image))
        for box, score, category in zip(boxes, scores, classes):
            if score >= thresholds.get(method, config["operating_score"]):
                draw.rectangle(box, outline="#39ff92", width=3)
                draw.text(box[:2], names[category - 1], fill="white", stroke_width=2, stroke_fill="black")
        x = panel * image.width
        board.paste(annotated, (x, 28))
        ImageDraw.Draw(board).text((x + 8, 7), name, fill="black")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    board.save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
