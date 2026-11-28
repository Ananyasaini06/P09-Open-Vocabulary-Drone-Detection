"""Run both detectors on a local image and draw high-confidence predictions."""
import argparse
import json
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
    args = parser.parse_args()
    config = json.loads(Path("configs/experiment.json").read_text())
    torch.set_num_threads(config["threads"])
    if not (args.data_root / "grounding-dino-tiny" / "model.safetensors").is_file():
        parser.error("Place GroundingDINO's pinned model files in data/grounding-dino-tiny for offline use.")
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    names = [name for name, _ in config["classes"]]
    predictors = [
        ("GroundingDINO A", dino_predictor(args.data_root, [(name, name) for name in names], config, "cpu")),
        ("YOLOv8n", yolo_predictor(args.weights, config, "cpu")),
    ]
    board = Image.new("RGB", (2 * image.width, image.height + 28), "white")
    for panel, (name, predict) in enumerate(predictors):
        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)
        boxes, scores, classes = (values.cpu().tolist() for values in predict(image))
        for box, score, category in zip(boxes, scores, classes):
            if score >= config["operating_score"]:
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
