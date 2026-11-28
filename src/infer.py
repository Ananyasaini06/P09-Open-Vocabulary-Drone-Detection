"""Save raw detector outputs for the common evaluator."""
import argparse
import json
from pathlib import Path
import time

from PIL import Image
import torch
from torchvision.ops import batched_nms

from dataset import paths


def yolo_predictor(checkpoint, config, device):
    from ultralytics import YOLO

    model = YOLO(str(checkpoint))

    def predict(image):
        output = model.predict(
            image, device=device, imgsz=config["yolo_image_size"], conf=config["score_floor"],
            iou=0.6, max_det=config["max_detections"], verbose=False,
        )[0].boxes
        return output.xyxy, output.conf, output.cls.long() + 1

    return predict


def dino_predictor(root, prompts, config, device):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    local = root / "grounding-dino-tiny"
    checkpoint = str(local) if local.is_dir() else config["grounding_dino_checkpoint"]
    options = {"revision": config["grounding_dino_revision"]} if not local.is_dir() else {}
    processor = AutoProcessor.from_pretrained(checkpoint, **options)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(checkpoint, **options).to(device).eval()

    # Score the class name inside each phrase. Context still enters the text encoder.
    caption = ""
    spans = []
    for name, prompt in prompts:
        start = len(caption) + prompt.index(name)
        spans.append((start, start + len(name)))
        caption += prompt + ". "
    offsets = processor.tokenizer(caption, return_offsets_mapping=True)["offset_mapping"]
    token_ids = [
        [index for index, (left, right) in enumerate(offsets) if left < end and right > start]
        for start, end in spans
    ]
    if any(not indices for indices in token_ids):
        raise ValueError(f"Missing class tokens in prompt: {caption}")

    print(f"DINO resize {config['dino_short_edge']}/{config['dino_long_edge']}; caption tokens {len(offsets)}", flush=True)

    @torch.inference_mode()
    def predict(image):
        width, height = image.size
        inputs = processor(
            images=image, text=caption, return_tensors="pt",
            size={"shortest_edge": config["dino_short_edge"], "longest_edge": config["dino_long_edge"]},
        ).to(device)
        use_bfloat16 = device == "cpu" and config["dino_cpu_bfloat16"]
        with torch.autocast("cpu", enabled=use_bfloat16):
            output = model(**inputs)
        probabilities = output.logits[0].float().sigmoid()
        phrase_scores = torch.stack([probabilities[:, ids].mean(1) for ids in token_ids], dim=1)
        scores, classes = phrase_scores.max(dim=1)
        x, y, w, h = output.pred_boxes[0].float().unbind(1)
        boxes = torch.stack([
            (x - w / 2).clamp(0, 1) * width, (y - h / 2).clamp(0, 1) * height,
            (x + w / 2).clamp(0, 1) * width, (y + h / 2).clamp(0, 1) * height,
        ], dim=1)
        keep = (scores >= config["score_floor"]) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes, scores, classes = boxes[keep], scores[keep], classes[keep] + 1
        indices = batched_nms(boxes, scores, classes, 0.6)[:config["max_detections"]]
        return boxes[indices], scores[indices], classes[indices]

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--method", choices=["yolo", "A", "B", "C"], required=True)
    parser.add_argument("--split", choices=["development", "held_out", "ablation"], required=True)
    args = parser.parse_args()
    config = json.loads(Path("configs/experiment.json").read_text())
    setup = json.loads((args.output / "setup.json").read_text())
    torch.set_num_threads(config["threads"])
    torch.manual_seed(config["seed"])
    print(f"Seed {config['seed']}; device {args.device}; method {args.method}; split {args.split}", flush=True)

    if args.method == "yolo":
        predict = yolo_predictor(
            args.output / "training/yolov8n/weights/best.pt", config, args.device
        )
    else:
        prompts = [(name, setup["prompts"][name][args.method]) for name, _ in config["classes"]]
        predict = dino_predictor(args.data_root, prompts, config, args.device)

    records = []
    elapsed = []
    print("Starting image inference", flush=True)
    for index, image_id in enumerate(setup["splits"][args.split]):
        image_path, _ = paths(args.data_root, args.split, image_id)
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        if index == 0:
            predict(image)
        start = time.perf_counter()
        boxes, scores, classes = (values.cpu().tolist() for values in predict(image))
        elapsed.append(time.perf_counter() - start)
        records.append({"id": image_id, "detections": [
            [category, score, [x1, y1, x2 - x1, y2 - y1]]
            for (x1, y1, x2, y2), score, category in zip(boxes, scores, classes)
            if x2 > x1 and y2 > y1
        ]})
        if index == 0 or (index + 1) % 10 == 0:
            print(f"Processed {index + 1} images; mean {sum(elapsed) / len(elapsed):.2f} s/image", flush=True)
    target = args.output / f"{args.split}_{args.method}.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps({
        "method": args.method, "images": records,
        "ms_per_image": 1000 * sum(elapsed) / len(elapsed),
    }) + "\n")
    temporary.replace(target)
    print(f"Saved {target}", flush=True)


if __name__ == "__main__":
    main()
