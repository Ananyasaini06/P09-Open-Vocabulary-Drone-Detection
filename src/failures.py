"""Tabulate and illustrate a deterministic sample of held-out detections."""
import argparse
from settings import load_config
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from dataset import paths
from evaluate import measure, truth_for


def iou(first, second):
    x, y, w, h = first
    a, b, c, d = second
    overlap = max(0, min(x + w, a + c) - max(x, a)) * max(0, min(y + h, b + d) - max(y, b))
    return overlap / (w * h + c * d - overlap)


def cases_for(truth, evaluation, cutoff):
    results = []
    for item in evaluation.evalImgs:
        if item is None:
            continue
        image_id = item["image_id"]
        objects = [annotation for annotation in truth.imgToAnns[image_id] if not annotation["iscrowd"]]
        active_matches = set()
        for index, (det_id, score) in enumerate(zip(item["dtIds"], item["dtScores"])):
            if score < cutoff or item["dtIgnore"][0, index]:
                continue
            det = evaluation.cocoDt.anns[det_id]
            matched = int(item["dtMatches"][0, index])
            if matched:
                active_matches.add(matched)
                target = truth.anns[matched]
                kind = "correct"
            else:
                target = max(objects, key=lambda obj: iou(det["bbox"], obj["bbox"]), default=None)
                if target is None or iou(det["bbox"], target["bbox"]) < 0.5:
                    kind = "unmatched"
                elif target["category_id"] == det["category_id"]:
                    kind = "duplicate"
                else:
                    kind = "class confusion"
            results.append((image_id, kind, det, target))
        for target in objects:
            if target["category_id"] == item["category_id"] and target["id"] not in active_matches:
                results.append((image_id, "missed", None, target))
    return results


def label(annotation, names):
    return names[annotation["category_id"] - 1] if annotation else ""


def make_figure(examples, ids, names, destination):
    columns = 4
    width, height = 300, 192
    figure = Image.new("RGB", (columns * width, ((len(examples) + columns - 1) // columns) * height), "#eaf0f5")
    draw = ImageDraw.Draw(figure)
    font = ImageFont.load_default(size=15)
    small = ImageFont.load_default(size=13)
    for index, (method, image_id, kind, detection, target) in enumerate(examples):
        left, top = (index % columns) * width, (index // columns) * height
        draw.rectangle([left + 4, top + 4, left + width - 4, top + height - 4], fill="white")
        draw.text((left + 12, top + 10), f"{method} / {kind}", "#0f172a", font=font)
        draw.text((left + 12, top + 32), ids[image_id - 1], "#475569", font=small)
        boxes = [item["bbox"] for item in (target, detection) if item]
        xmin, ymin = min(b[0] for b in boxes), min(b[1] for b in boxes)
        xmax, ymax = max(b[0] + b[2] for b in boxes), max(b[1] + b[3] for b in boxes)
        scale = min(230 / (xmax - xmin), 84 / (ymax - ymin))
        for annotation, color in ((target, "#0369a1"), (detection, "#c2410c")):
            if annotation:
                x, y, w, h = annotation["bbox"]
                x = left + 30 + (x - xmin) * scale
                y = top + 58 + (y - ymin) * scale
                draw.rectangle([x, y, x + w * scale, y + h * scale], outline=color, width=3)
        draw.text((left + 12, top + 151), f"GT {label(target, names) or '-'}", "#0369a1", font=small)
        draw.text((left + 12, top + 168), f"PD {label(detection, names) or '-'}", "#c2410c", font=small)
    figure.save(destination)


def make_detection_figure(examples, data_root, ids, names, destination):
    # Downsample the source imagery before adding annotations.
    columns = 4
    width, height = 300, 227
    figure = Image.new("RGB", (columns * width, ((len(examples) + columns - 1) // columns) * height), "#eaf0f5")
    draw = ImageDraw.Draw(figure)
    small = ImageFont.load_default(size=14)
    for index, (method, image_id, kind, detection, target) in enumerate(examples):
        left, top = (index % columns) * width, (index // columns) * height
        image_path, _ = paths(data_root, "held_out", ids[image_id - 1])
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        original_width, original_height = image.size
        image.thumbnail((width - 14, 180))
        figure.paste(image, (left + 7, top + 29))
        scale_x, scale_y = image.width / original_width, image.height / original_height
        for annotation, color in ((target, "#59c6ff"), (detection, "#ff9d59")):
            if annotation:
                x, y, w, h = annotation["bbox"]
                xmin, ymin = left + 7 + x * scale_x, top + 29 + y * scale_y
                box = [xmin, ymin, xmin + w * scale_x, ymin + h * scale_y]
                draw.rectangle(box, outline=color, width=2)
        draw.text((left + 7, top + 7), f"{method} / {kind}", "#0f172a", font=small)
        draw.text((left + 7, top + 207), f"{label(target, names) or '-'} / {label(detection, names) or '-'}", "#0f172a", font=small)
    figure.save(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-image-preview", action="store_true")
    parser.add_argument("--thresholds", type=Path)
    args = parser.parse_args()
    config = load_config()
    setup = json.loads((args.output / "setup.json").read_text())
    print(f"Seed {setup['seed']}; held-out error analysis")
    ids = setup["splits"]["held_out"]
    names = [name for name, _ in config["classes"]]
    truth, _ = truth_for(args.data_root, "held_out", ids, names)
    thresholds = json.loads(args.thresholds.read_text()) if args.thresholds else {}
    examples = []
    cases = []
    for method in ("yolo", "A"):
        predictions = json.loads((args.output / f"held_out_{method}.json").read_text())
        _, evaluation = measure(truth, predictions, ids, config)
        results = cases_for(truth, evaluation, thresholds.get(method, config["operating_score"]))
        counts = Counter(kind for _, kind, _, _ in results)
        print(method, dict(counts))
        for kind, count in sorted(counts.items()):
            cases.append((method, kind, count))
        by_kind = defaultdict(list)
        seen = set()
        for row in results:
            image_id, kind, _, _ = row
            key = (image_id, kind)
            if key not in seen:
                seen.add(key)
                by_kind[kind].append(row)
        for kind in ("correct", "unmatched", "duplicate", "class confusion", "missed"):
            examples.extend((method, *row) for row in by_kind[kind][:3])
    with (args.output / "failure_counts.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["method", "type", "count"])
        writer.writerows(cases)
    with (args.output / "failure_examples.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["method", "image_id", "type", "prediction", "score", "prediction_box", "target", "target_box"])
        for method, image_id, kind, detection, target in examples:
            writer.writerow([
                method, ids[image_id - 1], kind, label(detection, names),
                detection["score"] if detection else "", detection["bbox"] if detection else "",
                label(target, names), target["bbox"] if target else "",
            ])
    if examples:
        make_figure(examples, ids, names, args.output / "failure_examples.png")
        if args.include_image_preview:
            make_detection_figure(examples, args.data_root, ids, names, args.output / "detection_preview.png")


if __name__ == "__main__":
    main()
