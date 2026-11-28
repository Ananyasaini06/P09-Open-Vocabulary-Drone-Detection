"""Evaluate the detectors with shared COCO matching and VisDrone class IDs."""
import argparse
from settings import load_config
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from dataset import annotations, paths


def truth_for(root, split, ids, names):
    truth = COCO()
    truth.dataset = {"info": {}, "images": [], "annotations": [], "categories": [
        {"id": i, "name": name} for i, name in enumerate(names, 1)
    ]}
    counts = Counter()
    for number, image_id in enumerate(ids, 1):
        image_path, label_path = paths(root, split, image_id)
        with Image.open(image_path) as image:
            width, height = image.size
        objects, ignored = annotations(label_path, width, height)
        counts.update(category for category, _ in objects)
        truth.dataset["images"].append({"id": number, "width": width, "height": height})
        regions = [(category, box, 0) for category, box in objects]
        regions += [(category, box, 1) for box in ignored for category in range(1, 11)]
        for category, box, crowd in regions:
            truth.dataset["annotations"].append({
                "id": len(truth.dataset["annotations"]) + 1, "image_id": number,
                "category_id": category, "bbox": box, "area": box[2] * box[3],
                "iscrowd": crowd,
            })
    truth.createIndex()
    return truth, counts


def operating_point(evaluation, threshold):
    tp = fp = fn = 0
    for item in evaluation.evalImgs:
        if item is None:
            continue
        active = (np.array(item["dtScores"]) >= threshold) & ~item["dtIgnore"][0]
        matched = item["dtMatches"][0] > 0
        true = int(np.count_nonzero(active & matched))
        tp += true
        fp += int(np.count_nonzero(active & ~matched))
        fn += int(np.count_nonzero(item["gtIgnore"] == 0)) - true
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else 0,
            "recall": tp / (tp + fn) if tp + fn else 0}


def measure(truth, prediction, ids, config):
    if [row["id"] for row in prediction["images"]] != ids:
        raise ValueError("Predictions must contain the exact ordered evaluation IDs.")
    detections = [
        {"image_id": number, "category_id": category, "score": score, "bbox": box}
        for number, row in enumerate(prediction["images"], 1)
        for category, score, box in row["detections"]
    ]
    if detections:
        predicted = truth.loadRes(detections)
    else:
        predicted = COCO()
        predicted.dataset = {**truth.dataset, "annotations": []}
        predicted.createIndex()
    evaluation = COCOeval(truth, predicted, "bbox")
    params = evaluation.params
    params.iouThrs = np.linspace(0.50, 0.95, 10)
    params.areaRng = [[0, 1e10]]
    params.areaRngLbl = ["all"]
    params.maxDets = [config["max_detections"]]
    evaluation.evaluate()
    evaluation.accumulate()
    precision = evaluation.eval["precision"][:, :, :, 0, 0]
    per_class = [
        float(values[values >= 0].mean()) if np.any(values >= 0) else None
        for values in precision[0].T
    ]
    per_class_strict = [
        float(values[values >= 0].mean()) if np.any(values >= 0) else None
        for values in (precision[:, :, index] for index in range(len(per_class)))
    ]
    valid = precision[precision >= 0]
    counts = operating_point(evaluation, config["operating_score"])
    return {
        "AP50": float(np.mean([value for value in per_class if value is not None])),
        "AP50_95": float(valid.mean()),
        **counts,
        "per_class": per_class,
        "per_class_strict": per_class_strict,
        "ms_per_image": prediction["ms_per_image"],
    }, evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["development", "held_out", "ablation"], required=True)
    parser.add_argument("--thresholds", type=Path)
    parser.add_argument("--probe", type=Path, help="Add alternate-size DINO A predictions to the development table.")
    parser.add_argument("--methods", nargs="+", required=True)
    args = parser.parse_args()
    config = load_config()
    setup = json.loads((args.output / "setup.json").read_text())
    print(f"Seed {setup['seed']}; split {args.split}")
    ids = setup["splits"][args.split]
    names = [name for name, _ in config["classes"]]
    truth, counts = truth_for(args.data_root, args.split, ids, names)
    if args.probe and args.split != "development":
        parser.error("Resolution probes are development-only.")
    rows = {}
    thresholds = json.loads(args.thresholds.read_text()) if args.thresholds else {}
    methods = [*args.methods, "A_224"] if args.probe else args.methods
    for method in methods:
        source_split = "held_out" if args.split == "ablation" and method == "A" else args.split
        source = args.probe if method == "A_224" else args.output / f"{source_split}_{method}.json"
        predictions = json.loads(source.read_text())
        if source_split != args.split:
            indexed = {row["id"]: row for row in predictions["images"]}
            predictions["images"] = [indexed[image_id] for image_id in ids]
            # The reused A latency is measured on the whole held-out set.
        threshold = thresholds.get("A" if method == "A_224" else method, config["operating_score"])
        metrics, _ = measure(truth, predictions, ids, {**config, "operating_score": threshold})
        if args.thresholds:
            metrics["score_threshold"] = threshold
        rows[method] = metrics
    with (args.output / f"{args.split}_main.csv").open("w", newline="") as output:
        columns = ["method", "AP50", "AP50_95", "precision", "recall", "tp", "fp", "fn", "ms_per_image"]
        if args.thresholds:
            columns.append("score_threshold")
        writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows({"method": key, **metrics} for key, metrics in rows.items())
    with (args.output / f"{args.split}_classes.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["class", "instances", *rows])
        for index, name in enumerate(names):
            writer.writerow([name, counts[index + 1], *(m["per_class"][index] for m in rows.values())])
    if args.thresholds:
        with (args.output / f"{args.split}_classes_ap50_95.csv").open("w", newline="") as output:
            writer = csv.writer(output, lineterminator="\n")
            writer.writerow(["class", "instances", *rows])
            for index, name in enumerate(names):
                writer.writerow([name, counts[index + 1], *(m["per_class_strict"][index] for m in rows.values())])


if __name__ == "__main__":
    main()
