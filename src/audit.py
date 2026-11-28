"""Audit VisDrone labels and explain confidence effects using saved predictions."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image

from dataset import annotations, paths
from evaluate import measure, operating_point, truth_for
from settings import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-baseline", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = load_config()
    run = Path("results") if args.cpu_baseline else args.output
    setup = json.loads((run / "setup.json").read_text())
    names = [name for name, _ in config["classes"]]

    if args.cpu_baseline:
        ids = setup["splits"]["held_out"]
        with gzip.open(run / "predictions/held_out_yolo.json.gz", "rt") as file:
            predictions = json.load(file)
        truth, _ = truth_for(args.data_root, "held_out", ids, names)
        _, evaluation = measure(truth, predictions, ids, config)
        scores = np.array([score for row in predictions["images"] for _, score, _ in row["detections"]])
        print(f"Saved scores: median={np.median(scores):.5f}; max={max(scores):.5f}; above 0.25={(scores >= .25).sum()}")
        for threshold in [0.25, 0.10, 0.05, 0.01, 0.001]:
            print(threshold, operating_point(evaluation, threshold))
        return

    for split in ("train", "development"):
        summary = Counter()
        classes = Counter()
        for image_id in setup["splits"][split]:
            image_path, label_path = paths(args.data_root, split, image_id)
            with Image.open(image_path) as image:
                width, height = image.size
            objects, ignored = annotations(label_path, width, height)
            summary["ignored_regions"] += len(ignored)
            summary["images_without_targets"] += not objects
            for category, (x, y, w, h) in objects:
                assert 0 <= x < x + w <= width and 0 <= y < y + h <= height
                classes[names[category - 1]] += 1
                summary["objects_under_16px_after_640_resize"] += min(w, h) * 640 / max(width, height) < 16
        print(split, dict(summary), dict(classes))
        with (args.output / f"{split}_label_counts.csv").open("w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["class", "instances"])
            writer.writerows((name, classes[name]) for name in names)


if __name__ == "__main__":
    main()
