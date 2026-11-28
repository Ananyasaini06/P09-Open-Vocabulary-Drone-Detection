"""Freeze score thresholds from development data, using micro F1 at IoU 0.50."""
import argparse
import csv
import json
from pathlib import Path

from evaluate import measure, operating_point, truth_for
from settings import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = load_config()
    ids = json.loads((args.output / "setup.json").read_text())["splits"]["development"]
    truth, _ = truth_for(args.data_root, "development", ids, [name for name, _ in config["classes"]])
    thresholds = {}
    with (args.output / "development_thresholds.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["method", "threshold", "precision", "recall", "f1"])
        for method in ("yolo", "A", "B", "C"):
            predictions = json.loads((args.output / f"development_{method}.json").read_text())
            _, evaluation = measure(truth, predictions, ids, config)
            candidates = []
            for threshold in (0.001, 0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10,
                              0.15, 0.20, 0.25, 0.35, 0.50):
                result = operating_point(evaluation, threshold)
                tp, fp, fn = (result[key] for key in ("tp", "fp", "fn"))
                f1 = 2 * tp / max(1, 2 * tp + fp + fn)
                writer.writerow([method, threshold, result["precision"], result["recall"], f1])
                candidates.append((f1, threshold))
            thresholds[method] = max(candidates)[1]
    target = args.output / "thresholds.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(thresholds, indent=2) + "\n")
    temporary.replace(target)


if __name__ == "__main__":
    main()
