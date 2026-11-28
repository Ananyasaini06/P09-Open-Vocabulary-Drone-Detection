"""Plot the shared detector comparison and prompt-study results."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def main(output):
    classes = read(output / "held_out_classes.csv")
    y = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(8.7, 5))
    for method, offset, label, color in (
        ("yolo", -0.18, "YOLOv8n", "#163b65"), ("A", 0.18, "GroundingDINO A", "#b85c27"),
    ):
        values = [100 * float(row[method]) if row[method] else np.nan for row in classes]
        ax.barh(y + offset, values, height=0.34, label=label, color=color)
    ax.set_yticks(y, [f"{row['class']} ({row['instances']})" for row in classes])
    ax.invert_yaxis()
    ax.set_xlabel("Held-out AP@0.50 (%)")
    ax.legend(frameon=False)
    ax.grid(axis="x", alpha=0.23)
    fig.tight_layout()
    fig.savefig(output / "per_class_ap.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.7, 4))
    x = np.arange(3)
    final_split = "ablation" if (output / "ablation_main.csv").exists() else "held_out"
    for split, offset, label, color in (
        ("development", -0.18, "Development", "#006961"), (final_split, 0.18, "Held-out ablation" if final_split == "ablation" else "Held-out", "#965128"),
    ):
        rows = read(output / f"{split}_main.csv")
        prompts = {row["method"]: row for row in rows}
        values = [100 * float(prompts[method]["AP50"]) for method in "ABC"]
        ax.bar(x + offset, values, width=0.34, label=label, color=color)
    ax.set_xticks(x, ["A · class name", "B · photo phrase", "C · drone phrase"])
    ax.set_ylabel("mAP@0.50 (%)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.23)
    fig.tight_layout()
    fig.savefig(output / "prompt_ap.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
