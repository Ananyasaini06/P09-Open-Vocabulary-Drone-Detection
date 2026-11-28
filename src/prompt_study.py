"""Freeze class-wise prompt rankings on development and test them on held-out."""
import csv
from pathlib import Path
import sys


def read(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def main(output):
    dev = read(output / "development_classes.csv")
    held_path = output / "ablation_classes.csv"
    held = read(held_path if held_path.exists() else output / "held_out_classes.csv")
    with (output / "prompt_study.csv").open("w", newline="") as destination:
        writer = csv.writer(destination, lineterminator="\n")
        writer.writerow(["class", "development_instances", "held_out_instances",
                         "development_best", "development_worst", "held_out_best_AP50",
                         "held_out_worst_AP50", "status"])
        for earlier, later in zip(dev, held, strict=True):
            if earlier["class"] != later["class"]:
                raise ValueError("Class tables must share the same order.")
            prefix = [earlier["class"], earlier["instances"], later["instances"]]
            scores = [(float(earlier[prompt]), prompt) for prompt in "ABC" if earlier[prompt]]
            if min(int(earlier["instances"]), int(later["instances"])) < 20:
                writer.writerow([*prefix, "", "", "", "", "fewer than 20 instances in a split"])
            elif len(scores) != 3 or min(scores)[0] == max(scores)[0]:
                writer.writerow([*prefix, "", "", "", "", "development scores tied or unavailable"])
            else:
                ordered = sorted(scores)
                if ordered[0][0] == ordered[1][0] or ordered[-1][0] == ordered[-2][0]:
                    writer.writerow([*prefix, "", "", "", "", "development extremes tied"])
                else:
                    worst, best = ordered[0][1], ordered[-1][1]
                    writer.writerow([*prefix, best, worst, later[best], later[worst], "ranked"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
