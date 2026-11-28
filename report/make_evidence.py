"""Build the paper's data tables from the committed T4 experiment CSVs."""
import csv
from pathlib import Path

report = Path(__file__).resolve().parent
run = report.parent / "results" / "t4-v2"

def rows(name):
    with (run / name).open() as stream:
        return list(csv.DictReader(stream))

def pct(value):
    return f"{float(value) * 100:.2f}"

def write(name, lines):
    (report / f"{name}.tex").write_text(
        "".join(" & ".join(line) + r" \\" + "\n" for line in lines) + r"\bottomrule" + "\n"
    )

names = {"yolo": "YOLOv8n", "A": "GroundingDINO A",
         "B": "GroundingDINO B", "C": "GroundingDINO C"}
write("main_rows", (
    [names[r["method"]], *[pct(r[k]) for k in ("AP50", "AP50_95", "precision", "recall")],
     r["score_threshold"], f'{float(r["ms_per_image"]):.1f}']
    for r in rows("held_out_main.csv")
))
strict = {r["class"]: r for r in rows("held_out_classes_ap50_95.csv")}
write("class_rows", (
    [r["class"], f'{int(r["instances"]):,}', *[pct(r[k]) for k in names],
     *[pct(strict[r["class"]][k]) for k in names]]
    for r in rows("held_out_classes.csv")
))
