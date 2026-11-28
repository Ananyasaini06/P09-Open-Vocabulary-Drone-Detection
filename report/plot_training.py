"""Plot Ultralytics development metrics using the saved epoch CSV."""
import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

report = Path(__file__).resolve().parent
with (report.parent / "results/t4-v2/training_epochs.csv").open() as stream:
    history = list(csv.DictReader(stream))
epochs = [int(row["epoch"]) for row in history]
assert epochs == list(range(1, 41))

figure, ax = plt.subplots(figsize=(5.2, 2.85), layout="constrained")
for metric, label, color in (("mAP50", "mAP50", "#163b65"), ("mAP50-95", "mAP50–95", "#b85c27")):
    ax.plot(epochs, [100 * float(row[f"metrics/{metric}(B)"]) for row in history],
            label=label, color=color, linewidth=2)
ax.set(xlabel="Epoch", ylabel="Development AP (%)", xlim=(1, 40), ylim=(0, 30))
ax.set_xticks([1, 10, 20, 30, 40])
ax.grid(alpha=0.25)
ax.legend(frameon=False, loc="upper left")
figure.savefig(report / "figures/training_history.pdf", metadata={"CreationDate": None})
