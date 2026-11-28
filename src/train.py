"""Fine-tune the closed-set model using the training and development IDs."""
import argparse
import json
from pathlib import Path
import time

import torch
from ultralytics import YOLO

from dataset import make_yolo_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    config = json.loads(Path("configs/experiment.json").read_text())
    manifest = json.loads((args.output / "setup.json").read_text())
    torch.set_num_threads(config["threads"])
    print(f"Seed {config['seed']}; device {args.device}", flush=True)
    work = args.output.resolve() / "training"
    dataset = make_yolo_dataset(
        args.data_root, work / "dataset", manifest["splits"],
        [name for name, _ in config["classes"]],
    )
    model = YOLO(str(args.data_root / config["yolo_initial_checkpoint"]))
    def stop_after_budget(trainer):
        if trainer.epoch + 1 >= config["yolo_completed_epochs"]:
            trainer.stop = True

    model.add_callback("on_model_save", stop_after_budget)
    start = time.perf_counter()
    model.train(
        data=str(dataset), epochs=config["yolo_epochs"], imgsz=config["yolo_image_size"],
        batch=8, workers=0, device=args.device, seed=config["seed"], deterministic=True,
        project=str(work), name="yolov8n", exist_ok=True, plots=False, amp=False,
        optimizer="AdamW", lr0=0.001, warmup_epochs=0, close_mosaic=0,
    )
    print(f"Training wall seconds: {time.perf_counter() - start:.2f}", flush=True)


if __name__ == "__main__":
    main()
