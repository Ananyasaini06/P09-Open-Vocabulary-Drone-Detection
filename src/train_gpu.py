"""Train on local Colab storage and publish complete epoch snapshots to Drive."""
import argparse
import json
from pathlib import Path
import shutil

import torch
from ultralytics import YOLO

from dataset import make_yolo_dataset
from settings import load_config


def save_file(source, destination):
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    config = load_config()
    setup = json.loads((args.output / "setup.json").read_text())
    if setup["seed"] != config["seed"] or len(set(setup["splits"]["train"])) != config["train_images"]:
        raise ValueError("The saved training manifest does not match the seed or image count.")
    local = args.work.resolve()
    local.mkdir(parents=True, exist_ok=True)
    dataset = make_yolo_dataset(args.data_root, local / "dataset", setup["splits"],
                                [name for name, _ in config["classes"]])
    training = args.output / "training"
    batch_override = training / "batch_override.txt"
    batch = int(batch_override.read_text()) if batch_override.exists() else config["yolo_batch"]
    if batch not in {config["yolo_batch"], 8}:
        raise ValueError(f"Invalid training batch in Drive: {batch}")
    print(f"YOLO batch size: {batch}", flush=True)
    snapshots = training / "resume"
    snapshots.mkdir(parents=True, exist_ok=True)
    pointer = snapshots / "latest"
    previous = snapshots / pointer.read_text().strip() if pointer.exists() else None
    local_run = local / "yolov8n"
    local_weights = local_run / "weights"
    local_weights.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((previous / "state.json").read_text()) if previous else {}
    print(f"Seed {config['seed']}; completed epochs {metadata.get('epoch', 0)}", flush=True)

    if not metadata.get("finished"):
        if previous:
            for name in ("best.pt", "last.pt"):
                save_file(previous / name, local_weights / name)
            save_file(previous / "results.csv", local_run / "results.csv")
        elif (local_run / "results.csv").exists():
            shutil.rmtree(local_run)
            local_weights.mkdir(parents=True)

        def restore_stopper(trainer):
            for key, value in metadata.get("stopper", {}).items():
                setattr(trainer.stopper, key, value)

        def checkpoint(trainer):
            epoch = trainer.epoch + 1
            name = f"epoch_{epoch:02}"
            target = snapshots / name
            target.mkdir(exist_ok=True)
            for weight in (trainer.best, trainer.last):
                save_file(weight, target / weight.name)
            save_file(trainer.csv, target / "results.csv")
            stopper = trainer.stopper
            state = {"epoch": epoch, "finished": bool(trainer.stop), "stopper": {
                "best_epoch": int(stopper.best_epoch), "best_fitness": float(stopper.best_fitness),
                "possible_stop": bool(stopper.possible_stop)
            }}
            (target / "state.json").write_text(json.dumps(state))
            update = pointer.with_suffix(".tmp")
            update.write_text(name + "\n")
            update.replace(pointer)
            for older in sorted(snapshots.glob("epoch_*"))[:-2]:
                shutil.rmtree(older)
            print(f"Drive checkpoint saved after epoch {epoch}", flush=True)

        initial = local_weights / "last.pt" if previous else args.data_root / config["yolo_initial_checkpoint"]
        model = YOLO(str(initial))
        model.add_callback("on_pretrain_routine_end", restore_stopper)
        model.add_callback("on_model_save", checkpoint)
        if previous:
            saved = model.ckpt["train_args"]
            expected = {"epochs": config["yolo_epochs"], "patience": config["yolo_patience"],
                        "imgsz": config["yolo_image_size"], "seed": config["seed"]}
            if any(saved.get(key) != value for key, value in expected.items()):
                raise ValueError("The Drive checkpoint was trained with different settings. Keep it in its original run.")
            model.train(resume=True, device=0, batch=batch)
        else:
            model.train(
                data=str(dataset), project=str(local), name="yolov8n", exist_ok=True,
                epochs=config["yolo_epochs"], patience=config["yolo_patience"],
                imgsz=config["yolo_image_size"], batch=batch,
                device=0, seed=config["seed"], deterministic=True, workers=2,
                amp=True, plots=True, optimizer="AdamW", lr0=0.001,
            )

    latest = snapshots / pointer.read_text().strip()
    if not json.loads((latest / "state.json").read_text())["finished"]:
        raise RuntimeError("Training has not reached its stopping condition; rerun to resume.")
    destination = training / "yolov8n"
    weights = destination / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    for name in ("best.pt", "last.pt"):
        save_file(latest / name, weights / name)
    save_file(latest / "results.csv", destination / "results.csv")
    for plot in local_run.glob("*.png"):
        save_file(plot, destination / plot.name)


if __name__ == "__main__":
    try:
        main()
    except torch.cuda.OutOfMemoryError as error:
        print(f"CUDA out of memory: {error}", flush=True)
        raise SystemExit(42) from error
