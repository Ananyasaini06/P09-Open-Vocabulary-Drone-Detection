"""Freeze VisDrone image IDs and expand the three prompt formats."""
import argparse
from settings import load_config
import json
import random
from pathlib import Path


def image_ids(split):
    images = sorted((split / "images").glob("*.jpg"))
    if not images:
        raise SystemExit(f"No JPEG images found in {split / 'images'}")
    for image in images:
        if not (split / "annotations" / f"{image.stem}.txt").is_file():
            raise SystemExit(f"Missing annotation for {image.name} in {split}")
    return [image.stem for image in images]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/setup.json"))
    args = parser.parse_args()
    config = load_config()
    train = image_ids(args.data_root / "VisDrone2019-DET-train")
    validation = image_ids(args.data_root / "VisDrone2019-DET-val")
    overlap = set(train) & set(validation)
    if overlap:
        raise SystemExit(f"Training and validation share {len(overlap)} image IDs.")

    seed = config["seed"]
    rng = random.Random(seed)
    rng.shuffle(train)
    random.Random(seed).shuffle(validation)
    development_count = config["development_images"]
    held_out_count = config["held_out_images"]
    if len(validation) < development_count + held_out_count:
        raise SystemExit("Validation split is too small. Adjust counts in the config.")
    splits = {
        "train": sorted(train[: config["train_images"]]),
        "development": sorted(validation[:development_count]),
        "held_out": sorted(validation[development_count:development_count + held_out_count]),
    }
    ablation_count = config["ablation_images"]
    if not 0 < ablation_count <= held_out_count:
        raise SystemExit("Ablation size must be positive and no larger than held-out.")
    splits["ablation"] = sorted(validation[development_count:development_count + ablation_count])
    if config.get("preserve_cpu_held_out"):
        if (len(train), len(validation)) != (6471, 548):
            raise ValueError("Expected the complete official VisDrone train and validation archives.")
        previous = json.loads(Path("results/setup.json").read_text())["splits"]
        held_out = previous["held_out"]
        if len(held_out) != held_out_count or not set(held_out).issubset(validation):
            raise ValueError("Published held-out IDs do not match the requested dataset.")
        held_ids = set(held_out)
        pool = [item for item in validation if item not in held_ids]
        splits["development"] = sorted(pool[:development_count])
        splits["held_out"] = held_out
        splits["ablation"] = held_out[:ablation_count]
    prompts = {
        name: {
            key: template.format(name=name, phrase=phrase)
            for key, template in config["prompt_formats"].items()
        }
        for name, phrase in config["classes"]
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps({
        "seed": seed, "splits": splits, "prompts": prompts
    }, indent=2) + "\n")
    temporary.replace(args.output)
    print(f"Seed {seed}")
    for split, ids in splits.items():
        print(f"{split}: {len(ids)} images")
    print(f"Saved split manifest and prompts to {args.output}")


if __name__ == "__main__":
    main()
