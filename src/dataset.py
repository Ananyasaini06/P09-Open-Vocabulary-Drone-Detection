"""Read VisDrone boxes and prepare the Ultralytics split."""
from pathlib import Path

from PIL import Image
import yaml


def paths(root, split, image_id):
    directory = root / ("VisDrone2019-DET-train" if split == "train" else "VisDrone2019-DET-val")
    return directory / "images" / f"{image_id}.jpg", directory / "annotations" / f"{image_id}.txt"


def annotations(label_path, width, height):
    objects = []
    ignored = []
    for line in label_path.read_text().splitlines():
        x, y, w, h, valid, category, *_ = map(int, line.rstrip(",").split(","))
        left, top = max(0, x), max(0, y)
        right, bottom = min(width, x + w), min(height, y + h)
        if right <= left or bottom <= top:
            continue
        box = [left, top, right - left, bottom - top]
        if valid and 1 <= category <= 10:
            objects.append((category, box))
        elif category == 0 or (not valid and 1 <= category <= 10):
            ignored.append(box)
    return objects, ignored


def make_yolo_dataset(root, work, splits, names):
    for split in ("train", "development"):
        images = work / "images" / split
        labels = work / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for image_id in splits[split]:
            image_path, label_path = paths(root, split, image_id)
            link = images / image_path.name
            if not link.exists():
                link.symlink_to(image_path.resolve())
            with Image.open(image_path) as image:
                width, height = image.size
            objects, _ = annotations(label_path, width, height)
            rows = []
            for category, (x, y, w, h) in objects:
                box = [(x + w / 2) / width, (y + h / 2) / height, w / width, h / height]
                rows.append(f"{category - 1} " + " ".join(f"{v:.8f}" for v in box))
            (labels / label_path.name).write_text("\n".join(rows))
        (work / f"{split}.txt").write_text(
            "".join(f"{images / (image_id + '.jpg')}\n" for image_id in splits[split])
        )
    config = work / "dataset.yaml"
    config.write_text(yaml.safe_dump({
        "path": str(work), "train": str(work / "train.txt"),
        "val": str(work / "development.txt"), "names": names
    }))
    return config
