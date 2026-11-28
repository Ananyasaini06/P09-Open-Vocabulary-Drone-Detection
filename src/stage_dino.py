"""Persist the pinned pretrained weights and processor in the Drive run folder."""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

from settings import load_config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    config = load_config()
    snapshot_download(
        repo_id=config["grounding_dino_checkpoint"],
        revision=config["grounding_dino_revision"],
        local_dir=args.destination,
        allow_patterns=["*.json", "vocab.txt", "model.safetensors"],
    )
