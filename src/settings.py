"""Read the explicitly selected experiment configuration."""
import json
import os
from pathlib import Path


def load_config():
    return json.loads(Path(os.environ.get("P09_CONFIG", "configs/experiment.json")).read_text())
