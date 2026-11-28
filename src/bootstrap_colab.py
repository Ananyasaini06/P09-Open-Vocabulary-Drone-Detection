"""Verify Colab's existing T4 runtime and install only P09 dependencies."""
import argparse
from importlib.metadata import PackageNotFoundError, distributions, version
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


CUDA_PROBE = """
try:
    import torch
    import torchvision
except (ImportError, OSError, RuntimeError) as error:
    raise SystemExit(f"Colab's PyTorch and torchvision could not load: {error}")

available = torch.cuda.is_available()
print(f"torch.cuda.is_available() = {available}", flush=True)
if not available:
    raise SystemExit("CUDA is unavailable. In Colab, select Runtime → Change runtime type → T4 GPU.")
name = torch.cuda.get_device_name(0)
if "T4" not in name.split():
    raise SystemExit(f"Select a T4 GPU in Colab. The current GPU is {name}.")

try:
    boxes = torch.tensor([[0., 0., 2., 2.]], device="cuda:0")
    scores = torch.tensor([1.], device="cuda:0")
    if torchvision.ops.nms(boxes, scores, 0.5).tolist() != [0]:
        raise RuntimeError("Unexpected CUDA torchvision NMS result")
except (OSError, RuntimeError) as error:
    raise SystemExit(f"CUDA verification failed on {name}: {error}. Try a fresh Colab T4 runtime.")
print(f"{name} | torch {torch.__version__} | "
      f"torchvision {torchvision.__version__} | CUDA {torch.version.cuda}", flush=True)
"""

IMPORT_PROBE = """
import cv2
import matplotlib
import numpy
import pandas
import yaml
from huggingface_hub import snapshot_download
from PIL import Image
from pycocotools.cocoeval import COCOeval
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
from transformers.models.grounding_dino.modeling_grounding_dino import GroundingDinoForObjectDetection
from ultralytics import YOLO

print("P09 dependency imports passed")
"""


def check_cuda():
    if subprocess.run([sys.executable, "-c", CUDA_PROBE]).returncode:
        raise SystemExit("T4 preflight failed. The installed PyTorch stack was left intact.")


def normalized_name(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def protected(name):
    return name in {"torch", "torchvision", "torchaudio", "triton", "numpy"} or name.startswith(
        ("nvidia-", "opencv-", "pytorch-triton", "cuda-", "cupy-")
    )


def install_dependencies(demo=False):
    project = Path(__file__).resolve().parents[1]
    requirements = ["-r", str(project / "requirements-colab.txt")]
    if demo:
        requirements += ["-r", str(project / "requirements-demo.txt")]
    versions = {}
    for distribution in distributions():
        name = normalized_name(distribution.metadata["Name"])
        if protected(name):
            versions.setdefault(name, distribution.version)
    with TemporaryDirectory(prefix="p09-colab-setup-") as directory:
        constraints = Path(directory) / "constraints.txt"
        constraints.write_text("".join(f"{name}=={version}\n" for name, version in sorted(versions.items())))
        report = Path(directory) / "pip-plan.json"
        command = [sys.executable, "-m", "pip", "--disable-pip-version-check", "install",
                   "--only-binary", ":all:", "--constraint", str(constraints), *requirements]
        subprocess.run([*command, "--dry-run", "--report", str(report)], check=True)
        plan = json.loads(report.read_text())["install"]
        # A missing OpenCV wheel is allowed; existing NumPy/OpenCV versions stay constrained.
        forbidden = [item["metadata"]["name"] for item in plan
                     if protected(normalized_name(item["metadata"]["name"]))
                     and not normalized_name(item["metadata"]["name"]).startswith("opencv-")]
        if forbidden:
            raise SystemExit(f"Dependency resolution would install protected packages: {', '.join(forbidden)}.")
        if plan:
            subprocess.run(command, check=True)
        else:
            print("P09 dependencies are already installed.", flush=True)


def demo_requirements_ready():
    from packaging.requirements import Requirement

    project = Path(__file__).resolve().parents[1]
    for name in ("requirements-colab.txt", "requirements-demo.txt"):
        for line in (project / name).read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            requirement = Requirement(line)
            if requirement.marker and not requirement.marker.evaluate():
                continue
            try:
                if version(requirement.name) not in requirement.specifier:
                    return False
            except PackageNotFoundError:
                return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Check T4 and CUDA without invoking pip.")
    parser.add_argument("--demo", action="store_true", help="Install demo dependencies, accepting a CPU runtime.")
    args = parser.parse_args()
    if args.demo:
        imports = [sys.executable, "-c", IMPORT_PROBE + "\nimport gradio"]
        print("Checking demo dependencies…", flush=True)
        if demo_requirements_ready() and subprocess.run(imports).returncode == 0:
            print("Demo dependencies already work; skipping pip.", flush=True)
            return
        print("Setting up missing or incompatible demo dependencies…", flush=True)
        install_dependencies(demo=True)
        subprocess.run(imports, check=True)
        return
    check_cuda()
    if not args.check_only:
        install_dependencies()
        check_cuda()
        subprocess.run([sys.executable, "-c", IMPORT_PROBE], check=True)


if __name__ == "__main__":
    main()
