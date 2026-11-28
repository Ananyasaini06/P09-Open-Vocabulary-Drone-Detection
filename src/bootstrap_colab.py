"""Prepare P09 dependencies without replacing Colab's working CUDA packages."""
import argparse
from pathlib import Path
import subprocess
import sys
import venv


CUDA_PROBE = """
import torch
import torchvision

available = torch.cuda.is_available()
print(f"torch.cuda.is_available() = {available}", flush=True)
if not available:
    raise SystemExit("CUDA is unavailable to this PyTorch build.")

boxes = torch.tensor([[0., 0., 2., 2.]], device="cuda")
scores = torch.tensor([1.], device="cuda")
keep = torchvision.ops.nms(boxes, scores, 0.5)
if keep.tolist() != [0]:
    raise RuntimeError("CUDA torchvision NMS returned an unexpected result")
print(f"{torch.cuda.get_device_name(0)} | torch {torch.__version__} | "
      f"torchvision {torchvision.__version__} | CUDA {torch.version.cuda}", flush=True)
"""


def check_cuda(python):
    return subprocess.run([str(python), "-c", CUDA_PROBE]).returncode == 0


def pip(python, *args):
    subprocess.run([str(python), "-m", "pip", "install", *args], check=True)


def environment(path, inherit):
    python = path / "bin" / "python"
    if not python.exists():
        venv.EnvBuilder(system_site_packages=inherit, with_pip=True).create(path)
    return python


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--python-path-file", type=Path, required=True)
    args = parser.parse_args()
    workspace = args.workspace / f"py{sys.version_info.major}{sys.version_info.minor}"
    workspace.mkdir(parents=True, exist_ok=True)
    python = environment(workspace / "colab", inherit=True)
    if not check_cuda(python):
        print("Colab's inherited PyTorch pair did not pass CUDA. Trying the official CUDA 12.6 wheels.", flush=True)
        python = environment(workspace / "cu126", inherit=False)
        if not check_cuda(python):
            pip(python, "--only-binary", ":all:",
                "--index-url", "https://pypi.org/simple",
                "--extra-index-url", "https://download.pytorch.org/whl/cu126",
                "torch==2.7.1+cu126", "torchvision==0.22.1+cu126")
        if not check_cuda(python):
            raise SystemExit("The installed CUDA pair failed verification. Confirm this runtime has an NVIDIA GPU and a compatible driver.")

    # Protect the already verified pair from dependency resolution for the project.
    versions = subprocess.check_output(
        [str(python), "-c", "from importlib.metadata import version; "
         "print('torch==' + version('torch')); print('torchvision==' + version('torchvision'))"],
        text=True,
    )
    constraints = workspace / "torch-constraints.txt"
    constraints.write_text(versions)
    requirements = Path(__file__).resolve().parents[1] / "requirements-colab.txt"
    pip(python, "--only-binary", ":all:", "--constraint", str(constraints), "--requirement", str(requirements))
    if not check_cuda(python):
        raise SystemExit("CUDA verification failed after installing project dependencies.")
    subprocess.run(
        [str(python), "-c", "import cv2, numpy, matplotlib, yaml; "
         "from ultralytics import YOLO; from pycocotools.cocoeval import COCOeval; "
         "from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor; "
         "from transformers.models.grounding_dino.modeling_grounding_dino import GroundingDinoForObjectDetection; "
         "print('P09 dependency imports passed')"],
        check=True,
    )
    args.python_path_file.write_text(str(python.absolute()) + "\n")


if __name__ == "__main__":
    main()
