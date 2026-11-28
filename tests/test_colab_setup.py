"""Exercise Colab setup decisions without CUDA or package installation."""
import json
from pathlib import Path
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from packaging.requirements import Requirement

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import bootstrap_colab


class TestBootstrap(unittest.TestCase):
    def test_colab_opencv_5_is_compatible_with_requirements(self):
        requirements = Path(__file__).resolve().parents[1] / "requirements-colab.txt"
        opencv, = (Requirement(line) for line in requirements.read_text().splitlines()
                   if line.startswith("opencv-python"))
        self.assertIn("5.0.0.93", opencv.specifier)
        self.assertTrue(bootstrap_colab.protected(opencv.name))

    def test_cuda_probe(self):
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True,
                                                      get_device_name=lambda index: "Tesla T4"),
                                version=SimpleNamespace(cuda="12.6"), __version__="test", tensor=Mock())
        vision = SimpleNamespace(ops=SimpleNamespace(nms=lambda *args: SimpleNamespace(tolist=lambda: [0])),
                                 __version__="test")
        with patch.dict(sys.modules, torch=torch, torchvision=vision):
            exec(bootstrap_colab.CUDA_PROBE, {})
            torch.cuda.get_device_name = lambda index: "NVIDIA L4"
            with self.assertRaisesRegex(SystemExit, "Select a T4"):
                exec(bootstrap_colab.CUDA_PROBE, {})
            torch.cuda.is_available = lambda: False
            with self.assertRaisesRegex(SystemExit, "CUDA is unavailable"):
                exec(bootstrap_colab.CUDA_PROBE, {})

    def test_failed_preflight_does_not_install(self):
        with patch.object(bootstrap_colab.subprocess, "run",
                          return_value=subprocess.CompletedProcess([], 1)) as run:
            with patch.object(sys, "argv", ["bootstrap_colab.py"]):
                with self.assertRaisesRegex(SystemExit, "T4 preflight failed"):
                    bootstrap_colab.main()
            self.assertEqual(run.call_count, 1)

    def test_demo_setup_accepts_cpu_and_uses_demo_requirements(self):
        with (patch.object(sys, "argv", ["bootstrap_colab.py", "--demo"]),
              patch.object(bootstrap_colab, "check_cuda") as cuda,
              patch.object(bootstrap_colab, "demo_requirements_ready", return_value=False),
              patch.object(bootstrap_colab, "install_dependencies") as install,
              patch.object(bootstrap_colab.subprocess, "run") as run):
            bootstrap_colab.main()
        cuda.assert_not_called()
        install.assert_called_once_with(demo=True)
        self.assertIn("import gradio", run.call_args.args[0][-1])

    def test_check_only_does_not_install(self):
        with patch.object(bootstrap_colab.subprocess, "run",
                          return_value=subprocess.CompletedProcess([], 0)) as run:
            with patch.object(sys, "argv", ["bootstrap_colab.py", "--check-only"]):
                bootstrap_colab.main()
            self.assertEqual(run.call_count, 1)

    def test_install_only_planned_project_dependencies(self):
        for name, installs, rejected in ((None, 1, False), ("pycocotools", 2, False),
                                         ("opencv-python", 2, False), ("torch", 1, True),
                                         ("NVIDIA_cudnn_cu12", 1, True), ("numpy", 1, True)):
            with self.subTest(package=name):
                def pip(args, **kwargs):
                    if "--report" in args:
                        report = Path(args[args.index("--report") + 1])
                        packages = [{"metadata": {"name": name}}] if name else []
                        report.write_text(json.dumps({"install": packages}))
                        constraints = Path(args[args.index("--constraint") + 1])
                        self.assertIn("torch==2.7.1+cu126", constraints.read_text())

                torch = SimpleNamespace(metadata={"Name": "torch"}, version="2.7.1+cu126")
                with patch.object(bootstrap_colab, "distributions", return_value=[torch]):
                    with patch.object(bootstrap_colab.subprocess, "run", side_effect=pip) as run:
                        if rejected:
                            with self.assertRaisesRegex(SystemExit, "protected packages"):
                                bootstrap_colab.install_dependencies()
                        else:
                            bootstrap_colab.install_dependencies()
                        self.assertEqual(run.call_count, installs)
