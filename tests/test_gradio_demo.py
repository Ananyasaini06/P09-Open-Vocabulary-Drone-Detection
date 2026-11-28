"""Verify GPU selection decisions without requiring a GPU."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import gradio_demo


class TestDemoDevice(unittest.TestCase):
    @patch.object(gradio_demo.torch.cuda, "is_available", return_value=False)
    def test_auto_cpu_without_cuda(self, cuda):
        self.assertEqual(gradio_demo.select_device("auto"), "cpu")

    @patch.object(gradio_demo.torch.cuda, "is_available", return_value=True)
    @patch.object(gradio_demo.torch, "tensor")
    @patch.object(gradio_demo.torch, "ones")
    def test_auto_uses_working_cuda_and_rejects_broken_kernels(self, *_):
        with patch.object(gradio_demo, "nms", return_value=Mock()):
            self.assertEqual(gradio_demo.select_device("auto"), "cuda:0")
        with patch.object(gradio_demo, "nms", side_effect=RuntimeError("no compatible kernel")):
            self.assertEqual(gradio_demo.select_device("auto"), "cpu")
