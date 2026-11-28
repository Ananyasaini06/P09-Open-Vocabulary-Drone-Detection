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


class TestDemoAssets(unittest.TestCase):
    def test_cache_reuses_complete_unchanged_model_files(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            root = Path(directory)
            run, cache = root / "run", root / "cache"
            for relative in ("training/yolov8n/weights/best.pt",
                             "models/grounding-dino-tiny/model.safetensors",
                             "models/grounding-dino-tiny/config.json",
                             "models/grounding-dino-tiny/preprocessor_config.json",
                             "models/grounding-dino-tiny/tokenizer.json"):
                file = run / relative
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(relative)
            best, dino = gradio_demo.local_weights(run, cache)
            self.assertEqual(best.read_text(), "training/yolov8n/weights/best.pt")
            self.assertTrue((dino / "model.safetensors").is_file())
            with patch.object(gradio_demo.shutil, "copy2", side_effect=AssertionError("unexpected recopy")):
                self.assertEqual(gradio_demo.local_weights(run, cache), (best, dino))

    def test_benchmark_reads_published_values(self):
        rows = gradio_demo.benchmark_rows()
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0][1:], ["22.41%", "12.54%", "56.29%", "39.12%", "23.9"])
        self.assertEqual(rows[1][1:], ["18.73%", "11.75%", "50.25%", "34.05%", "659.2"])


class TestInlineImages(unittest.TestCase):
    def test_markup_embeds_jpeg_and_escapes_labels(self):
        import base64
        import io
        import re

        from PIL import Image

        shown = gradio_demo.image_markup(Image.new("RGB", (40, 30)), '<Drone "sample">')
        self.assertIn('alt="&lt;Drone &quot;sample&quot;&gt;"', shown)
        data = re.search(r'data:image/jpeg;base64,([^"]+)', shown).group(1)
        with Image.open(io.BytesIO(base64.b64decode(data))) as decoded:
            self.assertEqual((decoded.format, decoded.size), ("JPEG", (40, 30)))
        self.assertIn("data:image/png;base64,", gradio_demo.image_markup(
            Image.new("RGB", (40, 30)), "chart", png=True
        ))

    def test_visible_boxes_change_the_pixels(self):
        from PIL import Image

        original = Image.new("RGB", (120, 100))
        result = gradio_demo.annotated(original, [(0.9, "car", (20, 35, 90, 80))], "#33dcab")
        self.assertNotEqual(original.getpixel((20, 55)), result.getpixel((20, 55)))
