"""Smoke test duplicate matching and ignored-region handling without model weights."""
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from evaluate import measure, truth_for


class EvaluationTest(unittest.TestCase):
    def test_duplicate_and_ignore(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            split = root / "VisDrone2019-DET-val"
            (split / "images").mkdir(parents=True)
            (split / "annotations").mkdir()
            Image.new("RGB", (100, 100)).save(split / "images/example.jpg")
            (split / "annotations/example.txt").write_text(
                "0,0,10,10,1,1,0,0\n50,50,40,40,0,0,0,0\n80,0,5,5,1,11,0,0\n"
            )
            truth, counts = truth_for(root, "held_out", ["example"], list("abcdefghij"))
            prediction = {"images": [{"id": "example", "detections": [
                [1, 0.99, [0, 0, 10, 10]], [1, 0.70, [0, 0, 10, 10]],
                [2, 0.90, [57, 57, 10, 10]],
            ]}], "ms_per_image": 0}
            metrics, _ = measure(truth, prediction, ["example"], {"max_detections": 300, "operating_score": 0.25})
            self.assertEqual(dict(counts), {1: 1})
            self.assertEqual((metrics["tp"], metrics["fp"], metrics["fn"]), (1, 1, 0))
            self.assertAlmostEqual(metrics["AP50"], 1)
            self.assertEqual(metrics["precision"], 0.5)
            self.assertEqual(metrics["recall"], 1)


if __name__ == "__main__":
    unittest.main()
