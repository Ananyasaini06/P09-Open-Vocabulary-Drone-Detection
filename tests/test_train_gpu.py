"""Check YOLO configuration and Drive snapshot recovery without training."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import train_gpu


class TestTrainingSnapshots(unittest.TestCase):
    def test_fresh_and_resume_use_the_final_recipe(self):
        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / "configs/colab_t4.json").read_text())
        expected = {"epochs": 40, "patience": 10, "imgsz": 640, "seed": 532}
        with TemporaryDirectory() as directory:
            base = Path(directory)
            drive = base / "drive"
            drive.mkdir()
            work = base / "local"
            (drive / "setup.json").write_text(json.dumps(
                {"seed": 532, "splits": {"train": list(range(2000)), "development": []}}
            ))
            model = Mock()
            model.ckpt = {"train_args": expected}
            callbacks = {}
            model.add_callback.side_effect = callbacks.__setitem__

            def simulate_epoch(**kwargs):
                resuming = kwargs.get("resume", False)
                weights = work / "yolov8n/weights"
                results = work / "yolov8n/results.csv"
                if resuming:
                    self.assertEqual(kwargs, {"resume": True, "device": 0, "batch": 8})
                    self.assertEqual((weights / "last.pt").read_bytes(), b"last")
                    self.assertEqual(results.read_text(), "epoch\n1\n")
                else:
                    self.assertEqual(kwargs["batch"], 16)
                    self.assertEqual(kwargs["device"], 0)
                    for key, value in expected.items():
                        self.assertEqual(kwargs[key], value)
                stopper = SimpleNamespace(best_epoch=1, best_fitness=0.5, possible_stop=False)
                trainer = SimpleNamespace(epoch=int(resuming), best=weights / "best.pt",
                                          last=weights / "last.pt", csv=results,
                                          stop=resuming, stopper=stopper)
                callbacks["on_pretrain_routine_end"](trainer)
                trainer.best.write_bytes(b"best")
                trainer.last.write_bytes(b"last")
                results.write_text("epoch\n1\n2\n" if resuming else "epoch\n1\n")
                callbacks["on_model_save"](trainer)

            model.train.side_effect = simulate_epoch
            argv = ["train_gpu.py", "--data-root", str(base / "data"), "--output",
                    str(drive), "--work", str(work)]
            with patch.object(sys, "argv", argv), patch.object(train_gpu, "load_config", return_value=config):
                with patch.object(train_gpu, "make_yolo_dataset", return_value=work / "dataset.yaml"):
                    with patch.object(train_gpu, "YOLO", return_value=model) as yolo:
                        with self.assertRaisesRegex(RuntimeError, "rerun to resume"):
                            train_gpu.main()
                        yolo.assert_called_with(str(base / "data/yolov8n.pt"))
                        (drive / "training/batch_override.txt").write_text("8\n")
                        (work / "yolov8n/weights/last.pt").unlink()
                        train_gpu.main()
                        yolo.assert_called_with(str(work / "yolov8n/weights/last.pt"))
                        for name in ("best", "last"):
                            self.assertEqual((drive / f"training/yolov8n/weights/{name}.pt").read_bytes(),
                                             name.encode())
                        self.assertEqual((drive / "training/yolov8n/results.csv").read_text(), "epoch\n1\n2\n")
                        train_gpu.main()
                        self.assertEqual(model.train.call_count, 2)
