import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import helpers  # noqa: F401
from sarbench.train import run
from sarbench.train.run import prune_checkpoints


class TestPruneCheckpoints(unittest.TestCase):

    def make_run(self, root: Path) -> Path:
        train = root / "train"
        for name in ("weights/best.pt", "weights/last.pt", "checkpoint0010.pth", "best_stg2.pth", "results.csv", "log.txt"):
            (train / name).parent.mkdir(parents=True, exist_ok=True)
            (train / name).write_bytes(b"x" * 10)
        return train

    def test_keeps_best_and_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            train = self.make_run(Path(tmp))
            freed = prune_checkpoints(train, train / "best_stg2.pth")
            self.assertEqual(freed, 30)
            left = sorted(str(path.relative_to(train)) for path in train.rglob("*") if path.is_file())
            self.assertEqual(left, ["best_stg2.pth", "log.txt", "results.csv"])

    def test_interrupted_run_keeps_no_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            train = self.make_run(Path(tmp))
            self.assertEqual(prune_checkpoints(train, None), 40)
            self.assertFalse(list(train.rglob("*.pt*")))

    def test_rfdetr_lightning_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            train = Path(tmp) / "train"
            train.mkdir()
            for name in ("checkpoint_9.ckpt", "last.ckpt", "checkpoint_best_total.pth", "metrics.csv"):
                (train / name).write_bytes(b"x" * 10)
            self.assertEqual(prune_checkpoints(train, train / "checkpoint_best_total.pth"), 20)
            self.assertEqual(sorted(path.name for path in train.iterdir()), ["checkpoint_best_total.pth", "metrics.csv"])

    def test_missing_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(prune_checkpoints(Path(tmp) / "absent", None), 0)


class TestFinishJob(unittest.TestCase):
    """--finish exports a run whose training ended; FP16 failures only stop models that run on the Jetson."""

    def make_run(self, root: Path) -> tuple[dict, Path]:
        run_dir = root / "union" / "frcnn_r50" / "s0"
        (run_dir / "train").mkdir(parents=True)
        best = run_dir / "train" / "best.pt"
        best.write_bytes(b"w" * 10)
        (run_dir / "train" / "last.pt").write_bytes(b"w" * 10)
        (run_dir / "model.onnx").write_bytes(b"old")  # left by the failed export
        job = {"tier": "A", "set": "union", "model": "frcnn_r50", "seed": 0, "id": "union/frcnn_r50/s0",
               "start": "2026-12-26T08:11:38-0300", "git_commit": "ca3a0e5"}
        (run_dir / "job.json").write_text(json.dumps(job))
        return {"runs_root": str(root), "keep_only_best_checkpoint": True}, best

    @staticmethod
    def fake_export(name, model_config, checkpoint, out_path):
        out_path.write_bytes(b"onnx")
        return out_path

    def finish(self, config, best, jetson):
        models = {"models": {"frcnn_r50": {"framework": "torchvision", "jetson": jetson}}}
        with mock.patch("sarbench.export.export_onnx.export", self.fake_export), \
             mock.patch.object(run, "edge_variants", side_effect=RuntimeError("element type changed")):
            return run.finish_job("union/frcnn_r50/s0", config, models, best)

    def test_accuracy_only_model_completes(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, best = self.make_run(Path(tmp))
            record = self.finish(config, best, jetson=False)
            run_dir = best.parent.parent
            done = json.loads((run_dir / "DONE").read_text())
            self.assertEqual(done["git_commit"], "ca3a0e5")
            self.assertIn("element type changed", done["onnx_fp16_error"])
            self.assertEqual((run_dir / "model.onnx").read_bytes(), b"onnx")
            self.assertEqual((run_dir / "failed_export" / "model.onnx").read_bytes(), b"old")
            self.assertEqual(sorted(path.name for path in (run_dir / "train").iterdir()), ["best.pt"])
            self.assertEqual(record["finished_by"], "run.py --finish (export after a failed export)")
            self.assertTrue((Path(tmp) / "runs.csv").exists())

    def test_jetson_model_still_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, best = self.make_run(Path(tmp))
            with self.assertRaises(RuntimeError):
                self.finish(config, best, jetson=True)
            self.assertFalse((best.parent.parent / "DONE").exists())

    def test_refuses_done_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, best = self.make_run(Path(tmp))
            (best.parent.parent / "DONE").write_text("{}")
            with self.assertRaises(SystemExit):
                self.finish(config, best, jetson=False)


if __name__ == "__main__":
    unittest.main()
