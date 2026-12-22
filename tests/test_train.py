import tempfile
import unittest
from pathlib import Path

import helpers  # noqa: F401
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

    def test_missing_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(prune_checkpoints(Path(tmp) / "absent", None), 0)


if __name__ == "__main__":
    unittest.main()
