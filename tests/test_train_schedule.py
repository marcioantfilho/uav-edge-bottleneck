import tempfile
import unittest
from pathlib import Path

import helpers  # noqa: F401
from sarbench.train.run import load_repo_config, scaled_schedule

DFINE_S = {"epochs": 132, "train_dataloader": {"dataset": {"transforms": {"policy": {"name": "stop_epoch", "epoch": 120}}},
                                               "collate_fn": {"stop_epoch": 120, "base_size_repeat": 20}}}
DEIMV2_S = {"epoches": 132, "flat_epoch": 64, "no_aug_epoch": 12,
            "train_dataloader": {"dataset": {"transforms": {"policy": {"epoch": [4, 64, 120]}}},
                                 "collate_fn": {"stop_epoch": 120, "mixup_epochs": [4, 64], "copyblend_epochs": [4, 120]}},
            "DEIMCriterion": {"matcher": {"matcher_change_epoch": 100}}}


class TestScaledSchedule(unittest.TestCase):

    def test_dfine_keeps_key_name_and_scales_milestones(self):
        overrides = scaled_schedule(DFINE_S, 72)
        self.assertEqual(overrides["epochs"], 72)
        self.assertNotIn("epoches", overrides)
        self.assertEqual(overrides["train_dataloader"]["dataset"]["transforms"]["policy"]["epoch"], 65)
        self.assertEqual(overrides["train_dataloader"]["collate_fn"], {"stop_epoch": 65})

    def test_deimv2_scales_every_milestone(self):
        overrides = scaled_schedule(DEIMV2_S, 60)
        self.assertEqual(overrides["epoches"], 60)
        self.assertEqual(overrides["flat_epoch"], 29)
        self.assertEqual(overrides["train_dataloader"]["dataset"]["transforms"]["policy"]["epoch"], [2, 29, 55])
        self.assertEqual(overrides["train_dataloader"]["collate_fn"],
                         {"stop_epoch": 55, "mixup_epochs": [2, 29], "copyblend_epochs": [2, 55]})
        self.assertEqual(overrides["no_aug_epoch"], 5)
        self.assertEqual(overrides["DEIMCriterion"]["matcher"]["matcher_change_epoch"], 45)

    def test_one_epoch_smoke_stays_in_range(self):
        overrides = scaled_schedule(DEIMV2_S, 1)
        self.assertEqual(overrides["train_dataloader"]["dataset"]["transforms"]["policy"]["epoch"], [0, 0, 1])
        self.assertEqual(overrides["no_aug_epoch"], 0)

    def test_includes_are_resolved_relative_to_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "include").mkdir()
            (root / "include" / "optimizer.yml").write_text("epochs: 72\nlr: 1\n")
            (root / "model").mkdir()
            (root / "model" / "s.yml").write_text("__include__: ['../include/optimizer.yml']\nepochs: 132\n")
            self.assertEqual(load_repo_config(root / "model" / "s.yml"), {"epochs": 132, "lr": 1})


if __name__ == "__main__":
    unittest.main()
