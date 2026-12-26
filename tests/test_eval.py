import json
import tempfile
import unittest
from pathlib import Path

import helpers
from sarbench.eval import evaluate, metrics
from sarbench.eval.bootstrap import bootstrap_ci, paired_bootstrap_diff
from sarbench.eval.matching import FP, IGNORED, TP, Rule, match_image


class TestMatching(unittest.TestCase):
    def test_iou_rule_duplicates_and_ignore(self):
        ground_truth = [(0, 0, 10, 10), (100, 100, 110, 110)]
        ignores = [(200, 200, 300, 300)]
        detections = [(0, 0, 10, 10), (1, 1, 10, 10), (210, 210, 220, 220), (500, 500, 510, 510)]
        record = match_image(1, "g", ground_truth, ignores, detections, [0.9, 0.8, 0.7, 0.6], Rule("iou", 0.5))
        self.assertEqual([kind for _, kind in record.detections], [TP, FP, IGNORED, FP])
        self.assertEqual(record.ground_truths[0][0], 0.9)
        self.assertEqual(record.ground_truths[1][0], -1.0)

    def test_point_rule(self):
        ground_truth = [(0, 0, 10, 10)]
        detections = [(2, 2, 8, 8), (0, 0, 9, 9), (11, 0, 12, 10), (30, 30, 40, 40)]
        record = match_image(1, "g", ground_truth, [], detections, [0.9, 0.8, 0.7, 0.6], Rule("point", 0.5, 1.5))
        self.assertEqual([kind for _, kind in record.detections], [TP, IGNORED, IGNORED, FP])

    def test_greedy_by_score(self):
        ground_truth = [(0, 0, 10, 10)]
        detections = [(0, 0, 9, 9), (0, 0, 10, 10)]
        record = match_image(1, "g", ground_truth, [], detections, [0.5, 0.9], Rule("iou", 0.5))
        self.assertEqual(record.ground_truths[0][0], 0.9)


class TestMetrics(unittest.TestCase):
    def sample_records(self):
        record_a = match_image(1, "a", [(0, 0, 10, 10), (20, 20, 30, 30)], [],
                        [(0, 0, 10, 10), (50, 50, 60, 60), (20, 20, 30, 30)], [0.9, 0.8, 0.7], Rule())
        record_b = match_image(2, "b", [(0, 0, 10, 10)], [], [(70, 70, 80, 80)], [0.6], Rule())
        return [record_a, record_b]

    def test_ap_hand_computed(self):
        average_precision = metrics.average_precision(self.sample_records())
        expected = (34 * 1.0 + 33 * (2 / 3)) / 101
        self.assertAlmostEqual(average_precision, expected, places=9)

    def test_ap_matches_pycocotools_when_available(self):
        try:
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval
        except ImportError:
            self.skipTest("pycocotools not installed")
        ground_truth = {"images": [{"id": 1, "width": 100, "height": 100}, {"id": 2, "width": 100, "height": 100}],
              "annotations": [{"id": 1, "image_id": 1, "bbox": [0, 0, 10, 10], "area": 100, "iscrowd": 0, "category_id": 1},
                              {"id": 2, "image_id": 1, "bbox": [20, 20, 10, 10], "area": 100, "iscrowd": 0, "category_id": 1},
                              {"id": 3, "image_id": 2, "bbox": [0, 0, 10, 10], "area": 100, "iscrowd": 0, "category_id": 1}],
              "categories": [{"id": 1, "name": "person"}]}
        detections = [{"image_id": 1, "bbox": [0, 0, 10, 10], "score": .9, "category_id": 1},
              {"image_id": 1, "bbox": [50, 50, 10, 10], "score": .8, "category_id": 1},
              {"image_id": 1, "bbox": [20, 20, 10, 10], "score": .7, "category_id": 1},
              {"image_id": 2, "bbox": [70, 70, 10, 10], "score": .6, "category_id": 1}]
        coco = COCO()
        coco.dataset = ground_truth
        coco.createIndex()
        coco_eval = COCOeval(coco, coco.loadRes(detections), "bbox")
        coco_eval.params.iouThrs = [0.5]
        coco_eval.params.areaRng = [[0, 1e10]]
        coco_eval.params.areaRngLbl = ["all"]
        coco_eval.params.maxDets = [100]
        coco_eval.evaluate()
        coco_eval.accumulate()
        reference_ap = float(coco_eval.eval["precision"][0, :, 0, 0, 0].mean())
        self.assertAlmostEqual(metrics.average_precision(self.sample_records()), reference_ap, places=6)

    def test_thresholds(self):
        records = self.sample_records()
        result = metrics.at_threshold(records, 0.7)
        self.assertEqual((result["tp"], result["fp"]), (2, 1))
        self.assertAlmostEqual(result["recall"], 2 / 3)
        self.assertAlmostEqual(result["fa_per_frame"], 0.5)
        self.assertEqual(metrics.threshold_max_f1(records), 0.7)
        self.assertEqual(metrics.threshold_for_fa(records, 0.5), 0.7)
        self.assertEqual(metrics.threshold_for_fa(records, 0.0), 0.9)
        self.assertEqual(metrics.threshold_for_fa(records, 2.0), 0.6)

    def test_bootstrap(self):
        records = self.sample_records()
        interval = bootstrap_ci(records, lambda sample: metrics.at_threshold(sample, 0.7)["recall"], n_resamples=200, seed=1)
        self.assertLessEqual(interval["lo"], interval["point"])
        self.assertGreaterEqual(interval["hi"], interval["point"])
        self.assertEqual(interval["n_groups"], 2)
        difference = paired_bootstrap_diff(records, records, metrics.average_precision, n_resamples=50)
        self.assertEqual((difference["lo"], difference["hi"], difference["point"]), (0.0, 0.0, 0.0))


class TestEvaluateCli(unittest.TestCase):
    def test_end_to_end(self):
        ground_truth = {"images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 100, "group": "L1"},
                         {"id": 2, "file_name": "b.jpg", "width": 100, "height": 100, "group": "L2"}],
              "annotations": [{"id": 1, "image_id": 1, "bbox": [0, 0, 10, 10], "iscrowd": 0, "category_id": 1},
                              {"id": 2, "image_id": 2, "bbox": [0, 0, 10, 10], "iscrowd": 0, "category_id": 1},
                              {"id": 3, "image_id": 2, "bbox": [50, 50, 40, 40], "iscrowd": 1, "category_id": 1}],
              "categories": [{"id": 1, "name": "person"}]}
        pred = {"predictions": [{"image_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9},
                                {"image_id": 2, "bbox": [60, 60, 5, 5], "score": 0.8},
                                {"image_id": 2, "bbox": [80, 0, 5, 5], "score": 0.3}]}
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir = Path(tmp_dir)
            (tmp_dir / "gt.json").write_text(json.dumps(ground_truth))
            (tmp_dir / "pred.json").write_text(json.dumps(pred))
            exit_code = evaluate.main(["--gt", str(tmp_dir / "gt.json"), "--pred", str(tmp_dir / "pred.json"), "--val-gt",
                                str(tmp_dir / "gt.json"), "--val-pred", str(tmp_dir / "pred.json"), "--boot", "50",
                                "--out", str(tmp_dir / "m.json")])
            self.assertEqual(exit_code, 0)
            metrics_out = json.loads((tmp_dir / "m.json").read_text())
            best_point = metrics_out["rules"]["iou0.5"]["operating_points"]["max_f1"]
            self.assertEqual(best_point["threshold"], 0.9)
            self.assertAlmostEqual(best_point["recall"], 0.5)
            self.assertEqual(best_point["fp"], 0)
            with self.assertRaises(SystemExit):
                evaluate.main(["--gt", str(tmp_dir / "gt.json"), "--pred", str(tmp_dir / "pred.json"), "--val-gt",
                               str(tmp_dir / "gt.json"), "--val-pred", str(tmp_dir / "pred.json"), "--out", str(tmp_dir / "m.json")])



def _one_person_frames(first_id: int, n_frames: int, detections_per_frame: list[tuple[str, float]], group: str):
    """Frames with one person at (0, 0, 10, 10); each detection is ("hit", score) on the person or ("miss", score) elsewhere."""
    images, annotations, predictions = [], [], []
    for image_id in range(first_id, first_id + n_frames):
        images.append({"id": image_id, "file_name": f"{image_id}.jpg", "width": 100, "height": 100, "group": f"{group}{image_id}"})
        annotations.append({"id": image_id, "image_id": image_id, "bbox": [0, 0, 10, 10], "iscrowd": 0, "category_id": 1})
        for kind, score in detections_per_frame:
            predictions.append({"image_id": image_id, "bbox": [0, 0, 10, 10] if kind == "hit" else [60, 60, 10, 10], "score": score})
    return {"images": images, "annotations": annotations, "categories": [{"id": 1, "name": "person"}]}, {"predictions": predictions}


def _records(ground_truth: dict, predictions: dict) -> list:
    by_image = {}
    for prediction in predictions["predictions"]:
        by_image.setdefault(prediction["image_id"], []).append(prediction)
    result = []
    for image in ground_truth["images"]:
        boxes = [(0, 0, 10, 10)]
        found = by_image.get(image["id"], [])
        detections = [(p["bbox"][0], p["bbox"][1], p["bbox"][0] + p["bbox"][2], p["bbox"][1] + p["bbox"][3]) for p in found]
        result.append(match_image(image["id"], image["group"], boxes, [], detections, [p["score"] for p in found], Rule()))
    return result


class TestMacroThresholds(unittest.TestCase):
    """A model trained on several datasets gets one threshold from all their validation sets, each set weighing the same."""

    def big_and_small(self):
        # big set: 20 frames, the person found at 0.9 and a false alarm at 0.5 -> best alone at 0.9
        # small set: 2 frames, the person found only at 0.4 -> best alone at 0.4
        big = _records(*_one_person_frames(1, 20, [("hit", 0.9), ("miss", 0.5)], "b"))
        small = _records(*_one_person_frames(100, 2, [("hit", 0.4)], "s"))
        return big, small

    def test_one_set_is_the_plain_rule(self):
        records = TestMetrics().sample_records()
        self.assertEqual(metrics.threshold_max_f1_macro([records]), metrics.threshold_max_f1(records))
        for target in (0.0, 0.5, 2.0):
            self.assertEqual(metrics.threshold_for_fa_macro([records], target), metrics.threshold_for_fa(records, target))

    def test_identical_sets_give_the_plain_rule(self):
        records = TestMetrics().sample_records()
        self.assertEqual(metrics.threshold_max_f1_macro([records, records]), metrics.threshold_max_f1(records))
        for target in (0.0, 0.5, 2.0):
            self.assertEqual(metrics.threshold_for_fa_macro([records, records], target), metrics.threshold_for_fa(records, target))

    def test_each_set_weighs_the_same(self):
        big, small = self.big_and_small()
        self.assertEqual(metrics.threshold_max_f1(big + small), 0.9)   # pooled: the big set decides
        self.assertEqual(metrics.threshold_max_f1_macro([big, small]), 0.4)
        self.assertAlmostEqual(metrics.macro_f1_at([big, small], 0.4), (2 / 3 + 1.0) / 2)

    def test_matches_brute_force(self):
        import random
        generator = random.Random(3)
        sets = []
        for set_index, n_frames in enumerate((15, 4, 9)):
            frames = []
            for frame in range(n_frames):
                detections = [("hit" if generator.random() < 0.6 else "miss", round(generator.random(), 2)) for _ in range(3)]
                frames.append(_records(*_one_person_frames(1000 * set_index + frame, 1, detections, f"s{set_index}"))[0])
            sets.append(frames)
        candidates = sorted({score for records in sets for record in records for score, kind in record.detections if kind != IGNORED},
                            reverse=True)
        best_threshold, best_f1 = 1.0, -1.0
        for threshold in candidates:
            if metrics.macro_f1_at(sets, threshold) > best_f1 + 1e-12:
                best_threshold, best_f1 = threshold, metrics.macro_f1_at(sets, threshold)
        self.assertEqual(metrics.threshold_max_f1_macro(sets), best_threshold)
        for target in (0.0, 0.3, 0.8, 5.0):
            within = [threshold for threshold in candidates
                      if sum(metrics.at_threshold(records, threshold)["fa_per_frame"] for records in sets) / len(sets) <= target]
            self.assertEqual(metrics.threshold_for_fa_macro(sets, target), min(within) if within else float("inf"))

    def test_operating_threshold_cli(self):
        from sarbench.eval import operating
        big_truth, big_pred = _one_person_frames(1, 20, [("hit", 0.9), ("miss", 0.5)], "b")
        small_truth, small_pred = _one_person_frames(100, 2, [("hit", 0.4)], "s")
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir = Path(tmp_dir)
            paths = {}
            for name, payload in {"big_gt": big_truth, "big_pred": big_pred, "small_gt": small_truth, "small_pred": small_pred}.items():
                paths[name] = tmp_dir / f"{name}.json"
                paths[name].write_text(json.dumps(payload))
            self.assertEqual(operating.main(["--val-gt", str(paths["big_gt"]), str(paths["small_gt"]), "--val-pred",
                                             str(paths["big_pred"]), str(paths["small_pred"]), "--out", str(tmp_dir / "t.json")]), 0)
            result = json.loads((tmp_dir / "t.json").read_text())
            self.assertEqual(result["threshold"], 0.4)
            self.assertAlmostEqual(result["val"]["macro"]["f1"], (2 / 3 + 1.0) / 2)

    def test_evaluate_and_compare_with_two_validation_sets(self):
        from sarbench.eval import compare
        big_truth, big_pred = _one_person_frames(1, 20, [("hit", 0.9), ("miss", 0.5)], "b")
        small_truth, small_pred = _one_person_frames(100, 2, [("hit", 0.4)], "s")
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir = Path(tmp_dir)
            paths = {}
            for name, payload in {"big_gt": big_truth, "big_pred": big_pred, "small_gt": small_truth, "small_pred": small_pred}.items():
                paths[name] = tmp_dir / f"{name}.json"
                paths[name].write_text(json.dumps(payload))
            exit_code = evaluate.main(["--gt", str(paths["big_gt"]), "--pred", str(paths["big_pred"]),
                                       "--val-gt", str(paths["big_gt"]), str(paths["small_gt"]),
                                       "--val-pred", str(paths["big_pred"]), str(paths["small_pred"]),
                                       "--rules", "iou0.5", "--fa-targets", "--boot", "0", "--out", str(tmp_dir / "m.json")])
            self.assertEqual(exit_code, 0)
            point = json.loads((tmp_dir / "m.json").read_text())["rules"]["iou0.5"]["operating_points"]["max_f1"]
            self.assertEqual(point["threshold"], 0.4)
            self.assertEqual(len(point["val"]["per_set"]), 2)
            self.assertAlmostEqual(point["val"]["macro"]["f1"], (2 / 3 + 1.0) / 2)
            with self.assertRaises(SystemExit):
                evaluate.main(["--gt", str(paths["big_gt"]), "--pred", str(paths["big_pred"]),
                               "--val-gt", str(paths["big_gt"]), str(paths["small_gt"]), "--val-pred", str(paths["big_pred"]),
                               "--boot", "0", "--out", str(tmp_dir / "m2.json")])
            seed_files = [str(paths["big_pred"]), str(paths["small_pred"])] * 2   # 2 seeds x 2 validation sets
            exit_code = compare.main(["--gt", str(paths["big_gt"]), "--val-gt", str(paths["big_gt"]), str(paths["small_gt"]),
                                      "--name-a", "a", "--name-b", "b",
                                      "--pred-a", str(paths["big_pred"]), str(paths["big_pred"]), "--val-pred-a", *seed_files,
                                      "--pred-b", str(paths["big_pred"]), str(paths["big_pred"]), "--val-pred-b", *seed_files,
                                      "--rules", "iou0.5", "--fa-targets", "--boot", "50", "--out", str(tmp_dir / "c.json")])
            self.assertEqual(exit_code, 0)
            seed0 = json.loads((tmp_dir / "c.json").read_text())["rules"]["iou0.5"]["per_seed"][0]["operating_points"]["max_f1"]
            self.assertEqual((seed0["threshold_a"], seed0["threshold_b"]), (0.4, 0.4))
            with self.assertRaises(SystemExit):
                compare.main(["--gt", str(paths["big_gt"]), "--val-gt", str(paths["big_gt"]), str(paths["small_gt"]),
                              "--name-a", "a", "--name-b", "b", "--pred-a", str(paths["big_pred"]), "--val-pred-a", str(paths["big_pred"]),
                              "--pred-b", str(paths["big_pred"]), "--val-pred-b", str(paths["big_pred"]), "--out", str(tmp_dir / "c2.json")])

if __name__ == "__main__":
    unittest.main()
