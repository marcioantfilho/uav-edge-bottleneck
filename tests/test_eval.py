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


if __name__ == "__main__":
    unittest.main()
