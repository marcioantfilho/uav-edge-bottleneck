import json
import tempfile
import unittest
from pathlib import Path

import helpers
from sarbench.edge.bench import make_plan, min_score_for
from sarbench.edge.claims import assign_size_classes, latency_claim, resolve_pair
from sarbench.edge.layer_profile import group_profile, ultralytics_rules
from sarbench.eval import compare
from sarbench.export.model_size import parameter_count
from sarbench.train.convergence import check_curve, detr_log_curve, ultralytics_curve

SIZE_CONFIG = {"tolerance": 0.3, "classes": {"S": {"reference_model": "yolo11s", "reference_params": None},
                                             "L": {"reference_model": "yolo11l", "reference_params": None}}}


class TestLayerProfile(unittest.TestCase):
    def test_ultralytics_groups(self):
        rules = ultralytics_rules(11, 24)
        entries = [{"count": 10},
                   {"name": "/model.0/conv/Conv + PWN(/model.0/act/Sigmoid)", "averageMs": 1.0},
                   {"name": "/model.10/attn/MatMul", "averageMs": 2.0},
                   {"name": "/model.16/cv2/Conv", "averageMs": 3.0},
                   {"name": "/model.23/cv3.0/Conv", "averageMs": 2.0},
                   {"name": "Reformatting CopyNode for Input Tensor 0 to /model.0/conv/Conv", "averageMs": 1.0},
                   {"name": "{ForeignNode[/model.10/m/Transpose.../model.16/Concat]}", "averageMs": 1.0}]
        info = {"Layers": [{"Name": "/model.10/attn/MatMul", "Outputs": [{"Format/Datatype": "Row major linear FP32"}]},
                           {"Name": "/model.16/cv2/Conv", "Outputs": [{"Format/Datatype": "Half"}]}]}
        result = group_profile(entries, rules, info)
        self.assertAlmostEqual(result["total_ms"], 10.0)
        self.assertAlmostEqual(result["groups"]["backbone"]["ms"], 4.0)
        self.assertAlmostEqual(result["groups"]["neck_encoder"]["ms"], 3.0)
        self.assertAlmostEqual(result["groups"]["head_decoder"]["ms"], 2.0)
        self.assertAlmostEqual(result["groups"]["reformat"]["ms"], 1.0)
        self.assertAlmostEqual(result["mixed_share"], 0.1)
        self.assertAlmostEqual(result["fp32_share"], 0.2)
        self.assertEqual(result["largest_group"], "backbone")
        self.assertIsNone(backbone_rule_match(rules, "/model.12/cv1/Conv"))

    def test_fused_layers_use_onnx_origin(self):
        entries = [{"name": "__myl_CastTranMulCast_myl0_1", "averageMs": 1.0},
                   {"name": "__myl_MatMulSoftMaxMatMul_myl3_7", "averageMs": 3.0}]
        info = {"Layers": [{"Name": "__myl_CastTranMulCast_myl0_1", "Outputs": [{"Datatype": "Half"}],
                            "Metadata": "[ONNX Layer: /sar_preprocess/Cast]\x1f[ONNX Layer: /model.0/Cast]"},
                           {"Name": "__myl_MatMulSoftMaxMatMul_myl3_7", "Outputs": [{"Datatype": "Float"}],
                            "Metadata": "[ONNX Layer: /model/decoder/layers.0/self_attn/MatMul]"}]}
        result = group_profile(entries, [("head_decoder", "/decoder/"), ("backbone", "/backbone/")], info)
        self.assertAlmostEqual(result["groups"]["preprocess"]["ms"], 1.0)
        self.assertAlmostEqual(result["groups"]["head_decoder"]["ms"], 3.0)
        self.assertEqual(result["unassigned_share"], 0.0)
        self.assertAlmostEqual(result["fp32_share"], 0.75)

    def test_input_quantize_has_its_own_group(self):
        entries = [{"name": "images_QuantizeLinear", "averageMs": 1.0},
                   {"name": "/backbone/stem/input_quantizer/QuantizeLinear", "averageMs": 2.0},
                   {"name": "onnx::Conv_7 + onnx::Conv_7_QuantizeLinear + /backbone/stem/conv", "averageMs": 4.0},
                   {"name": "onnx::Conv_9_QuantizeLinear", "averageMs": 0.5}]
        info = {"Layers": [{"Name": "images_QuantizeLinear", "Outputs": [{"Datatype": "Int8"}],
                            "Metadata": "[ONNX Layer: images_QuantizeLinear]"},
                           {"Name": "onnx::Conv_7 + onnx::Conv_7_QuantizeLinear + /backbone/stem/conv",
                            "Metadata": "[ONNX Layer: onnx::Conv_7_QuantizeLinear][ONNX Layer: /backbone/stem/conv/Conv]"
                                        "[ONNX Layer: images_DequantizeLinear]"}]}
        result = group_profile(entries, [("backbone", "/backbone/")], info)
        self.assertAlmostEqual(result["groups"]["input_quantize"]["ms"], 1.0)
        self.assertAlmostEqual(result["groups"]["backbone"]["ms"], 6.0)
        self.assertAlmostEqual(result["groups"]["unassigned"]["ms"], 0.5)

    def test_unassigned(self):
        result = group_profile([{"name": "mystery", "timeMs": 4.0, "count": 2}], [("backbone", "/backbone/")])
        self.assertEqual(result["unassigned_share"], 1.0)
        self.assertAlmostEqual(result["total_ms"], 2.0)
        self.assertIsNone(result["fp32_share"])


def backbone_rule_match(rules, layer_name):
    import re
    return re.search(rules[0][1], layer_name)


class TestPlanFairness(unittest.TestCase):
    CONFIG = {"seed": 0, "conf": 0.001, "power_modes": ["MAXN_SUPER", "15W"], "repeats": {"MAXN_SUPER": 3, "15W": 1},
              "engines": [{"tag": "a_fp16", "model": "a", "precision": "fp16", "max_batch": 8, "engine": "a.engine",
                           "operating_min_score": 0.3},
                          {"tag": "b_fp16", "model": "b", "precision": "fp16", "max_batch": 8, "engine": "b.engine",
                           "operating_min_score": None}],
              "campaigns": [{"name": "main", "engines": [], "framesets": ["h"], "strategies": ["tile:640:128"],
                             "batches": [1, 8], "decoders": ["cpu"], "score_modes": ["operating"]},
                            {"name": "floor", "power_modes": ["MAXN_SUPER"], "max_repeats": 1, "engines": ["a_fp16"],
                             "framesets": ["h"], "strategies": ["tile:640:128"], "batches": [8], "decoders": ["cpu"],
                             "score_modes": ["floor"]}]}

    def test_repeats_and_blocks(self):
        plan = make_plan(self.CONFIG)
        self.assertEqual(len(plan), 2 * 2 * 3 + 1 + 2 * 2 * 1)
        self.assertEqual(len({item["run_id"] for item in plan}), len(plan))
        repeats = [(item["power_mode"], item["repeat"]) for item in plan]
        self.assertEqual(repeats, sorted(repeats, key=lambda key: (["MAXN_SUPER", "15W"].index(key[0]), key[1])))

    def test_min_score(self):
        plan = {item["run_id"]: item for item in make_plan(self.CONFIG)}
        floor = next(item for item in plan.values() if item["score_mode"] == "floor")
        self.assertEqual(min_score_for(floor, self.CONFIG), 0.001)
        operating_a = next(item for item in plan.values() if item["model"] == "a" and item["score_mode"] == "operating")
        self.assertEqual(min_score_for(operating_a, self.CONFIG), 0.3)
        operating_b = next(item for item in plan.values() if item["model"] == "b")
        with self.assertRaises(SystemExit):
            min_score_for(operating_b, self.CONFIG)


class TestClaims(unittest.TestCase):
    def test_size_classes_from_measured_params(self):
        classes = assign_size_classes({"yolo11s": 9_400_000, "dfine_s": 10_200_000, "yolo11l": 25_300_000,
                                       "rtdetr_l": 32_000_000, "rfdetr_s": 60_000_000}, SIZE_CONFIG)
        self.assertEqual(classes, {"yolo11s": "S", "dfine_s": "S", "yolo11l": "L", "rtdetr_l": "L", "rfdetr_s": "unmatched"})

    def test_auto_pair_and_blocking(self):
        classes = {"yolo11s": "S", "yolo11l": "L", "rfdetr_s": "L", "rtdetr_l": "unmatched"}
        self.assertEqual(resolve_pair({"model_a": "auto", "model_b": "rfdetr_s", "requires_same_size_class": True}, classes, SIZE_CONFIG),
                         ("yolo11l", "rfdetr_s", None))
        _, _, blocked = resolve_pair({"model_a": "yolo11l", "model_b": "rtdetr_l", "requires_same_size_class": True}, classes, SIZE_CONFIG)
        self.assertIn("size classes differ", blocked)
        self.assertIsNone(resolve_pair({"model_a": "auto", "model_b": "rtdetr_l"}, classes, SIZE_CONFIG)[0])

    def test_latency_claim(self):
        self.assertEqual(latency_claim([100, 101, 102], [120, 119, 125], 0.05), "a_faster")
        self.assertEqual(latency_claim([100, 101, 120], [119, 121, 125], 0.05), "no_claim")
        self.assertEqual(latency_claim([100, 101], [103, 104], 0.05), "no_claim")
        self.assertEqual(latency_claim([130], [100, 101], 0.05), "b_faster")
        self.assertEqual(latency_claim([], [100], 0.05), "missing")


class TestModelSize(unittest.TestCase):
    def test_parameter_count(self):
        self.assertEqual(parameter_count([[16, 3, 3, 3], [16], []]), 432 + 16 + 1)


class TestConvergence(unittest.TestCase):
    def test_rule(self):
        flat = [0.1 * epoch for epoch in range(1, 9)] + [0.80, 0.801]
        self.assertTrue(check_curve(flat, 0.1, 0.005)["converged"])
        rising = [0.05 * epoch for epoch in range(1, 11)]
        self.assertFalse(check_curve(rising, 0.1, 0.005)["converged"])
        self.assertIsNone(check_curve([0.5], 0.1, 0.005)["converged"])

    def test_readers(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir = Path(tmp_dir)
            (tmp_dir / "results.csv").write_text("   epoch,  metrics/mAP50(B), metrics/mAP50-95(B)\n1,0.40,0.2\n2,0.55,0.3\n")
            self.assertEqual(ultralytics_curve(tmp_dir / "results.csv"), [0.40, 0.55])
            (tmp_dir / "log.txt").write_text(json.dumps({"epoch": 0, "test_coco_eval_bbox": [0.3, 0.6, 0.2]}) + "\n"
                                             + "not json\n" + json.dumps({"epoch": 1, "train_loss": 1.0}) + "\n")
            self.assertEqual(detr_log_curve(tmp_dir / "log.txt"), [0.6])


class TestPairedComparison(unittest.TestCase):
    def write(self, path, payload):
        path.write_text(json.dumps(payload))
        return path

    def test_end_to_end(self):
        images = [{"id": index, "file_name": f"{index}.jpg", "width": 100, "height": 100, "group": f"g{index % 4}"}
                  for index in range(1, 13)]
        annotations = [{"id": index, "image_id": index, "bbox": [10, 10, 10, 10], "iscrowd": 0, "category_id": 1}
                       for index in range(1, 13)]
        ground_truth = {"images": images, "annotations": annotations, "categories": [{"id": 1, "name": "person"}]}
        finds_all = [{"image_id": index, "bbox": [10, 10, 10, 10], "score": 0.9} for index in range(1, 13)]
        finds_half = [{"image_id": index, "bbox": [10, 10, 10, 10], "score": 0.9} for index in range(1, 13) if index > 6]
        finds_half += [{"image_id": index, "bbox": [60, 60, 10, 10], "score": 0.9} for index in range(1, 13) if index <= 6]
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir = Path(tmp_dir)
            gt_path = self.write(tmp_dir / "gt.json", ground_truth)
            weak = self.write(tmp_dir / "weak.json", finds_half)
            strong = self.write(tmp_dir / "strong.json", finds_all)
            out = tmp_dir / "cmp.json"
            exit_code = compare.main(["--gt", str(gt_path), "--val-gt", str(gt_path), "--name-a", "weak", "--name-b", "strong",
                                      "--pred-a", str(weak), str(weak), "--val-pred-a", str(weak), str(weak),
                                      "--pred-b", str(strong), str(strong), "--val-pred-b", str(strong), str(strong),
                                      "--rules", "iou0.5", "--fa-targets", "--boot", "200", "--out", str(out)])
            self.assertEqual(exit_code, 0)
            result = json.loads(out.read_text())["rules"]["iou0.5"]
            point = result["per_seed"][0]["operating_points"]["max_f1"]
            self.assertAlmostEqual(point["recall_a"], 0.5)
            self.assertAlmostEqual(point["recall_b"], 1.0)
            self.assertEqual(point["verdict"], "b_better")
            self.assertEqual(result["combined"]["max_f1"]["claim"], "b_better")
            self.assertTrue(result["combined"]["max_f1"]["order_holds_on_all_seeds"])


if __name__ == "__main__":
    unittest.main()
