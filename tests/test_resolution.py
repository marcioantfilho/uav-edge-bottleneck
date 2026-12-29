import json
import tempfile
import unittest
from pathlib import Path

import helpers
from sarbench.data import rescale, tiles
from sarbench.edge import trt_build
from sarbench.edge.bench import make_plan, operating_score


class TestRescale(unittest.TestCase):

    def test_scaled_size_keeps_aspect(self):
        self.assertEqual(rescale.scaled_size(4000, 3000, 1080), (1440, 1080))
        self.assertEqual(rescale.scaled_size(4000, 3000, 3000), (4000, 3000))

    def test_never_upscales(self):
        with self.assertRaises(ValueError):
            rescale.scaled_size(1920, 1080, 2160)

    def test_scale_annotation(self):
        annotation = {"id": 1, "image_id": 1, "bbox": [100, 200, 40, 60], "area": 2400, "iscrowd": 0}
        scaled = rescale.scale_annotation(annotation, 0.5, 0.5)
        self.assertEqual(scaled["bbox"], [50.0, 100.0, 20.0, 30.0])
        self.assertEqual(scaled["area"], 600.0)
        self.assertEqual(scaled["iscrowd"], 0)

    def test_rescale_split(self):
        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest("Pillow not installed")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            helpers.write_png(root / "source" / "frame.png", 400, 300, value=90)
            coco = {"images": [{"id": 7, "file_name": "frame.png", "width": 400, "height": 300}],
                    "annotations": [{"id": 1, "image_id": 7, "bbox": [40, 30, 20, 40], "area": 800, "iscrowd": 0}],
                    "categories": [{"id": 1, "name": "person"}]}
            result = rescale.rescale_split(coco, root / "source", 150, 95, root / "out")
            image_record = result["images"][0]
            self.assertEqual((image_record["width"], image_record["height"]), (200, 150))
            self.assertTrue((root / "out" / image_record["file_name"]).exists())
            self.assertEqual(result["annotations"][0]["bbox"], [20.0, 15.0, 10.0, 20.0])
            self.assertEqual(result["info"]["rescaled_height"], 150)


class TestTileOverride(unittest.TestCase):

    def test_override_needs_overlap(self):
        with self.assertRaises(SystemExit):
            tiles.override_tile({"tile": 640, "overlap": 128}, 1280, None)

    def test_override(self):
        self.assertEqual(tiles.override_tile({"tile": 640, "overlap": 128, "min_visible": 0.5}, 1280, 256),
                         {"tile": 1280, "overlap": 256, "min_visible": 0.5})
        self.assertEqual(tiles.override_tile({"tile": 640, "overlap": 128}, None, None), {"tile": 640, "overlap": 128})

    def test_cap_keeps_image_area(self):
        self.assertEqual(tiles.scaled_cap(6000, 640, 1280), 1500)
        self.assertEqual(tiles.scaled_cap(6000, 640, 640), 6000)
        self.assertIsNone(tiles.scaled_cap(None, 640, 1280))


class TestInputSize(unittest.TestCase):

    def test_spatial_size(self):
        self.assertEqual(trt_build.spatial_size(["batch", 960, 960, 3]), 960)
        self.assertEqual(trt_build.spatial_size(["batch", 3, 1280, 1280]), 1280)
        self.assertIsNone(trt_build.spatial_size(["batch", 3, "height", "width"]))

    def test_input_size_falls_back_to_config(self):
        inputs = {"images": ["batch", 3, "height", "width"], "orig_target_sizes": ["batch", 2]}
        self.assertEqual(trt_build.input_size_of(inputs, {"input_size": 640}), 640)
        self.assertEqual(trt_build.input_size_of({"images": ["batch", 480, 480, 3]}, {"input_size": 640}), 480)


class TestDfineSizeConfig(unittest.TestCase):

    def test_size_config_includes_training_config(self):
        import yaml
        from sarbench.export.export_onnx import dfine_size_config
        with tempfile.TemporaryDirectory() as folder:
            training_config = Path(folder) / "dfine_config.yml"
            training_config.write_text("eval_spatial_size: [640, 640]\n")
            size_config = yaml.safe_load(dfine_size_config(training_config, 960, Path(folder)).read_text())
            self.assertEqual(size_config["eval_spatial_size"], [960, 960])
            self.assertEqual(size_config["__include__"], [str(training_config.resolve())])


class TestThresholdByFrameset(unittest.TestCase):
    ENGINE = {"tag": "y_fp16", "model": "yolo11s", "precision": "fp16", "max_batch": 8, "engine": "e1",
              "operating_min_score": 0.3, "operating_min_score_by_frameset": {"heridal_h1080": 0.2}}

    def test_operating_score(self):
        self.assertEqual(operating_score(self.ENGINE, "heridal_h1080"), 0.2)
        self.assertEqual(operating_score(self.ENGINE, "heridal4k"), 0.3)
        self.assertEqual(operating_score({"operating_min_score": None}, "heridal4k"), None)

    def test_plan_uses_frameset_threshold(self):
        config = {"seed": 0, "power_modes": ["MAXN_SUPER"], "engines": [self.ENGINE],
                  "campaigns": [{"name": "frame_resolution", "engines": ["y_fp16"], "framesets": ["heridal4k", "heridal_h1080"],
                                 "strategies": ["tile:640:128"], "batches": [8], "decoders": ["cpu"], "score_modes": ["operating"]}]}
        scores = {item["frameset"]: item["operating_min_score"] for item in make_plan(config)}
        self.assertEqual(scores, {"heridal4k": 0.3, "heridal_h1080": 0.2})


if __name__ == "__main__":
    unittest.main()
