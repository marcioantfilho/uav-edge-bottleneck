import json
import tempfile
import unittest
from pathlib import Path

from helpers import write_jpeg_header, write_png
from sarbench.data import common, convert, dedup, formats, split, tiles, verify
from sarbench.data.common import Item


class TestImageSize(unittest.TestCase):
    def test_png_and_jpeg(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            self.assertEqual(common.image_size(write_png(Path(tmp_dir) / "a.png", 7, 5)), (7, 5))
            self.assertEqual(common.image_size(write_jpeg_header(Path(tmp_dir) / "b.jpg", 4000, 3000)), (4000, 3000))


class TestConverters(unittest.TestCase):
    def test_visdrone(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            for folder in convert.VISDRONE_SPLITS.values():
                write_jpeg_header(root / folder / "images" / "0000001_00001_d_0000001.jpg", 100, 80)
                (root / folder / "annotations").mkdir(parents=True)
                (root / folder / "annotations" / "0000001_00001_d_0000001.txt").write_text(
                    "10,10,5,12,1,1,0,0\n"
                    "30,10,5,12,1,2,0,0\n"
                    "50,10,5,12,0,1,0,0\n"
                    "0,60,40,20,0,0,0,0\n"
                    "60,40,20,10,1,4,0,0\n")
            report = convert.Report()
            items = convert.visdrone(root, {}, report)
            self.assertEqual(len(items), 3)
            first = items[0]
            self.assertEqual(len(first.persons), 2)
            self.assertEqual(len(first.ignores), 2)
            self.assertEqual(first.persons[0], (10.0, 10.0, 15.0, 22.0))
            self.assertEqual(first.group, "vd_0000001")
            self.assertEqual({item.split for item in items}, {"train", "val", "test"})

    def test_voc_heridal(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            for name in ("GOR_001", "GOR_002", "BLA_001"):
                write_jpeg_header(root / "train" / f"{name}.jpg", 4000, 3000)
                (root / "train" / f"{name}.xml").write_text(
                    "<annotation><size><width>4000</width><height>3000</height></size>"
                    "<object><name>Person</name><bndbox><xmin>100</xmin><ymin>200</ymin><xmax>130</xmax>"
                    "<ymax>260</ymax></bndbox></object>"
                    "<object><name>dog</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>5</xmax><ymax>5</ymax>"
                    "</bndbox></object></annotation>")
            report = convert.Report()
            items = convert.heridal(root, {"person_names": ["person"], "group_regex": "^([A-Za-z]+)"}, report)
            self.assertEqual(sorted(item.group for item in items), ["he_BLA", "he_GOR", "he_GOR"])
            self.assertEqual(items[0].persons, [(100.0, 200.0, 130.0, 260.0)])
            self.assertEqual(report["unknown_class:dog"], 3)
            self.assertEqual(items[0].meta["source_split"], "train")

    def test_tinyperson(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            write_jpeg_header(root / "train" / "labeled_images" / "bb_V0005_I0000040.jpg", 1920, 1080)
            annotation_file = {"categories": [{"id": 1, "name": "sea_person"}, {"id": 2, "name": "earth_person"}],
                   "images": [{"id": 7, "file_name": "labeled_images/bb_V0005_I0000040.jpg", "width": 1920, "height": 1080}],
                   "annotations": [{"image_id": 7, "category_id": 1, "bbox": [10, 10, 4, 8]},
                                   {"image_id": 7, "category_id": 2, "bbox": [50, 10, 4, 8], "uncertain": True},
                                   {"image_id": 7, "category_id": 2, "bbox": [90, 10, 40, 80], "ignore": True}]}
            (root / "annotations").mkdir()
            (root / "annotations" / "train.json").write_text(json.dumps(annotation_file))
            config = {"annotation_files": {"train": "annotations/train.json"}, "image_dirs": {"train": "train"},
                   "person_categories": ["sea_person", "earth_person"]}
            items = convert.tinyperson(root, config, convert.Report())
            self.assertEqual(len(items[0].persons), 1)
            self.assertEqual(len(items[0].ignores), 2)
            self.assertEqual(items[0].group, "tp_V0005")


def make_items(spec):
    return [Item(Path(f"/x/{index}.jpg"), f"{index}.jpg", 100, 100, [(0, 0, 5, 5)] * n_persons, [], group=group)
            for index, (group, n_persons) in enumerate(spec)]


class TestSplitDedup(unittest.TestCase):
    def test_group_split_keeps_groups_whole(self):
        items = make_items([(f"L{index % 10}", 1 + index % 4) for index in range(60)])
        report = split.group_split(items, {"train": .7, "val": .1, "test": .2}, seed=0)
        by_group = {}
        for item in items:
            by_group.setdefault(item.group, set()).add(item.split)
        self.assertTrue(all(len(splits) == 1 for splits in by_group.values()))
        self.assertAlmostEqual(sum(report["achieved"].values()), 1.0)
        report_again = split.group_split(make_items([(f"L{index % 10}", 1 + index % 4) for index in range(60)]),
                                 {"train": .7, "val": .1, "test": .2}, seed=0)
        self.assertEqual(report["groups"], report_again["groups"])

    def test_exact_duplicates_and_group_merge(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir = Path(tmp_dir)
            image_a = write_png(tmp_dir / "GOR_1.png", 4, 4, 1)
            image_b = write_png(tmp_dir / "GRO_1.png", 4, 4, 1)
            image_c = write_png(tmp_dir / "BLA_1.png", 4, 4, 9)
            items = [Item(path, path.name, 4, 4, [], [], group="he_" + path.name[:3]) for path in (image_a, image_b, image_c)]
            report = {}
            kept = dedup.drop_exact(items, report)
            self.assertEqual(len(kept), 2)
            self.assertEqual(report["exact_duplicates"], [["GOR_1.png", "GRO_1.png"]])
            items = [Item(image_a, "a", 4, 4, [], [], group="g1"), Item(image_b, "b", 4, 4, [], [], group="g1"),
                     Item(image_c, "c", 4, 4, [], [], group="")]
            dedup.assign_groups(items, report, near=False)
            self.assertEqual(items[0].group, items[1].group)
            self.assertNotEqual(items[0].group, items[2].group)
            self.assertEqual(report["n_groups"], 2)


class TestTiles(unittest.TestCase):
    def test_plan_and_select(self):
        coco = {"images": [{"id": 1, "file_name": "x.jpg", "width": 1300, "height": 640}],
                "annotations": [{"image_id": 1, "bbox": [10, 10, 20, 40], "iscrowd": 0},
                                {"image_id": 1, "bbox": [500, 100, 30, 30], "iscrowd": 0},
                                {"image_id": 1, "bbox": [1200, 0, 50, 50], "iscrowd": 1}]}
        plans = tiles.plan_tiles(coco, 640, 128, 0.5)
        self.assertEqual(len(plans), 3)
        positive = [plan for plan in plans if plan["kept"]]
        self.assertEqual(len(positive), 2)
        chosen, stats = tiles.select(plans, empty_ratio=0.5, max_positive=None, seed=0)
        self.assertEqual(stats["positive_kept"], 2)
        self.assertEqual(stats["background_available"], 0)
        self.assertEqual(stats["greyed_only_tiles_skipped"], 1)


class TestFormats(unittest.TestCase):
    def test_merge_and_views(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir = Path(tmp_dir)
            for source in ("a", "b"):
                for split in ("train", "val"):
                    tile_dir = tmp_dir / "tiles" / "t640" / source / split
                    write_png(tile_dir / "images" / "000001_f_x0_y0.png", 4, 4)
                    (tile_dir / "tiles.json").write_text(json.dumps({
                        "info": {}, "categories": [{"id": 1, "name": "person"}],
                        "images": [{"id": 1, "file_name": "images/000001_f_x0_y0.png", "width": 640,
                                    "height": 640, "dataset": source}],
                        "annotations": [{"id": 1, "image_id": 1, "bbox": [64, 64, 32, 64], "category_id": 1}]}))
            config = {"training_sets": {"u": ["a", "b"]}, "training_tiles": {"tile": 640},
                   "tiles_root": str(tmp_dir / "tiles"), "sets_root": str(tmp_dir / "sets")}
            out_dir = formats.build(config, "u")
            label_files = sorted((out_dir / "yolo" / "labels" / "train").iterdir())
            self.assertEqual([path.name for path in label_files], ["a__000001_f_x0_y0.txt", "b__000001_f_x0_y0.txt"])
            self.assertEqual(label_files[0].read_text().strip(), "0 0.125000 0.150000 0.050000 0.100000")
            dfine_coco = json.loads((out_dir / "dfine" / "train.json").read_text())
            self.assertEqual({annotation["category_id"] for annotation in dfine_coco["annotations"]}, {0})
            rfdetr_coco = json.loads((out_dir / "rfdetr" / "valid" / "_annotations.coco.json").read_text())
            self.assertEqual(len(rfdetr_coco["images"]), 2)
            self.assertTrue((out_dir / "rfdetr" / "valid" / rfdetr_coco["images"][0]["file_name"]).exists())


class TestVerify(unittest.TestCase):
    def test_archives_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir = Path(tmp_dir)
            archive = tmp_dir / "raw" / "set" / "data.zip"
            archive.parent.mkdir(parents=True)
            archive.write_bytes(b"payload")
            good = {"path": "set/data.zip", "bytes": 7, "sha256": verify.sha256_file(archive)}
            self.assertEqual(verify.check_archives(tmp_dir / "raw", [good], hash_files=True), [])
            wrong_hash = dict(good, sha256="0" * 64)
            self.assertIn("sha256 differs", verify.check_archives(tmp_dir / "raw", [wrong_hash], hash_files=True)[0])
            self.assertEqual(verify.check_archives(tmp_dir / "raw", [wrong_hash], hash_files=False), [])
            self.assertIn("bytes", verify.check_archives(tmp_dir / "raw", [dict(good, bytes=8)], hash_files=False)[0])
            self.assertIn("missing", verify.check_archives(tmp_dir / "raw", [dict(good, path="set/none.zip")], True)[0])
            image = write_png(tmp_dir / "root" / "images" / "a.png", 4, 4)
            manifest = tmp_dir / "manifest.csv"
            manifest.write_text("file_name,sha256,split,group,width,height,persons\n"
                                f"images/a.png,{verify.sha256_file(image)},train,g,4,4,0\n"
                                f"images/b.png,{'0' * 64},train,g,4,4,0\n")
            checked, problems = verify.check_manifest(tmp_dir / "root", manifest, hash_files=True)
            self.assertEqual(checked, 2)
            self.assertEqual(len(problems), 1)
            self.assertIn("missing image", problems[0])


if __name__ == "__main__":
    unittest.main()
