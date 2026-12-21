import math
import unittest

import helpers
from sarbench import boxes, scenario, tiling


class TestBoxes(unittest.TestCase):
    def test_overlap_measures(self):
        box_a, box_b = (0, 0, 10, 10), (5, 0, 15, 10)
        self.assertAlmostEqual(boxes.iou(box_a, box_b), 50 / 150)
        self.assertAlmostEqual(boxes.intersection_over_smaller(box_a, (2, 2, 4, 4)), 1.0)
        self.assertAlmostEqual(boxes.fraction_inside((0, 0, 10, 10), (0, 0, 5, 10)), 0.5)
        self.assertEqual(boxes.iou(box_a, (20, 20, 30, 30)), 0.0)

    def test_size_buckets(self):
        self.assertEqual(boxes.size_bucket((0, 0, 5, 5)), "tiny1")
        self.assertEqual(boxes.size_bucket((0, 0, 10, 10)), "tiny2")
        self.assertEqual(boxes.size_bucket((0, 0, 15, 15)), "tiny3")
        self.assertEqual(boxes.size_bucket((0, 0, 25, 25)), "small")
        self.assertEqual(boxes.size_bucket((0, 0, 50, 50)), "medium")
        self.assertEqual(boxes.size_bucket((0, 0, 200, 200)), "large")
        self.assertEqual(boxes.size_bucket((0, 0, 1, 1)), "below_tiny")

    def test_nms(self):
        candidates = [(0, 0, 10, 10), (1, 1, 11, 11), (50, 50, 60, 60)]
        self.assertEqual(boxes.nms(candidates, [0.9, 0.8, 0.7], 0.5), [0, 2])
        self.assertEqual(boxes.nms(candidates, [0.9, 0.8, 0.7], 0.9), [0, 1, 2])


class TestTiling(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(tiling.n_tiles(4000, 3000, 640, 128), 48)
        self.assertEqual(tiling.n_tiles(4000, 3000, 1024, 256), 20)
        self.assertEqual(tiling.n_tiles(640, 640, 640, 128), 1)
        self.assertEqual(tiling.n_tiles(500, 300, 640, 128), 1)

    def test_cover_and_size(self):
        for width, height in [(4000, 3000), (1360, 765), (1920, 1080), (641, 640)]:
            grid = tiling.tile_grid(width, height, 640, 128)
            for left, top, right, bottom in grid:
                self.assertEqual((right - left, bottom - top), (640, 640))
                self.assertTrue(0 <= left and right <= width and 0 <= top and bottom <= height)
            column_spans = sorted({(tile[0], tile[2]) for tile in grid})
            self.assertEqual(column_spans[0][0], 0)
            self.assertEqual(column_spans[-1][1], width)
            for (left_a, right_a), (left_b, right_b) in zip(column_spans, column_spans[1:]):
                self.assertLessEqual(left_b, right_a)

    def test_overlap_guarantee(self):
        starts = tiling.axis_starts(4000, 640, 128)
        for start_a, start_b in zip(starts, starts[1:]):
            self.assertGreaterEqual(start_a + 640 - start_b, 128)

    def test_boxes_in_tile(self):
        kept, dropped = tiling.boxes_in_tile((0, 0, 640, 640), [(600, 10, 700, 50), (10, 10, 30, 30),
                                                                 (630, 10, 700, 20)], 0.5)
        self.assertEqual(kept, [(10, 10, 30, 30)])
        self.assertEqual(len(dropped), 2)
        kept, _ = tiling.boxes_in_tile((512, 0, 1152, 640), [(600, 10, 700, 50)], 0.5)
        self.assertEqual(kept, [(88, 10, 188, 50)])


class TestScenario(unittest.TestCase):
    def test_dfov_split(self):
        camera = scenario.Camera.from_diagonal_fov(4000, 3000, 84)
        half_diagonal_tan = math.tan(math.radians(42))
        self.assertAlmostEqual(math.tan(math.radians(camera.hfov_deg / 2)), half_diagonal_tan * 0.8, places=6)
        self.assertAlmostEqual(math.tan(math.radians(camera.vfov_deg / 2)), half_diagonal_tan * 0.6, places=6)

    def test_interval_and_goodput(self):
        camera = scenario.Camera(4000, 3000, 90.0, 90.0)
        case = scenario.evaluate(camera, 50, 10, 0.2, 0.5, {"p": 5_000_000})
        self.assertAlmostEqual(case.footprint_h_m, 100.0, places=1)
        self.assertAlmostEqual(case.interval_s, 8.0, places=3)
        self.assertAlmostEqual(case.goodput_needed_mbps["p"], 5.0, places=3)
        self.assertAlmostEqual(case.gsd_cm, 2.5, places=3)
        self.assertAlmostEqual(case.person_px, 20.0, places=1)


if __name__ == "__main__":
    unittest.main()
