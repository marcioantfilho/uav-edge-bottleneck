import unittest

import helpers
from sarbench.edge import telemetry
from sarbench.edge.bench import make_plan, provenance, summarise


class TestTelemetry(unittest.TestCase):
    LINE = ("12-21-2026 10:00:00 RAM 2510/7620MB (lfb 2x4MB) SWAP 0/3810MB (cached 0MB) "
            "CPU [12%@1728,8%@1728,30%@1728,5%@1728,0%@1728,1%@1728] GR3D_FREQ 99% "
            "cpu@48.5C soc2@47.1C gpu@49.0C tj@49.9C VDD_IN 7432mW/7100mW VDD_CPU_GPU_CV 2950mW/2700mW "
            "VDD_SOC 1800mW/1750mW")

    def test_parse(self):
        sample = telemetry.parse_line(self.LINE)
        self.assertEqual(sample["power_vdd_in_mw"], 7432)
        self.assertEqual(sample["power_vdd_cpu_gpu_cv_mw"], 2950)
        self.assertEqual(sample["temp_tj_c"], 49.9)
        self.assertEqual(sample["ram_used_mb"], 2510)
        self.assertEqual(sample["gpu_util_pct"], 99)
        self.assertAlmostEqual(sample["cpu_util_mean_pct"], 56 / 6)
        self.assertEqual(sample["ts"], "12-21-2026 10:00:00")

    def test_energy_uses_wall_time_not_sample_count(self):
        samples = [{"power_vdd_in_mw": 5000}] * 9
        self.assertAlmostEqual(telemetry.energy_j(samples, 1.0), 5.0)

    def test_recompute_energy(self):
        import json
        import tempfile
        from pathlib import Path
        from sarbench.edge.bench import recompute_energy
        with tempfile.TemporaryDirectory() as folder:
            out_dir = Path(folder)
            (out_dir / "run_tegrastats.log").write_text((self.LINE + "\n") * 9)
            (out_dir / "run.json").write_text(json.dumps({"wall_s": 1.0, "frames": 2, "energy_vdd_in_j": 6.0}))
            (out_dir / "idle_MAXN.log").write_text((self.LINE + "\n") * 9)
            (out_dir / "idle_MAXN.json").write_text(json.dumps({"seconds": 1, "mean_power_vdd_in_w": 6.0}))
            self.assertEqual(recompute_energy(out_dir), 2)
            run = json.loads((out_dir / "run.json").read_text())
            self.assertAlmostEqual(run["energy_vdd_in_j"], 7.432)
            self.assertAlmostEqual(run["energy_per_frame_j"], 3.716)
            self.assertEqual(run["energy_vdd_in_j_nominal_interval"], 6.0)
            idle = json.loads((out_dir / "idle_MAXN.json").read_text())
            self.assertAlmostEqual(idle["mean_power_vdd_in_w"], 7.432)
            self.assertEqual(recompute_energy(out_dir), 0)


class TestBenchPlan(unittest.TestCase):
    PLAN_CONFIG = {"seed": 0, "power_modes": ["MAXN_SUPER", "15W"],
           "engines": [{"tag": "y_fp16", "model": "yolo11s", "precision": "fp16", "max_batch": 8, "engine": "e1"},
                       {"tag": "f_fp16", "model": "frcnn_r50", "precision": "fp16", "max_batch": 1, "engine": "e2"}],
           "campaigns": [{"name": "main", "engines": [], "framesets": ["h", "v"], "strategies": ["tile:640:128"],
                          "batches": [1, 8], "decoders": ["cpu"]},
                         {"name": "abl", "power_modes": ["MAXN_SUPER"], "engines": ["y_fp16"], "framesets": ["h"],
                          "strategies": ["tile:640:128", "resize:640"], "batches": [8, 1], "decoders": ["cpu", "gpu"]}]}

    def test_plan(self):
        plan = make_plan(self.PLAN_CONFIG)
        run_ids = [item["run_id"] for item in plan]
        self.assertEqual(len(run_ids), len(set(run_ids)))
        main_runs = [item for item in plan if item["campaign"] == "main"]
        ablation_runs = [item for item in plan if item["campaign"] == "abl"]
        self.assertEqual(len(main_runs), 12)
        self.assertEqual(len(ablation_runs), 4)
        self.assertTrue(all(item["batch"] == 1 for item in plan if item["strategy"].startswith("resize")))
        self.assertEqual(make_plan(self.PLAN_CONFIG), plan)
        modes = [item["power_mode"] for item in plan]
        self.assertEqual(modes, sorted(modes, key=["MAXN_SUPER", "15W"].index))

    def test_summarise(self):
        rows = [{"total_ms": 100, "decode_ms": 30, "preprocess_ms": 10, "h2d_ms": 5, "compute_ms": 50,
                 "d2h_ms": 1, "postprocess_ms": 4, "infer_ms": 56}] * 5
        summary = summarise(rows)
        self.assertEqual(summary["bottleneck_stage"], "compute_ms")
        self.assertAlmostEqual(summary["fps_pipelined_bound"], 20.0)
        self.assertAlmostEqual(summary["fps_sequential"], 10.0)



class TestProvenance(unittest.TestCase):

    def test_commit_and_engine_hash(self):
        import hashlib
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            engine = Path(tmp) / "x.engine"
            engine.write_bytes(b"engine bytes")
            record = provenance(str(engine))
        self.assertEqual(record["engine_sha256"], hashlib.sha256(b"engine bytes").hexdigest())
        self.assertEqual(len(record["git_commit"] or "0" * 40), 40)
        self.assertIn(record["git_dirty"], (True, False, None))


class TestBatchAxis(unittest.TestCase):

    def test_static_input_refuses_batch_engine(self):
        from sarbench.edge.trt_build import shape_args
        with self.assertRaises(SystemExit):
            shape_args({"input_u8": [1, 640, 640, 3]}, 640, 8, None)

    def test_static_input_allowed_for_batch_one(self):
        from sarbench.edge.trt_build import shape_args
        self.assertEqual(shape_args({"images": [1, 3, 640, 640]}, 640, 1, None), [])

    def test_dynamic_input_gets_profiles(self):
        from sarbench.edge.trt_build import shape_args
        args = shape_args({"input_u8": ["batch", 640, 640, 3]}, 640, 8, None)
        self.assertEqual(args[-1], "--maxShapes=input_u8:8x640x640x3")


if __name__ == "__main__":
    unittest.main()
