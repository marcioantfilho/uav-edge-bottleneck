import ast
import unittest
from pathlib import Path

import helpers  # noqa: F401  (adds src to sys.path)

import tempfile

from sarbench.link.campaign import Board, free_probe_label, link_speed_mbit


class TestBoard(unittest.TestCase):

    def test_campaign_methods_belong_to_board(self):
        for method in ("ssh", "shaper", "link_mac", "neighbor_mac", "ensure_iperf", "start_receiver", "stop_receiver"):
            self.assertTrue(callable(getattr(Board, method, None)), method)


class TestProbeLabels(unittest.TestCase):

    def test_resumed_campaign_takes_next_free_label(self):
        with tempfile.TemporaryDirectory() as folder:
            out_dir = Path(folder)
            self.assertEqual(free_probe_label(out_dir, "b1_C0_a1"), "b1_C0_a1")
            (out_dir / "probes").mkdir()
            (out_dir / "probes" / "b1_C0_a1_start_summary.json").write_text("{}")
            self.assertEqual(free_probe_label(out_dir, "b1_C0_a1"), "b1_C0_a1r2")


class TestLinkSpeed(unittest.TestCase):

    def test_parses_sysfs_speed(self):
        self.assertEqual(link_speed_mbit("1000\n"), 1000)
        self.assertEqual(link_speed_mbit("10"), 10)
        self.assertIsNone(link_speed_mbit("-1"))
        self.assertIsNone(link_speed_mbit(""))


class TestNoDeadCode(unittest.TestCase):

    def test_no_statements_after_return(self):
        problems = []
        for path in sorted((Path(__file__).resolve().parents[1] / "src").rglob("*.py")):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                for field in ("body", "orelse", "finalbody"):
                    statements = getattr(node, field, None)
                    if not isinstance(statements, list):
                        continue
                    for index, statement in enumerate(statements[:-1]):
                        if isinstance(statement, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
                            problems.append(f"{path.name}:{statements[index + 1].lineno}")
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
