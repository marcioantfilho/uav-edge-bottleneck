import ast
import unittest
from pathlib import Path

import helpers  # noqa: F401  (adds src to sys.path)

from sarbench.link.campaign import Board


class TestBoard(unittest.TestCase):

    def test_campaign_methods_belong_to_board(self):
        for method in ("ssh", "shaper", "link_mac", "neighbor_mac", "ensure_iperf", "start_receiver", "stop_receiver"):
            self.assertTrue(callable(getattr(Board, method, None)), method)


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
