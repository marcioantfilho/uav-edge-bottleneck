import importlib.util
import tempfile
import unittest
from pathlib import Path

import helpers  # noqa: F401

HAS_ONNX = all(importlib.util.find_spec(name) for name in ("onnx", "onnxruntime", "numpy"))


def if_model(path: Path, threshold: float):
    """images -> ReduceMax -> If(max > threshold): then = images * 2, else = images + 1 (input values in [0, 1])."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    then_graph = helper.make_graph([helper.make_node("Mul", ["images", "two"], ["then_out"])], "then", [],
                                   [helper.make_tensor_value_info("then_out", TensorProto.FLOAT, None)],
                                   [numpy_helper.from_array(np.array(2.0, np.float32), "two")])
    else_graph = helper.make_graph([helper.make_node("Add", ["images", "one"], ["else_out"])], "else", [],
                                   [helper.make_tensor_value_info("else_out", TensorProto.FLOAT, None)],
                                   [numpy_helper.from_array(np.array(1.0, np.float32), "one")])
    nodes = [helper.make_node("ReduceMax", ["images"], ["max"], keepdims=0),
             helper.make_node("Greater", ["max", "threshold"], ["cond"]),
             helper.make_node("If", ["cond"], ["out"], name="If_0", then_branch=then_graph, else_branch=else_graph)]
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 8, 8])],
                              [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3, 8, 8])],
                              [numpy_helper.from_array(np.array(threshold, np.float32), "threshold")])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(path))


@unittest.skipUnless(HAS_ONNX, "needs onnx and onnxruntime")
class TestInlineStaticIfs(unittest.TestCase):

    def test_static_condition_is_inlined(self):
        import onnx
        from sarbench.export.export_onnx import inline_static_ifs
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.onnx"
            if_model(path, threshold=5.0)
            self.assertEqual(inline_static_ifs(path, 8), 1)
            model = onnx.load(str(path))
            self.assertFalse([node for node in model.graph.node if node.op_type == "If"])
            self.assertIn("Add", {node.op_type for node in model.graph.node})

    def test_input_dependent_condition_stops(self):
        from sarbench.export.export_onnx import inline_static_ifs
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.onnx"
            if_model(path, threshold=0.5)
            with self.assertRaises(SystemExit):
                inline_static_ifs(path, 8)


if __name__ == "__main__":
    unittest.main()
