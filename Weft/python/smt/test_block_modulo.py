"""Logical BlockIR extraction and periodic scheduling regression tests."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from block_graph import Graph, Op, Value, extract
from block_modulo import Options, objective_value, resource_profile, solve, verify

SOURCE = Path(__file__).resolve().parents[1] / "examples/mha_attention_causal_dynshape_tileD.py"


def recurrence_graph():
    return Graph([
        Op(0, "first", "compute", 1, ["w"], ["v"]),
        Op(1, "second", "compute", 1, ["v"], ["w"]),
    ], {
        "q": Value("q", (2,), "f32", "register", 2),
        "v": Value("v", (3,), "f32", "register", 3, 0, [(1, 0)]),
        "w": Value("w", (5,), "f32", "register", 5, 1, [(0, 1)]),
    })


class BlockGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph, cls.ir = extract(SOURCE)

    def test_unroll_and_softmax_lowering(self):
        g = self.graph
        self.assertEqual(len(g.ops), 51)
        self.assertEqual(sum(o.kind == "io" for o in g.ops), 8)
        self.assertEqual(sum(o.opcode == "gemm" for o in g.ops), 8)
        self.assertEqual(sum(o.name.startswith("sm_") for o in g.ops), 10)
        for name in ("load_K", "load_V", "qk", "pv"):
            ops = [o for o in g.ops if o.name == name]
            self.assertEqual([o.unroll for o in ops], [0, 1, 2, 3])
            self.assertEqual(ops[1].label(1), f"{name}[1][1]")
        self.assertEqual(len({o.label(0) for o in g.ops}), 51)
        self.assertNotIn("static_range", self.ir)
        self.assertEqual(len(g.metadata["carried"]), 6)
        self.assertEqual(sum(v.amount for v in g.values.values() if v.producer is None), 32)
        self.assertEqual({v.amount for v in g.values.values() if v.storage == "shm"}, {8192})

    def test_shapes_come_from_current_dsl(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "different_shape.py"
            path.write_text(SOURCE.read_text().replace("BM, BN = 128, 128", "BM, BN = 64, 64"))
            graph, _ = extract(path)
        self.assertEqual({v.amount for v in graph.values.values() if v.storage == "shm"}, {4096})
        self.assertEqual(sum(v.amount for v in graph.values.values() if v.producer is None), 16)

    def test_materialized_mask_is_counted(self):
        graph, _ = extract(SOURCE, materialize_mask=True)
        mask = next(o for o in graph.ops if o.opcode == "mask")
        self.assertEqual(graph.values[mask.outputs[0]].amount, 64)
        self.assertEqual(graph.values[mask.outputs[0]].storage, "register")

    def test_unknown_loop_is_rejected(self):
        for line in (72, 90):
            with self.subTest(line=line), self.assertRaisesRegex(ValueError, "affine_for"):
                extract(SOURCE, loop_line=line)

    def test_default_attention_schedule(self):
        options = Options(time_limit=15, workers=8)
        result = solve(self.graph, options)
        self.assertIn(result["status"], ("FEASIBLE", "OPTIMAL"))
        starts = [op["start"] for op in result["operations"]]
        verify(self.graph, starts, result["II"], options,
               peaks=(result["register_peak"], result["shm_peak_bytes"]))
        self.assertLessEqual(result["register_peak"], 196)
        self.assertLessEqual(result["shm_peak_bytes"], 16384)
        self.assertGreaterEqual(result["II"], 51)
        if result["II"] == 51 and result["register_peak"] == 196 and result["shm_peak_bytes"] == 16384:
            self.assertEqual(result["objective"], 51)


class PeriodicModelTests(unittest.TestCase):
    def test_peak_cannot_be_inflated_even_with_zero_resource_weights(self):
        for weights in ((5, 5, 1), (0, 0, 1)):
            with self.subTest(weights=weights):
                options = Options(vgpr_budget=10, shm_budget=16, weights=weights,
                                  ii_max=2, max_stages=1, workers=1, time_limit=3)
                result = solve(recurrence_graph(), options)
                self.assertEqual(result["status"], "OPTIMAL")
                self.assertEqual(result["II"], 2)
                self.assertEqual(result["register_peak"], 7)
                self.assertEqual(result["shm_peak_bytes"], 0)

    def test_periodic_pressure_accounts_for_more_than_two_live_copies(self):
        graph = Graph([Op(0, "p", "io", 1, [], ["v"]),
                       Op(1, "c", "compute", 1, ["v"], [])],
                      {"v": Value("v", (1,), "f32", "shm", 4, 0, [(1, 0)])})
        # [0,6) repeated every two ticks: three copies coexist, even though a
        # chart of two iterations alone would suggest only eight bytes.
        profile = resource_profile(graph, [0, 5], 2)
        self.assertEqual(profile["shm"]["peak"], 12)
        with self.assertRaisesRegex(ValueError, "resource budget exceeded"):
            verify(graph, [0, 5], 2, Options(vgpr_budget=1, shm_budget=8, max_stages=3))
        result = solve(graph, Options(vgpr_budget=1, shm_budget=12, max_stages=3,
                                     ii_max=2, time_limit=3, workers=1))
        self.assertEqual(result["status"], "OPTIMAL")
        self.assertEqual(result["shm_peak_bytes"], 12)

    def test_cross_iteration_issue_collision(self):
        graph = Graph([Op(0, "a", "compute", 1, [], []),
                       Op(1, "b", "compute", 1, [], [])], {})
        with self.assertRaisesRegex(ValueError, "issue collision"):
            verify(graph, [0, 4], 2, Options(max_stages=3))

    def test_loop_carried_dependency_and_infeasibility(self):
        graph = recurrence_graph()
        with self.assertRaisesRegex(ValueError, "dependency violated"):
            verify(graph, [0, 3], 2, Options(max_stages=2))
        result = solve(graph, Options(vgpr_budget=6, shm_budget=16, time_limit=3, workers=1))
        self.assertEqual(result["status"], "INFEASIBLE")
        self.assertNotIn("operations", result)

    def test_io_latency_and_issue_are_distinct(self):
        graph = Graph([Op(0, "a", "io", 5, [], []),
                       Op(1, "b", "compute", 2, [], [])], {})
        for mode, expected in (("single", 2), ("serial", 7), ("per-kind", 1)):
            result = solve(graph, Options(issue_mode=mode, max_stages=5, workers=1, time_limit=3))
            self.assertEqual(result["status"], "OPTIMAL")
            self.assertEqual(result["II"], expected)

    def test_objective_units(self):
        options = Options(vgpr_budget=100, shm_budget=1000)
        self.assertEqual(objective_value(options, 3, 80, 500), 6.5)
        self.assertEqual(objective_value(replace(options, objective_units="raw"), 3, 80, 500), 2603)


if __name__ == "__main__":
    unittest.main()
