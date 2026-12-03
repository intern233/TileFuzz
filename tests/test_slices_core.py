"""Core tests across all 29 feature slices and all supported DSL backends (CPU-only)."""
import ast
import random
import unittest

from tilefuzz.config import Config
from tilefuzz.program import SliceProgram
from tilefuzz.slices import SLICES, available, emit_slice, make_program, path_features, slice_origin, validate_program
from tilefuzz.slices.twin import semantic_differences, twins
from tools.dsl_semantics import measure


class TestSlicesCore(unittest.TestCase):
    def test_registry_and_backend_counts(self):
        self.assertEqual(len(SLICES), 32)
        self.assertEqual(len(available("tilelang")), 29)
        self.assertEqual(len(available("triton")), 26)
        self.assertEqual(len(available("cutile")), 23)

    def test_all_slices_sample_legalize_emit_parse_and_roundtrip(self):
        rng = random.Random(12345)
        cfg = Config(input_seed=7)
        for name, sl in sorted(SLICES.items()):
            for backend in sl.backends:
                with self.subTest(slice=name, backend=backend):
                    for _ in range(3):
                        raw = sl.sample(rng, backend)
                        prog = make_program(name, raw, backend)
                        # Legalization fixed point & validation
                        validate_program(prog)
                        # Serialization round-trip
                        restored = SliceProgram.from_dict(prog.to_dict())
                        self.assertEqual(restored, prog)
                        # Origin & feature extraction
                        self.assertTrue(slice_origin(prog))
                        feats = path_features(prog)
                        self.assertIsInstance(feats, set)
                        self.assertTrue(prog.features())
                        # Emitted standalone harness must be syntactically valid Python
                        code = emit_slice(prog, cfg)
                        ast.parse(code)
                        self.assertIn("def main():", code)
                        self.assertIn("TILESMITH_LOWERING", code)

    def test_cross_dsl_twins_and_semantics_tool(self):
        rng = random.Random(0)
        cfg = Config(input_seed=0)
        prog = make_program("attention", SLICES["attention"].sample(rng, "tilelang"), "tilelang")
        found = twins(prog, config=cfg)
        self.assertEqual({t.program.backend for t in found}, {"triton", "cutile"})
        # Also verify semantic_differences runs cleanly on a non-twinable slice
        prog_layout = make_program("layout", SLICES["layout"].sample(rng, "triton"), "triton")
        diffs = semantic_differences(prog_layout, cfg)
        self.assertIsInstance(diffs, dict)
        # Smoke test offline semantics measurement
        rates, reasons = measure(count=2, seed=0)
        self.assertTrue(rates)
        self.assertIsInstance(reasons, dict)


if __name__ == "__main__":
    unittest.main()
