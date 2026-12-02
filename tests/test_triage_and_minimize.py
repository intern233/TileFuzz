"""Tests for diagnostics classification, triage bucketing, minimization, and mechanism priors."""
import json
import random
import tempfile
import unittest
from pathlib import Path

from tilefuzz.backends import get_backend
from tilefuzz.slices import SLICES, make_program
from tilefuzz.slices.mechanisms import MechanismPriors, MechanismRules
from tilefuzz.slices.minimize import core, minimize, signature
from tilefuzz.triage import diagnostic_free, failure_bucket, failure_key, species
from tools.mechanism_priors import convert


class TestTriageAndMinimize(unittest.TestCase):
    def test_diagnostics_and_bucketing(self):
        self.assertEqual(get_backend("tilelang").classify_root_cause("WRONG RESULT: mismatch at index 0"), "wrong_result")
        self.assertEqual(get_backend("triton").classify_root_cause("TILESMITH_REJECTED=fp8 unsupported"), "unsupported_feature")
        self.assertEqual(
            get_backend("triton").classify_root_cause(
                "PassManager::run failed\nPipeline failed while executing [`NVGPUWarpSpecialization`]"
            ),
            "triton_pass_failure",
        )
        self.assertEqual(
            get_backend("cutile").classify_root_cause(
                "cuda.tile._exception.CompilerExecutionError: Return code -11\nfailed to compile tile ir program"
            ),
            "cutile_tileiras_failure",
        )
        self.assertEqual(get_backend("tilelang").classify_root_cause("no available layout for buffer"), "layout_inference")

        key_generic = failure_key("CompilerExecutionError: Return code -11\nfailed to compile tile ir program")
        self.assertTrue(diagnostic_free(key_generic))
        key_specific = failure_key("CompilerExecutionError: Return code 1\nerror: unsupported rounding mode")
        self.assertFalse(diagnostic_free(key_specific))

        b1, _ = failure_bucket("PassManager::run failed at 0xdeadbeef line 12", "triton_pass_failure")
        b2, _ = failure_bucket("PassManager::run failed at 0xcafebabe line 99", "triton_pass_failure")
        self.assertEqual(b1, b2)

        sp = species({"b1": 1, "b2": 1, "b3": 2, "b4": 5}, samples=100)
        self.assertEqual(sp["observed"], 4)
        self.assertEqual(sp["singletons"], 2)
        self.assertEqual(sp["doubletons"], 1)
        self.assertAlmostEqual(sp["chao1"], 6.0)

    def test_knob_space_minimization(self):
        rng = random.Random(10)
        raw = SLICES["cast"].sample(rng, "tilelang")
        raw["in_dt"] = "bf16"
        raw["out_dt"] = "f16"
        raw["tail"] = "all"
        raw["pair"] = 1
        prog = make_program("cast", raw, "tilelang")

        # Synthetic bug triggered whenever in_dt == 'bf16' and out_dt == 'f16'
        reduced, kept, used = minimize(
            prog,
            lambda cand: cand.params["in_dt"] == "bf16" and cand.params["out_dt"] == "f16",
            budget=28,
        )
        self.assertGreater(used, 0)
        self.assertEqual(reduced.params["in_dt"], "bf16")
        self.assertEqual(reduced.params["out_dt"], "f16")
        self.assertEqual(reduced.params["tail"], "none")
        self.assertEqual(reduced.params["pair"], 0)
        self.assertIn("in_dt", kept)
        self.assertTrue(signature(reduced).startswith("cast "))
        self.assertEqual(kept, core(reduced))

    def test_mechanism_priors_and_rules_hot_reload(self):
        rules_doc = {
            "mechanisms": [
                {
                    "id": "tl_demo_bug",
                    "backend": "tilelang",
                    "slice": "cast",
                    "key_all": ["wrong_result"],
                    "core": {"in_dt": ["bf16"]},
                    "params_any": [{"out_dt": ["f16"]}],
                },
                {
                    "id": "harness_ignore_me",
                    "backend": "tilelang",
                    "core": {"in_dt": ["f32"]},
                },
            ]
        }
        converted = convert(rules_doc)
        self.assertEqual(len(converted), 1)
        self.assertEqual(converted[0]["id"], "tl_demo_bug")

        with tempfile.TemporaryDirectory() as tmp:
            rules_path = Path(tmp) / "known_mechanisms.json"
            priors_path = Path(tmp) / "priors.json"
            rules_path.write_text(json.dumps(rules_doc), encoding="utf-8")
            priors_path.write_text(json.dumps({"mechanisms": converted}), encoding="utf-8")

            priors = MechanismPriors(str(priors_path), "tilelang", explore=0.05)
            self.assertEqual(priors.match("cast", {"in_dt": "bf16", "out_dt": "f16"}), ("tl_demo_bug", 0.05))
            self.assertIsNone(priors.match("cast", {"in_dt": "f32", "out_dt": "f16"}))

            rules = MechanismRules(str(rules_path), "tilelang")
            tag = rules.tag("wrong_result:1234", "WRONG RESULT", "cast", {"in_dt": "bf16", "out_dt": "f16"})
            self.assertEqual(tag, "tl_demo_bug")
            self.assertIsNone(rules.tag("wrong_result:1234", "WRONG RESULT", "gemm", {"in_dt": "bf16", "out_dt": "f16"}))


if __name__ == "__main__":
    unittest.main()
