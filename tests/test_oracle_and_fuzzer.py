"""Tests for isolated execution, mock campaign loop, resume, and localization inference."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tilefuzz.config import Config
from tilefuzz.fuzzer import TileFuzz, cross_dsl_verdict
from tilefuzz.localize import Outcome, PASS, SAME, infer
from tilefuzz.oracle import BugReport, BugType, run_isolated


class _MockOracle:
    """Deterministic CPU-only oracle double for testing TileFuzz loop & resume."""

    def __init__(self, config, backend):
        self.config = config
        self.backend = backend
        self.compilation_complete = True
        self.last_lowering = None

    def emit_code(self, program):
        return f"# mock harness {program.slice} {program.params!r}\n"

    def test(self, program):
        self.compilation_complete = True
        self.last_lowering = frozenset({f"mock:{program.slice}", f"dt:{program.params.get('in_dt', 'x')}"})
        if program.params.get("in_dt") == "bf16" and program.params.get("out_dt") == "f16":
            return BugReport(
                bug_type=BugType.WRONG_RESULT,
                error_message="WRONG RESULT: mock mismatch",
                params=program.params_dict,
                dtype="bf16+f16",
                compute_kind=f"slice:{program.slice}",
                generated_code=self.emit_code(program),
                root_cause="wrong_result",
                failure_bucket="wrong_result:initial",
                failure_key="WRONG RESULT | origin initial",
            )
        return None


class TestOracleAndFuzzer(unittest.TestCase):
    def test_run_isolated_timeout_kills_process(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            run_isolated([sys.executable, "-c", "import time; time.sleep(10)"], timeout=0.2)

    def test_mock_campaign_minimization_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(
                backend="tilelang",
                seed=11,
                output_dir=tmp,
                slices=("cast",),
                scheduler="bayesian",
                cross_dsl=False,
                localize=False,
                minimize=True,
                minimize_budget=16,
            )
            fuzzer = TileFuzz(cfg)
            fuzzer.oracle = _MockOracle(cfg, "tilelang")
            stats1 = fuzzer.run(num_iterations=12, verbose=False)
            self.assertEqual(stats1.total_tested, 12)

            run_dir = fuzzer.output_dir
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["total_tested"], 12)
            self.assertEqual(summary["backend"], "tilelang")
            self.assertIsNotNone(summary["slices_bandit"])
            self.assertTrue((run_dir / "slice_state.json").exists())
            self.assertTrue((run_dir / "rng_state.json").exists())

            # Resume for 8 more tests
            resumed = TileFuzz(cfg, resume_dir=str(run_dir))
            resumed.oracle = _MockOracle(cfg, "tilelang")
            stats2 = resumed.run(num_iterations=8, verbose=False)
            self.assertEqual(stats2.total_tested, 20)
            summary2 = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary2["total_tested"], 20)

    def test_cross_dsl_verdict_and_localize_infer(self):
        self.assertEqual(cross_dsl_verdict([], ()), "no-other-dsl")
        self.assertEqual(cross_dsl_verdict([{"status": "passes"}], ("triton",)), "dsl-specific")
        self.assertEqual(cross_dsl_verdict([{"status": "same failure kind"}], ("triton",)), "shared")
        self.assertEqual(
            cross_dsl_verdict([{"status": "passes"}, {"status": "same failure kind"}], ("triton", "cutile")),
            "mixed",
        )

        ref_wrong = BugReport(
            bug_type=BugType.WRONG_RESULT,
            error_message="WRONG RESULT: mismatch",
            root_cause="wrong_result",
        )
        outcomes = [
            Outcome("rerun", "none", "", "-", SAME),
            Outcome("ptxas_O0", "ptxas optimizer", "", "DISABLE_PTXAS_OPT=1", PASS),
            Outcome("interpreter", "Triton compiler", "", "TRITON_INTERPRET=1", PASS),
        ]
        layer, conf, _ = infer("triton", ref_wrong, outcomes, [], wrong=True)
        self.assertEqual(layer, "ptxas optimizer")
        self.assertEqual(conf, "high")

        ref_cutile = BugReport(
            bug_type=BugType.COMPILE_CRASH,
            error_message="CompilerExecutionError: Return code 1",
            root_cause="cutile_compiler_error",
        )
        layer_c, conf_c, _ = infer(
            "cutile",
            ref_cutile,
            [Outcome("rerun", "none", "", "-", SAME), Outcome("opt0", "tileiras optimizer", "", "-", PASS)],
            [],
            wrong=False,
        )
        self.assertEqual(layer_c, "tileiras optimizer")
        self.assertEqual(conf_c, "high")


if __name__ == "__main__":
    unittest.main()
