"""Tests for STADS, Bayesian discovery-rate, and Uniform slice schedulers."""
import random
import unittest

from tilefuzz.slices import SLICES, make_program
from tilefuzz.slices.bandit import DiscoveryBandit, NoveltyCalibrator
from tilefuzz.slices.scheduler import SliceScheduler, variable_knobs


class TestSchedulerAndBandit(unittest.TestCase):
    def test_stads_aetg_lowering_seeds_and_snapshot(self):
        rng = random.Random(42)
        sched = SliceScheduler("tilelang", names=("cast", "gemm"), scheduler_mode="stads", candidates=8)
        for i in range(12):
            prog = sched.next(rng)
            self.assertIsNotNone(prog)
            lowering = {f"cuda:op_{i}", "cuda:common"} if i % 2 == 0 else None
            sched.observe(prog, root_cause=None, bucket=None, seconds=0.5, lowering=lowering)
        self.assertGreater(sched.lowering_stats()["features"], 0)
        self.assertGreater(sched.lowering_stats()["seeds"], 0)

        snap = sched.snapshot()
        restored = SliceScheduler("tilelang", names=("cast", "gemm"), scheduler_mode="stads")
        restored.restore(snap)
        self.assertEqual(restored.stats(), sched.stats())

    def test_uniform_scheduler_baseline(self):
        rng = random.Random(1)
        sched = SliceScheduler("triton", names=("cast", "reduce"), scheduler_mode="uniform")
        self.assertFalse(sched.adaptive)
        seen = set()
        for _ in range(20):
            prog = sched.next(rng)
            seen.add(prog.slice)
            sched.observe(prog, seconds=0.2)
        self.assertEqual(seen, {"cast", "reduce"})
        self.assertIsNone(sched.bandit_stats())

    def test_bayesian_scheduler_end_to_end_and_snapshot(self):
        rng = random.Random(7)
        sched = SliceScheduler("triton", names=("cast", "gemm", "reduce"), scheduler_mode="bayesian", candidates=8)
        for i in range(25):
            prog = sched.next(rng)
            self.assertIsNotNone(prog)
            if i == 5:
                sched.observe(prog, root_cause="wrong_result", bucket="wrong_result:abc", seconds=1.0, lowering={"ptx:a"})
            else:
                sched.observe(prog, seconds=0.5, lowering={f"ptx:f{i % 7}"})
        bstats = sched.bandit_stats()
        self.assertIsNotNone(bstats)
        self.assertIn("calibrator", bstats)
        self.assertIn("strategies", bstats)
        self.assertIn("targets", bstats)
        self.assertGreater(sched.calibrator.total_bugs(), 0)

        snap = sched.snapshot()
        restored = SliceScheduler("triton", names=("cast", "gemm", "reduce"), scheduler_mode="bayesian")
        restored.restore(snap)
        self.assertEqual(restored.bandit_stats(), bstats)

    def test_bandit_shifts_away_from_depleted_and_slow_arms(self):
        rng = random.Random(99)
        cal = NoveltyCalibrator()
        bandit = DiscoveryBandit(("depleted", "productive", "slow"))

        # Arm 'depleted' found 2 bugs early, then repeated the same bugs & proxies 40 times.
        for i in range(40):
            bug = f"bug_{i % 2}"
            bandit.observe("depleted", seconds=1.0, bug_species_id=bug, proxy_features={"p0", "p1"})
            cal.observe("exec", novel_proxy=(i == 0), novel_bug=(i < 2))

        # Arm 'productive' keeps finding unique bugs & proxies quickly.
        for i in range(15):
            bug = f"prod_bug_{i}" if i % 3 == 0 else None
            bandit.observe("productive", seconds=1.0, bug_species_id=bug, proxy_features={f"q_{i}"})
            cal.observe("exec", novel_proxy=True, novel_bug=(bug is not None))

        # Arm 'slow' has the same yield as 'productive' but costs 10x longer per test.
        for i in range(15):
            bug = f"slow_bug_{i}" if i % 3 == 0 else None
            bandit.observe("slow", seconds=10.0, bug_species_id=bug, proxy_features={f"r_{i}"})
            cal.observe("exec", novel_proxy=True, novel_bug=(bug is not None))

        r_dep = bandit.expected_rate("depleted", "exec", cal)
        r_prod = bandit.expected_rate("productive", "exec", cal)
        r_slow = bandit.expected_rate("slow", "exec", cal)
        self.assertGreater(r_prod, r_dep * 5.0)
        self.assertGreater(r_prod, r_slow * 5.0)

        counts = {"depleted": 0, "productive": 0, "slow": 0}
        for _ in range(200):
            counts[bandit.choose(("depleted", "productive", "slow"), "exec", cal, rng)] += 1
        self.assertGreater(counts["productive"], 150)

    def test_calibrator_shrinkage_when_repeat_tests_zero(self):
        cal = NoveltyCalibrator()
        for i in range(20):
            cal.observe("exec", novel_proxy=True, novel_bug=(i == 0))
        q1, q0 = cal.q1_q0("exec")
        # With zero repeat tests observed, q0 shrinks to empirical rate (~0.05), never 0.5
        self.assertLess(q0, 0.1)
        self.assertAlmostEqual(q1, q0, places=5)
        # Once repeat tests observe 0 bugs, q1 rises well above q0
        for _ in range(40):
            cal.observe("exec", novel_proxy=False, novel_bug=False)
        q1_after, q0_after = cal.q1_q0("exec")
        self.assertGreater(q1_after, q0_after * 5.0)

    def test_fixed_structure_ablation_keeps_structure_fixed(self):
        rng = random.Random(3)
        sched = SliceScheduler("tilelang", names=("cast",), structures=2, structure_seed=5)
        free = variable_knobs(SLICES["cast"], "tilelang", dtypes=False)
        allowed = sched.structures("cast")
        self.assertEqual(len(allowed), 2)
        for _ in range(15):
            prog = sched.next(rng)
            struct = {k: v for k, v in prog.params.items() if k not in free}
            self.assertIn(struct, allowed)


if __name__ == "__main__":
    unittest.main()
