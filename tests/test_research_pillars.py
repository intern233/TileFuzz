"""Unit tests for the 4 research pillars: optspace, GPU Tile-EMI, special/strided, discounted bandit."""
import ast
import random
import unittest

from tilefuzz.config import Config
from tilefuzz.slices import SLICES, emit_slice, make_program
from tilefuzz.slices.bandit import DiscoveryBandit, NoveltyCalibrator
from tilefuzz.slices.base import TILELANG_PASSES, drop_inert_configs, launch_options
from tilefuzz.slices.emi import EMI_MODES, emi_rewrite
from tilefuzz.slices.optspace import merge_tilelang_passes, tilelang_passes_conflict
from tilefuzz.slices.scheduler import SliceScheduler, core_triples
from tilefuzz.slices.special import _special_pair_values
from tilefuzz.slices.twin import semantics


class TestResearchPillars(unittest.TestCase):
    def test_pillar1_tilelang_pairwise_pass_merge_and_gating(self):
        # Nested tirx.Simplify dicts deep-merge cleanly
        merged = merge_tilelang_passes(TILELANG_PASSES, "prop_cond", "bool_branch")
        self.assertEqual(
            merged,
            {
                "tirx.Simplify": {
                    "propagate_knowns_to_prove_conditional": True,
                    "apply_constraints_to_boolean_branches": True,
                }
            },
        )
        self.assertTrue(tilelang_passes_conflict("regs0", "regs10"))
        self.assertTrue(tilelang_passes_conflict("smem_merge", "smem_noreuse"))

        # Canonicalization: sorted, conflict-free, Hopper-only passes dropped on native
        p = {"cfg_target": "native", "cfg_pass": "no_tma", "cfg_pass2": "index64"}
        drop_inert_configs(p)
        self.assertEqual(p["cfg_pass"], "index64")
        self.assertEqual(p["cfg_pass2"], "none")

        p2 = {"cfg_target": "sm90", "cfg_pass": "novec", "cfg_pass2": "index64"}
        drop_inert_configs(p2)
        self.assertEqual((p2["cfg_pass"], p2["cfg_pass2"]), ("index64", "novec"))

        # Triton Hopper/Blackwell option gating (respects installed Triton introspection)
        from tilefuzz.slices.base import TRITON_EXTRA_OPTS

        pt = {"cfg_target": "sm80", "cfg_opt_extra": "clc", "cfg_maxnreg": 0}
        drop_inert_configs(pt)
        self.assertEqual(pt["cfg_opt_extra"], "none")
        pt_hp = {"cfg_target": "sm90", "cfg_opt_extra": "ctas2", "cfg_maxnreg": 0}
        drop_inert_configs(pt_hp)
        self.assertEqual(pt_hp["cfg_opt_extra"], "ctas2")
        if "ctas2" in TRITON_EXTRA_OPTS:
            self.assertEqual(launch_options(pt_hp, "triton").get("num_ctas"), 2)
        pt_bw = {"cfg_target": "sm100", "cfg_opt_extra": "ctas2_clc", "cfg_maxnreg": 0}
        drop_inert_configs(pt_bw)
        self.assertEqual(pt_bw["cfg_opt_extra"], "ctas2_clc")
        if "ctas2_clc" in TRITON_EXTRA_OPTS:
            opts = launch_options(pt_bw, "triton")
            self.assertEqual(opts.get("num_ctas"), 2)
            self.assertTrue(opts.get("clc"))

        # cuTile num_worker_warps forwarding
        pc = {"cfg_worker_warps": 4, "cfg_ctas": 2, "cfg_target": "sm90"}
        opts_c = launch_options(pc, "cutile")
        self.assertEqual(opts_c.get("num_worker_warps"), 4)
        self.assertEqual(opts_c.get("num_ctas"), 2)

    def test_pillar2_gpu_tile_emi_all_modes_and_twin_invariance(self):
        rng = random.Random(17)
        cfg = Config(input_seed=0)
        for backend in ("tilelang", "triton", "cutile"):
            raw = SLICES["cast"].sample(rng, backend)
            raw["cfg_emi"] = "none"
            base_prog = make_program("cast", raw, backend)
            base_sem = semantics(base_prog, cfg)
            for mode in EMI_MODES:
                with self.subTest(backend=backend, emi=mode):
                    p = dict(base_prog.params, cfg_emi=mode)
                    prog = make_program("cast", p, backend)
                    code = emit_slice(prog, cfg)
                    ast.parse(code)
                    if mode != "none":
                        self.assertTrue("_emi_" in code or "T.clear(" in code or "+ 1) > 0" in code)
                    # EMI must not change semantic identity for cross-DSL twins
                    self.assertEqual(semantics(prog, cfg), base_sem)

    def test_pillar3_special_and_strided_slices_all_backends(self):
        # Cross-process determinism of special value tables
        xs1, ys1 = _special_pair_values("f32", 64, "nan_inf", 0)
        xs2, ys2 = _special_pair_values("f32", 64, "nan_inf", 0)
        self.assertEqual([repr(v) for v in xs1], [repr(v) for v in xs2])
        self.assertEqual([repr(v) for v in ys1], [repr(v) for v in ys2])

        rng = random.Random(55)
        cfg = Config(input_seed=3)
        for sl_name in ("special", "strided"):
            sl = SLICES[sl_name]
            for backend in ("tilelang", "triton", "cutile"):
                with self.subTest(slice=sl_name, backend=backend):
                    for _ in range(10):
                        prog = make_program(sl_name, sl.sample(rng, backend), backend)
                        code = emit_slice(prog, cfg)
                        ast.parse(code)
                        if sl_name == "special":
                            # Verify PLAN literal (containing inf/nan) evaluates cleanly without NameError
                            ns = {}
                            for ln in code.splitlines():
                                if ln.startswith(("inf, nan =", "PLAN =")):
                                    exec(ln, ns)
                            self.assertIn("PLAN", ns)

    def test_pillar4_discounted_bandit_quarantine_decay_and_antistarvation(self):
        cal = NoveltyCalibrator()
        bandit = DiscoveryBandit(("old_vein", "fresh_vein", "idle_arm"), gamma=0.95, idle_gamma=0.99)

        # old_vein finds 3 unique bugs in tests 0..2, then goes dry for 80 tests (old singletons stay count=1!)
        for i in range(83):
            bug = f"old_b{i}" if i < 3 else None
            bandit.observe("old_vein", seconds=1.0, bug_species_id=bug, proxy_features={"p0"}, mode="exec")
            cal.observe("exec", novel_proxy=(i == 0), novel_bug=(bug is not None))

        # fresh_vein starts finding bugs recently
        for i in range(10):
            bug = f"new_b{i}" if i >= 7 else None
            bandit.observe("fresh_vein", seconds=1.0, bug_species_id=bug, proxy_features={f"q{i}"}, mode="exec")
            cal.observe("exec", novel_proxy=True, novel_bug=(bug is not None))

        # Discounted posterior MUST strongly prefer fresh_vein over old_vein despite old_vein having 3 singletons!
        r_old = bandit.expected_rate("old_vein", "mix", cal)
        r_fresh = bandit.expected_rate("fresh_vein", "mix", cal)
        self.assertGreater(r_fresh, r_old * 4.0)

        # Idle anti-starvation: observe idle_arm 20 dry times, then advance global step by 500
        for _ in range(20):
            bandit.observe("idle_arm", seconds=1.0, bug_species_id=None, proxy_features={"r0"}, mode="exec")
        a_before, b_before, _ = bandit._posterior_params("idle_arm", "mix", cal)
        bandit.step += 500
        a_after, b_after, _ = bandit._posterior_params("idle_arm", "mix", cal)
        # Effective sample concentration (a + b) shrinks sharply -> variance widens -> zero starvation
        self.assertLess(a_after + b_after, (a_before + b_before) * 0.2)

    def test_pillar4_inverse_freq_and_3way_novelty_plus_transform_bandit(self):
        rng = random.Random(21)
        sched = SliceScheduler("tilelang", names=("cast", "special", "strided"), scheduler_mode="bayesian", candidates=8)
        for i in range(30):
            prog = sched.next(rng)
            self.assertIsNotNone(prog)
            sched.observe(prog, seconds=0.5, lowering={f"tl:f{i % 12}"})
        bstats = sched.bandit_stats()
        self.assertIn("transforms", bstats)
        self.assertIn("crossover", bstats["strategies"])

        # Inverse-frequency + 3-way novelty strictly decreases as the same params repeat
        st = sched.states["cast"]
        sample_p = make_program("cast", SLICES["cast"].sample(rng, "tilelang"), "tilelang")
        score_before = st.novelty_score(sample_p.params)
        self.assertTrue(core_triples(sample_p.params))
        for _ in range(5):
            sched.observe(sample_p, seconds=0.5)
        score_after = st.novelty_score(sample_p.params)
        self.assertLess(score_after, score_before * 0.4)

        # Full snapshot/restore round-trip including transforms bandit and pair/triple counts
        snap = sched.snapshot()
        restored = SliceScheduler("tilelang", names=("cast", "special", "strided"), scheduler_mode="bayesian")
        restored.restore(snap)
        self.assertEqual(restored.bandit_stats(), sched.bandit_stats())


if __name__ == "__main__":
    unittest.main()
