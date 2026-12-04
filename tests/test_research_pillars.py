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
        pt_bw = {"cfg_target": "sm100", "cfg_opt_extra": "clc", "cfg_maxnreg": 0}
        drop_inert_configs(pt_bw)
        self.assertEqual(pt_bw["cfg_opt_extra"], "clc")
        if "clc" in TRITON_EXTRA_OPTS:
            opts = launch_options(pt_bw, "triton")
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
                        self.assertTrue("_emi_" in code or "T.clear(" in code or "+ 1) > 0" in code or "% 3) > 0" in code)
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

        # Idle anti-starvation: observe idle_arm 40 dry times, then advance global step by 500
        for _ in range(40):
            bandit.observe("idle_arm", seconds=1.0, bug_species_id=None, proxy_features={"r0"}, mode="exec")
        a_before, b_before, _ = bandit._posterior_params("idle_arm", "mix", cal)
        bandit.step += 500
        a_after, b_after, _ = bandit._posterior_params("idle_arm", "mix", cal)
        # Effective sample concentration shrinks sharply back toward prior -> zero starvation
        self.assertLess(a_after + b_after, a_before + b_before)
        self.assertGreaterEqual(a_after, bandit.alpha0)

    def test_rare_event_beta_pole_anti_collapse_and_mode_hierarchy(self):
        # Reproduce the exact cuTile rare-event regime (p_bar ~ 0.003, 22 arms, 1 early-bug arm).
        rng = random.Random(7)
        arms = [f"s{i}" for i in range(22)]
        cal = NoveltyCalibrator()
        bandit = DiscoveryBandit(arms, warmup=2, gamma=0.985, idle_gamma=0.992)
        for step in range(400):
            chosen = bandit.choose(arms, "mix", cal, rng)
            bug = f"b{step}" if (chosen == "s0" and bandit.arms["s0"].tests < 3) else None
            bandit.observe(chosen, seconds=1.0, bug_species_id=bug, proxy_features={f"f{step % 50}"}, mode="exec")
            cal.observe("exec", novel_proxy=(step < 50), novel_bug=(bug is not None))
        # Every arm must be visited (>= warmup) and saturated s0 must NOT hijack >30% of budget!
        self.assertTrue(all(bandit.arms[a].tests >= 2 for a in arms))
        self.assertLess(bandit.arms["s0"].tests / 400.0, 0.30)

        # Two-stage exec vs compile_only hierarchy prevents 4 compile_only targets from starving native.
        sched = SliceScheduler("cutile", names=("cast", "pipeline"), scheduler_mode="bayesian", candidates=4)
        exec_n = 0
        for _ in range(60):
            prog = sched.next(rng)
            if prog.params.get("cfg_target", "native") == "native":
                exec_n += 1
            sched.observe(prog, seconds=0.5)
        self.assertGreaterEqual(exec_n, 15)  # >= 25% exec vs ~17% flat cardinality dilution

    def test_symmetric_cross_slice_and_soft_quarantine(self):
        from tilefuzz.slices.minimize import matches

        # Symmetric cfg_pass <-> cfg_pass2 matching
        self.assertTrue(matches({"cfg_pass": "noasync", "cfg_pass2": "prop_cond"}, {"cfg_pass": "prop_cond"}))
        self.assertTrue(matches({"cfg_pass": "prop_cond", "cfg_pass2": "none"}, {"cfg_pass2": "prop_cond"}))
        self.assertFalse(matches({"cfg_pass": "noasync", "cfg_pass2": "novec"}, {"cfg_pass": "prop_cond"}))

        # Cross-slice global compiler-flag quarantine activates after >=3 hits across >=2 slices
        rng = random.Random(3)
        sched = SliceScheduler("tilelang", names=("cast", "reduce", "special"), scheduler_mode="bayesian")
        for sl, p1, p2 in (("cast", "prop_cond", "none"), ("reduce", "noasync", "prop_cond"), ("special", "novec", "prop_cond")):
            raw = SLICES[sl].sample(rng, "tilelang")
            raw["cfg_pass"], raw["cfg_pass2"] = p1, p2
            prog = make_program(sl, raw, "tilelang")
            sched.observe(prog, root_cause="tilelang_codegen_error", bucket="tilelang_codegen_error:f01d", seconds=1.0)
        self.assertTrue(any(k.get("cfg_pass") == "prop_cond" for k, _ in sched.global_cores))

        # Coarse cfg_target alone must NEVER become a global cross-slice quarantine core
        sched_t = SliceScheduler("triton", names=("cast", "reduce", "round"), scheduler_mode="bayesian")
        for sl in ("cast", "reduce", "round"):
            raw = SLICES[sl].sample(rng, "triton")
            raw["cfg_target"] = "sm80"
            raw["cfg_opt_extra"] = "none"
            raw["cfg_emi"] = "none"
            prog = make_program(sl, raw, "triton")
            sched_t.observe(prog, root_cause="triton_pass_failure", bucket="triton_pass_failure:sm80test", seconds=1.0)
        self.assertEqual(sched_t.global_cores, [])

        # Unminimized soft-core inference activates after >=4 hits in one slice
        for _ in range(4):
            raw = SLICES["cast"].sample(rng, "tilelang")
            raw["in_dt"], raw["out_dt"] = "f16", "u8"
            prog = make_program("cast", raw, "tilelang")
            sched.observe(prog, root_cause="tilelang_codegen_error", bucket="tilelang_codegen_error:soft1", seconds=1.0)
        self.assertTrue(any(b == "tilelang_codegen_error:soft1" for _, b in sched.states["cast"].soft_cores))

    def test_pillar5_pipeline_slice_all_backends_and_emi(self):
        rng = random.Random(99)
        cfg = Config(input_seed=1)
        sl = SLICES["pipeline"]
        for backend in ("tilelang", "triton", "cutile"):
            for s2 in ("row_max_sub", "row_sum_add", "col_sum_add", "cumsum_row", "transpose_add"):
                for s3 in ("cast_store", "clamp_cast", "chain_gemm", "atomic_colsum"):
                    with self.subTest(backend=backend, stage2=s2, stage3=s3):
                        raw = sl.sample(rng, backend)
                        raw["stage2"], raw["stage3"], raw["cfg_emi"] = s2, s3, "opaque_if"
                        prog = make_program("pipeline", raw, backend)
                        code = emit_slice(prog, cfg)
                        ast.parse(code)
                        self.assertIn("reference", code)

    def test_pillar6_sanitizer_attribution_filters_pytorch_keeps_dsl(self):
        from tilefuzz.sanitizer import parse_sanitizer_output

        # PyTorch CUB/ATen racecheck hazard must be 100% discarded (0% false positives)
        pytorch_race = """========= COMPUTE-SANITIZER
========= Error: Race reported between Read access at 0x100
=========     at void at::native::reduce_kernel<128, 1>(float*)
=========     by thread (0,0,0) in block (0,0,0) in cub::DeviceReduceKernel
========= RACECHECK SUMMARY: 1 hazard displayed (1 error, 0 warnings)
"""
        self.assertEqual(parse_sanitizer_output(pytorch_race, "racecheck"), [])

        # Real DSL kernel memcheck violation must be captured and attributed cleanly
        dsl_oob = """========= COMPUTE-SANITIZER
========= Invalid __global__ read of size 16 bytes
=========     at main_kernel_0(half*, half*, float*)
=========     by thread (31,0,0) in block (1,0,0)
=========     Address 0x7f000010 is out of bounds
========= ERROR SUMMARY: 1 error
"""
        found = parse_sanitizer_output(dsl_oob, "memcheck")
        self.assertEqual(len(found), 1)
        self.assertIn("Invalid __global__ read", found[0]["header"])
        self.assertIn("main_kernel_0", found[0]["frames"][0])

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

    def test_modular_runtime_and_stale_global_core_filter(self):
        from tilefuzz.slices.runtime import runtime_sources

        # Non-math Triton/TileLang omit both math & cuTile runtime blocks; cuTile includes cuTile helpers.
        tr_core = runtime_sources("triton", math=False)
        self.assertNotIn("def _slice_cutile_launch", tr_core)
        self.assertNotIn("def _slice_meval", tr_core)
        ct_core = runtime_sources("cutile", math=False)
        self.assertIn("def _slice_cutile_launch", ct_core)
        self.assertNotIn("def _slice_meval", ct_core)
        tr_math = runtime_sources("triton", math=True)
        self.assertIn("def _slice_meval", tr_math)
        self.assertNotIn("def _slice_cutile_launch", tr_math)

        # Restoring a legacy snapshot drops coarse cfg_target-only global_cores while keeping real flag cores.
        sched = SliceScheduler("triton", names=("cast",), scheduler_mode="bayesian")
        snap = sched.snapshot()
        snap["global_cores"] = [
            [{"cfg_target": "sm80"}, "triton_pass_failure:stale"],
            [{"cfg_target": "sm90", "cfg_opt_extra": "ws_on"}, "triton_pass_failure:real"],
        ]
        sched.restore(snap)
        self.assertEqual(len(sched.global_cores), 1)
        self.assertEqual(sched.global_cores[0][1], "triton_pass_failure:real")

    def test_pillar7_ir_guided_sanitizer_risk_and_dedup(self):
        from unittest.mock import patch
        from tilefuzz.sanitizer import lowering_risk_profile, risk_signature, should_audit

        rng = random.Random(42)
        p_cast = make_program("cast", dict(SLICES["cast"].sample(rng, "tilelang"), cfg_emi="none", cfg_pass="none", cfg_pass2="none"), "tilelang")
        p_pipe = make_program("pipeline", dict(SLICES["pipeline"].sample(rng, "tilelang"), cfg_emi="opaque_if", cfg_pass="smem_merge"), "tilelang")

        # Async/shared/barrier lowering profile -> strong racecheck + initcheck + synccheck scores
        low_smem = frozenset(("asm:cp.async", "call:tl::ptx_ldmatrix_x4", "call:__syncthreads", "call:buf_dyn_shmem"))
        scores_smem, tok_smem = lowering_risk_profile(p_pipe, low_smem)
        self.assertGreater(scores_smem["racecheck"], 2.0)
        self.assertGreater(scores_smem["initcheck"], 2.0)
        self.assertGreater(scores_smem["synccheck"], 2.0)

        # Vectorized global pointer + atomic lowering -> strong memcheck score
        low_mem = frozenset(("cast:uint4", "asm:atom.global.add", "ptx:ld.local.v4"))
        scores_mem, _ = lowering_risk_profile(p_cast, low_mem)
        self.assertGreater(scores_mem["memcheck"], scores_mem["synccheck"])

        # Trivial scalar lowering with no risk tokens -> much lower audit rate than risky lowering
        with patch("tilefuzz.sanitizer.find_compute_sanitizer", return_value="/usr/bin/compute-sanitizer"):
            r_triv = sum(
                should_audit(p_cast, 0.1, random.Random(i), lowering=frozenset(("ptx:add.f32",)))[0]
                for i in range(400)
            )
            r_risk = sum(
                should_audit(p_pipe, 0.1, random.Random(i), lowering=low_smem, fresh_lowering=True)[0]
                for i in range(400)
            )
            self.assertGreater(r_risk, r_triv * 5)

            # Audited risk-signature deduplication sharply lowers repeat audit rate
            sig = risk_signature(p_pipe, tok_smem)
            audited = {(sig, t) for t in ("memcheck", "synccheck", "initcheck", "racecheck")}
            r_dedup = sum(
                should_audit(p_pipe, 0.1, random.Random(i), lowering=low_smem, fresh_lowering=True, audited_sigs=audited)[0]
                for i in range(400)
            )
            self.assertLess(r_dedup, r_risk * 0.3)

    def test_pillar8_self_diff_oracle_peers_and_rich_fp(self):
        from tilefuzz.diff_oracle import build_self_diff_bundle, derive_diff_peer, is_pure_float_program

        rng = random.Random(13)
        cfg = Config(input_seed=0)

        # Foreign compile-only target and non-deterministic atomic slice must be skipped
        p_foreign = make_program("cast", dict(SLICES["cast"].sample(rng, "triton"), cfg_target="sm90"), "triton")
        self.assertIsNone(derive_diff_peer(p_foreign, rng))
        p_atomic = make_program("atomic", dict(SLICES["atomic"].sample(rng, "triton"), cfg_target="native"), "triton")
        self.assertIsNone(derive_diff_peer(p_atomic, rng))

        # Active EMI -> strips cfg_emi to 'none' on all 3 DSLs, and bundle parses cleanly
        for backend in ("tilelang", "triton", "cutile"):
            raw = SLICES["cast"].sample(rng, backend)
            raw["cfg_target"] = "native"
            raw["cfg_emi"] = "switch_cfg"
            raw["in_dt"] = "f32"
            raw["out_dt"] = "f32"
            raw["pre1_op"] = "add"
            raw["pre1_dt"] = "f32"
            raw["pre2_op"] = "none"
            raw["pre2_dt"] = "f32"
            raw["pre3_op"] = "none"
            raw["pre3_dt"] = "i32"  # inactive stage dtype must not disqualify pure-float check
            prog = make_program("cast", raw, backend)
            self.assertTrue(is_pure_float_program(prog))
            spec = derive_diff_peer(prog, rng)
            self.assertIsNotNone(spec)
            peer, axis, strict = spec
            self.assertEqual(peer.params["cfg_emi"], "none")
            self.assertTrue(axis.startswith("emi:"))
            self.assertTrue(strict)
            ca, cb, drv, rich = build_self_diff_bundle(prog, peer, axis, strict, cfg)
            self.assertTrue(rich)
            ast.parse(ca)
            ast.parse(cb)
            ast.parse(drv)

        # cuTile opt_level=3 default -> compares against opt_level=0
        raw_ct = SLICES["gemm"].sample(rng, "cutile")
        raw_ct["cfg_target"] = "native"
        raw_ct["cfg_emi"] = "none"
        raw_ct["cfg_worker_warps"] = 0
        raw_ct["cfg_occupancy"] = 0
        raw_ct["opt"] = 3
        prog_ct = make_program("gemm", raw_ct, "cutile")
        peer_ct, axis_ct, strict_ct = derive_diff_peer(prog_ct, rng)
        self.assertEqual(peer_ct.params["opt"], 0)
        self.assertEqual(axis_ct, "opt:3>0")
        self.assertFalse(strict_ct)

    def test_pillar9_contextual_bandit_and_core_boundary_mutation(self):
        from tilefuzz.slices.bandit import ContextualDiscoveryBandit, DiscoveryBandit
        from tilefuzz.slices.minimize import matches

        cal = NoveltyCalibrator()
        cb = ContextualDiscoveryBandit(("default", "emi", "opt_bundle", "emi_and_opt"), warmup=1)
        # Context A strikes bugs on emi_and_opt; context B goes dry on emi_and_opt and strikes on default
        for i in range(20):
            bug_a = f"ba_{i}" if i < 6 else None
            cb.observe("slice_A", "emi_and_opt", 1.0, bug_a, {"fa"}, mode="exec")
            cal.observe("exec", novel_proxy=(i == 0), novel_bug=(bug_a is not None))
            cb.observe("slice_A", "default", 1.0, None, {"fb"}, mode="exec")
            cal.observe("exec", novel_proxy=False, novel_bug=False)
            cb.observe("slice_B", "emi_and_opt", 1.0, None, {"fc"}, mode="exec")
            cal.observe("exec", novel_proxy=False, novel_bug=False)
            bug_b = f"bb_{i}" if i < 6 else None
            cb.observe("slice_B", "default", 1.0, bug_b, {"fd"}, mode="exec")
            cal.observe("exec", novel_proxy=(i == 0), novel_bug=(bug_b is not None))

        # Contextual posteriors must differentiate slice_A vs slice_B cleanly!
        self.assertGreater(
            cb.expected_rate("slice_A", "emi_and_opt", "mix", cal),
            cb.expected_rate("slice_A", "default", "mix", cal) * 2.0,
        )
        self.assertGreater(
            cb.expected_rate("slice_B", "default", "mix", cal),
            cb.expected_rate("slice_B", "emi_and_opt", "mix", cal) * 2.0,
        )

        # Backward-compatible restore from flat DiscoveryBandit snapshot (no 'cond' key)
        flat = DiscoveryBandit(("default", "emi"))
        flat.observe("emi", 1.0, "b1", {"f"}, mode="exec")
        restored_cb = ContextualDiscoveryBandit.restore(flat.snapshot())
        self.assertEqual(restored_cb.arms["emi"].tests, 1)
        self.assertEqual(restored_cb.cond, {})

        # Bug-core boundary mutation: stays at Hamming distance 1 from a 2-knob core (escapes quarantine!)
        rng = random.Random(101)
        sched = SliceScheduler("tilelang", names=("cast",), scheduler_mode="bayesian")
        core = {"cfg_pass": "index64", "cfg_pass2": "no_shuffle_elect", "cfg_target": "sm90"}
        p_dummy = make_program("cast", dict(SLICES["cast"].sample(rng, "tilelang"), **core), "tilelang")
        sched.add_core(p_dummy, core, "other:b128", "other")
        sched.states["cast"].buckets["other:b128"] = 5
        cand = sched._mutate_core_boundary("cast", SLICES["cast"], sched.states["cast"], SLICES["cast"].space("tilelang"), None, rng, None, transform=None)
        self.assertIsNotNone(cand)
        # Must NOT match the exact quarantined core, yet must preserve at least 2 of the 3 core knobs!
        self.assertFalse(matches(cand.params, core))
        kept_matches = sum(
            1 for k, v in core.items()
            if matches(cand.params, {k: v})
        )
        self.assertGreaterEqual(kept_matches, 2)

    def test_pillar10_knob_schema_amd_pairwise_and_gluon_fix(self):
        from tilefuzz.slices.base import amd_config_spec
        from tilefuzz.slices.knob_schema import introspect_backend_schema, is_safe_semantics_flag
        from tilefuzz.slices.minimize import matches

        # Declarative safety classifier
        self.assertTrue(is_safe_semantics_flag("tl.enable_auto_schedule"))
        self.assertTrue(is_safe_semantics_flag("wgp_cu_mode"))
        self.assertTrue(is_safe_semantics_flag("use_block_pingpong"))
        self.assertFalse(is_safe_semantics_flag("dump_amdgcn"))
        self.assertFalse(is_safe_semantics_flag("tl.enable_fast_math"))
        self.assertFalse(is_safe_semantics_flag("tl.disable_thread_storage_sync"))
        self.assertFalse(is_safe_semantics_flag("debug"))
        for b in ("tilelang", "triton", "cutile"):
            self.assertEqual(introspect_backend_schema(b)["backend"], b)

        # Pairwise AMD option canonicalization, conflict resolution, and RDNA gating
        p_amd = {"cfg_target": "gfx950", "cfg_amd": "nonk32", "cfg_amd2": "kpack2"}
        drop_inert_configs(p_amd)
        self.assertEqual((p_amd["cfg_amd"], p_amd["cfg_amd2"]), ("kpack2", "nonk32"))
        self.assertEqual(amd_config_spec(p_amd), "kpack2+nonk32")
        self.assertTrue(matches(p_amd, {"cfg_amd": "nonk32"}))
        self.assertTrue(matches(p_amd, {"cfg_amd2": "kpack2"}))

        p_conflict = {"cfg_target": "gfx950", "cfg_amd": "nonk16", "cfg_amd2": "nonk32"}
        drop_inert_configs(p_conflict)
        self.assertEqual((p_conflict["cfg_amd"], p_conflict["cfg_amd2"]), ("nonk16", "none"))

        p_rdna_off = {"cfg_target": "gfx942", "cfg_amd": "wgp_cu", "cfg_amd2": "kpack2"}
        drop_inert_configs(p_rdna_off)
        self.assertEqual((p_rdna_off["cfg_amd"], p_rdna_off["cfg_amd2"]), ("kpack2", "none"))

        p_rdna_on = {"cfg_target": "gfx1100", "cfg_amd": "wgp_cu", "cfg_amd2": "none"}
        drop_inert_configs(p_rdna_on)
        self.assertEqual(p_rdna_on["cfg_amd"], "wgp_cu")

        # Gluon slice must exclude ctas2 (fixes ctas_per_cga=1 parse error)
        g_space = SLICES["gluon"].space("triton")
        self.assertNotIn("ctas2", g_space.get("cfg_opt_extra", ()))
        self.assertEqual(g_space.get("cfg_amd2"), ("none",))

        # Legacy resume compatibility: pre-Pillar-10 Triton snapshot (no cfg_amd2, no cond, 4 strategies)
        rng = random.Random(2026)
        legacy_sched = SliceScheduler("triton", names=("cast", "gemm"), scheduler_mode="bayesian")
        snap = legacy_sched.snapshot()
        # Strip Pillar-9/10 fields to simulate a pre-upgrade checkpoint
        snap["bandits"]["strategies"]["arms"].pop("mutate_core_boundary", None)
        snap["bandits"]["targets"].pop("cond", None)
        snap["bandits"]["transforms"].pop("cond", None)
        legacy_p = SLICES["cast"].sample(rng, "triton")
        legacy_p.pop("cfg_amd2", None)
        snap["states"]["cast"]["interesting"] = [legacy_p]
        snap["states"]["cast"]["seeds"] = [[legacy_p, ["op:add"]]]
        restored = SliceScheduler("triton", names=("cast", "gemm"), scheduler_mode="bayesian")
        restored.restore(snap)
        for _ in range(15):
            prog = restored.next(rng)
            self.assertIsNotNone(prog)
            ast.parse(emit_slice(prog, Config(input_seed=0)))
            restored.observe(prog, seconds=0.5, lowering={"op:add"})


if __name__ == "__main__":
    unittest.main()
