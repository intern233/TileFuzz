"""Auto-introspected semantics-preserving compiler option spaces & combinatorial bundles.

Replaces fixed single-flag presets with runtime AST introspection of each installed
DSL's PassConfigKey / CUDAOptions / CompilerOptions, filtering to semantics-preserving
optimization & lowering flags and enabling pairwise flag composition (TileLang
cfg_pass + cfg_pass2, Triton cfg_opt_extra bundles, cuTile num_worker_warps/num_ctas).
"""
from tilefuzz.backends.inspect_dsl import (
    declared_cutile_options,
    declared_pass_keys,
    declared_triton_cuda_options,
    declared_triton_hip_options,
)

# Core TileLang semantics-preserving pass presets (always valid on TileLang >= 0.1.14).
_TILELANG_BASE_PASSES = {
    "none": {},
    "index64": {"tl.config_index_bitwidth": 64},
    "novec": {"tirx.disable_vectorize": True},
    "nocse": {"tirx.disable_cse_tir": True},
    "noasync": {"tl.enable_async_copy": False},
    "ldgstg": {"tl.enable_lower_ldgstg": True, "tl.enable_lower_ldgstg_predicated": True},
    "smem_merge": {"tl.enable_aggressive_shared_memory_merge": True},
    "smem_noreuse": {"tl.disable_shared_memory_reuse": True},
    "let_inline": {"tl.force_let_inline": True},
    "inplace": {"tl.storage_rewrite_detect_inplace": True},
    "no_unswitch": {"tl.disable_loop_unswitching": True},
    "unswitch_else": {"tl.loop_unswitching_allow_non_trivial_else": True},
    "reducer_baseline": {"tl.reducer_force_baseline": True},
    "io_aware": {"tl.layout_cost_model": "io-aware"},
    "alias": {"tirx.noalias": False},
    "regs0": {"tl.ptxas_register_usage_level": 0},
    "regs10": {"tl.ptxas_register_usage_level": 10},
}

# Introspection-gated semantics-preserving TileLang passes (strictly excluding debug,
# I/O dump paths, and deliberately unsound switches like disable_thread_storage_sync
# or enable_fast_math). Each entry maps name -> (required_pass_keys, pass_config_dict).
_TILELANG_INTROSPECTED_PASSES = {
    "auto_ws": ({"tl.enable_auto_warp_specialization"}, {"tl.enable_auto_warp_specialization": "role_based"}),
    "no_storage_rewrite": ({"tirx.disable_storage_rewrite"}, {"tirx.disable_storage_rewrite": True}),
    "merge_static_smem": ({"tirx.merge_static_smem"}, {"tirx.merge_static_smem": True}),
    "no_shuffle_elect": ({"tl.disable_shuffle_elect"}, {"tl.disable_shuffle_elect": True}),
    "novec256": ({"tl.disable_vectorize_256"}, {"tl.disable_vectorize_256": True}),
    "no_tma": ({"tl.disable_tma_lower"}, {"tl.disable_tma_lower": True}),
    "no_wgmma": ({"tl.disable_wgmma"}, {"tl.disable_wgmma": True}),
    "no_ws": ({"tl.disable_warp_specialized"}, {"tl.disable_warp_specialized": True}),
    "fp32x2_red": ({"tl.enable_fp32x2_reduction"}, {"tl.enable_fp32x2_reduction": True}),
    "replay_binds": (
        {"tl.if_stmt_binding_inline_replayable_binds"},
        {"tl.if_stmt_binding_inline_replayable_binds": True},
    ),
    "auto_sched": ({"tl.enable_auto_schedule"}, {"tl.enable_auto_schedule": True}),
    "prop_cond": ({"tirx.Simplify"}, {"tirx.Simplify": {"propagate_knowns_to_prove_conditional": True}}),
    "prop_expr": ({"tirx.Simplify"}, {"tirx.Simplify": {"propagate_knowns_to_simplify_expressions": True}}),
    "bool_ors": ({"tirx.Simplify"}, {"tirx.Simplify": {"convert_boolean_to_and_of_ors": True}}),
    "bool_branch": ({"tirx.Simplify"}, {"tirx.Simplify": {"apply_constraints_to_boolean_branches": True}}),
}

# TileLang passes that only affect Hopper+ (sm_90+) lowering; dropped on older targets.
HOPPER_ONLY_TILELANG_PASSES = frozenset(("auto_ws", "no_tma", "no_wgmma", "no_ws"))

# Conflicting TileLang pass pairs (mutually contradictory settings on the same pass).
_TILELANG_CONFLICTS = (
    frozenset(("regs0", "regs10")),
    frozenset(("smem_merge", "smem_noreuse")),
    frozenset(("no_unswitch", "unswitch_else")),
    frozenset(("auto_ws", "no_ws")),
)


def tilelang_pass_catalog() -> dict:
    """Build the semantics-preserving TileLang pass table for the installed release."""
    catalog = dict(_TILELANG_BASE_PASSES)
    declared = declared_pass_keys()
    # When TileLang is absent (CPU-only tests), expose the full catalog so tests exercise it.
    for name, (required, cfg) in _TILELANG_INTROSPECTED_PASSES.items():
        if declared is None or required <= declared:
            catalog[name] = cfg
    return catalog


def tilelang_passes_conflict(p1: str, p2: str) -> bool:
    if p1 == "none" or p2 == "none" or p1 == p2:
        return False
    pair = frozenset((p1, p2))
    return any(pair == c for c in _TILELANG_CONFLICTS)


def merge_tilelang_passes(catalog: dict, p1: str, p2: str = "none") -> dict:
    """Deep-merge one or two TileLang pass presets (including nested tirx.Simplify dicts)."""
    merged = {}
    for name in (p1, p2):
        if not name or name == "none" or name not in catalog:
            continue
        for key, value in catalog[name].items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = {**merged[key], **value}
            elif isinstance(value, dict):
                merged[key] = dict(value)
            else:
                merged[key] = value
    return merged


# Triton extra CUDAOptions bundles (introspection-gated against CUDAOptions fields).
_TRITON_EXTRA_SPECS = {
    "none": (set(), {}),
    "no_lsr": ({"disable_lsr"}, {"disable_lsr": True}),
    "sched4reg": ({"sched4reg"}, {"sched4reg": True}),
    "no_overflow": ({"sanitize_overflow"}, {"sanitize_overflow": False}),
    "coop": ({"launch_cooperative_grid"}, {"launch_cooperative_grid": True}),
    "occ2": ({"max_occupancy"}, {"max_occupancy": 2}),
    "lsr_sched": ({"disable_lsr", "sched4reg"}, {"disable_lsr": True, "sched4reg": True}),
    "occ_sched": ({"max_occupancy", "sched4reg"}, {"max_occupancy": 2, "sched4reg": True}),
    "ctas2": ({"num_ctas"}, {"num_ctas": 2}),
    "clc": ({"clc"}, {"clc": True}),
}

HOPPER_ONLY_TRITON_OPTS = frozenset(("ctas2",))
BLACKWELL_ONLY_TRITON_OPTS = frozenset(("clc",))
BLACKWELL_TARGETS = ("sm100", "sm120")


def triton_extra_catalog() -> dict:
    """Build the semantics-preserving Triton CUDAOptions bundle table."""
    declared = declared_triton_cuda_options()
    out = {}
    for name, (required, opts) in _TRITON_EXTRA_SPECS.items():
        if declared is None or required <= declared:
            out[name] = opts
    return out


def cutile_worker_warps_space() -> tuple:
    """Valid num_worker_warps values (0 = compiler default) when supported by cuda.tile."""
    declared = declared_cutile_options()
    if declared is None or "num_worker_warps" in declared:
        return (0, 1, 2, 4, 8)
    return (0,)


# Triton AMD option conflict pairs and RDNA-only gating (Pillar 10).
RDNA_TARGETS = frozenset(("gfx1100",))
RDNA_ONLY_AMD_OPTS = frozenset(("wgp_cu",))
_AMD_CONFLICTS = (
    frozenset(("nonk16", "nonk32")),
    frozenset(("coexec", "expert")),
    frozenset(("nobuffer", "noatomics")),
    frozenset(("nobuffer", "smallrange")),
)


def triton_amd_conflict(a1: str, a2: str) -> bool:
    if a1 == "none" or a2 == "none" or a1 == a2:
        return False
    pair = frozenset((a1, a2))
    return any(pair == c for c in _AMD_CONFLICTS)


def triton_amd_catalog(base_names: tuple) -> tuple:
    """Extend Triton AMD options with AST-introspected HIPOptions fields."""
    declared = declared_triton_hip_options()
    out = list(base_names)
    extras = (
        ("wgp_cu", "wgp_cu_mode"),
        ("coop_hip", "launch_cooperative_grid"),
    )
    for name, field in extras:
        if name not in out and (declared is None or field in declared):
            out.append(name)
    return tuple(out)
