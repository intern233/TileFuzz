"""Unified Declarative Knob Schema & Semi-Automated Compiler Flag Discovery (Pillar 10).

Centralizes common compiler/stress knob metadata (defaults, minimization priority,
target gating, symmetric pair relationships, and risk tags) in one declarative
registry and provides AST-based semi-automated flag discovery across TileLang
(`PassConfigKey`), Triton (`CUDAOptions`, `HIPOptions`, `amd_knobs`, `nvidia_knobs`),
and cuTile (`CompilerOptions`).
"""
from dataclasses import dataclass
from typing import Tuple

from tilefuzz.backends.inspect_dsl import (
    declared_cutile_options,
    declared_pass_keys,
    declared_triton_cuda_options,
    declared_triton_hip_options,
    declared_triton_knobs,
)

# Safety classifier tokens: flags containing these substrings alter I/O, paths,
# debugging, profiling, or numerical soundness (e.g., fast_math / disable_sync)
# and are automatically excluded from auto-discovered semantics-preserving toggles.
_UNSAFE_FLAG_TOKENS = (
    "debug", "dump", "path", "dir", "file", "log", "print", "verbose",
    "profile", "trace", "proton", "cache", "timeout", "fast_math", "fastmath",
    "unsafe", "disable_thread_storage_sync", "disable_sync", "extern_libs",
    "arch", "backend_name", "supported_", "deprecated_", "allowed_", "mock_",
    "swap_mir", "instrumentation", "fpsan", "libdevice", "libcuda", "libhip",
    "ptxas", "cuobjdump", "nvdisasm", "bitcode", "codegen_path",
)


def is_safe_semantics_flag(flag_name: str) -> bool:
    """Declarative safety filter classifying whether a newly introspected DSL flag is safe to toggle."""
    low = flag_name.lower()
    if any(tok in low for tok in _UNSAFE_FLAG_TOKENS):
        return False
    # Accept flags naming optimization / lowering / scheduling / layout / vectorization / fusion / occupancy passes.
    safe_prefixes = (
        "enable_", "disable_", "use_", "allow_", "force_", "merge_", "simplify",
        "tl.", "tirx.", "sched", "max_occupancy", "num_ctas", "num_worker_warps",
        "occupancy", "clc", "wgp_cu", "kpack", "waves_per_eu", "matrix_instr",
        "launch_cooperative", "sanitize_overflow", "scalarize_", "buffer_ops_",
    )
    return any(low.startswith(p) or p in low for p in safe_prefixes)


@dataclass(frozen=True)
class KnobSpec:
    """Declarative specification for one common cross-slice knob."""

    name: str
    backends: Tuple[str, ...]
    default: object
    min_order: int
    category: str                      # 'target' | 'emi' | 'pass' | 'opt' | 'launch'
    symmetric_partner: str = ""        # e.g. cfg_pass <-> cfg_pass2, cfg_amd <-> cfg_amd2
    triple_eligible: bool = True       # include in 3-way core_triples novelty tracking


COMMON_KNOB_SCHEMAS = (
    KnobSpec("cfg_target", ("tilelang", "triton", "cutile"), "native", 10, "target"),
    KnobSpec("cfg_emi", ("tilelang", "triton", "cutile"), "none", 20, "emi"),
    KnobSpec("cfg_amd2", ("triton",), "none", 30, "opt", symmetric_partner="cfg_amd"),
    KnobSpec("cfg_amd", ("triton",), "none", 31, "opt", symmetric_partner="cfg_amd2"),
    KnobSpec("cfg_pass2", ("tilelang",), "none", 40, "pass", symmetric_partner="cfg_pass"),
    KnobSpec("cfg_pass", ("tilelang",), "none", 41, "pass", symmetric_partner="cfg_pass2"),
    KnobSpec("cfg_opt_extra", ("triton",), "none", 50, "opt"),
    KnobSpec("cfg_maxnreg", ("triton",), 0, 55, "launch", triple_eligible=False),
    KnobSpec("cfg_fusion", ("triton",), 1, 56, "opt", triple_eligible=False),
    KnobSpec("cfg_stages", ("triton",), 0, 57, "launch", triple_eligible=False),
    KnobSpec("cfg_ftz", ("triton",), 1, 58, "opt", triple_eligible=False),
    KnobSpec("cfg_occupancy", ("cutile",), 0, 60, "launch", triple_eligible=False),
    KnobSpec("cfg_ctas", ("cutile",), 1, 61, "launch", triple_eligible=False),
    KnobSpec("cfg_worker_warps", ("cutile",), 0, 62, "launch"),
    KnobSpec("cfg_pdl", ("triton", "cutile"), "none", 65, "opt"),
    KnobSpec("cfg_static", ("cutile",), 0, 66, "opt", triple_eligible=False),
)

SCHEMA_BY_NAME = {spec.name: spec for spec in COMMON_KNOB_SCHEMAS}
SYMMETRIC_KNOB_PAIRS = (("cfg_pass", "cfg_pass2"), ("cfg_amd", "cfg_amd2"))
SCHEMA_TRIPLE_KNOBS = frozenset(spec.name for spec in COMMON_KNOB_SCHEMAS if spec.triple_eligible)
SCHEMA_MIN_ORDER = tuple(spec.name for spec in sorted(COMMON_KNOB_SCHEMAS, key=lambda s: s.min_order))
SCHEMA_SIMPLEST = {spec.name: spec.default for spec in COMMON_KNOB_SCHEMAS}


def introspect_backend_schema(backend: str) -> dict:
    """Semi-automatically introspect installed DSL options and classify safe candidate flags."""
    if backend == "tilelang":
        declared = declared_pass_keys() or frozenset()
        safe = sorted(k for k in declared if is_safe_semantics_flag(k))
        return {"backend": "tilelang", "declared_total": len(declared), "safe_candidates": safe}
    if backend == "triton":
        cuda = declared_triton_cuda_options() or frozenset()
        hip = declared_triton_hip_options() or frozenset()
        amd_k = declared_triton_knobs("amd") or frozenset()
        nv_k = declared_triton_knobs("nvidia") or frozenset()
        all_flags = cuda | hip | amd_k | nv_k
        safe = sorted(k for k in all_flags if is_safe_semantics_flag(k))
        return {
            "backend": "triton",
            "cuda_fields": len(cuda),
            "hip_fields": len(hip),
            "amd_knobs": len(amd_k),
            "nvidia_knobs": len(nv_k),
            "safe_candidates": safe,
        }
    if backend == "cutile":
        opts = declared_cutile_options() or frozenset()
        safe = sorted(k for k in opts if is_safe_semantics_flag(k))
        return {"backend": "cutile", "declared_total": len(opts), "safe_candidates": safe}
    return {"backend": backend, "declared_total": 0, "safe_candidates": []}
