"""Root-cause and failure-location classification across TileLang, Triton, and cuTile.

Patterns are wording-coupled to upstream compiler diagnostics (documented in
POTENTIAL_ISSUES.md). Ordering is intentional: clean harness rejections and
exact-check verdicts precede generic backend and runtime patterns.
"""
import re
from typing import Optional, Tuple

_INVARIANCE_LABELS = (
    "repeat determinism",
    "schedule invariance",
    "stage invariance",
    "loop-kind invariance",
    "pass-config invariance",
    "swizzle invariance",
    "layout invariance",
)

_CUTILE_PREFIX = "cuda.tile._exception."
_CUTILE_FRONTEND = (
    "unsupportedsyntaxerror",
    "typecheckingerror",
    "recursionlimiterror",
    "invalidvalueerror",
    "unsupportedfeatureerror",
    "staticevalerror",
    "staticexception",
    "staticassertionerror",
    "unsupportedcallerror",
)


def failure_location(error_message: str) -> str:
    """Smallest failing unit named in the diagnostic (invariance label, stage marker, pass, or C++ file)."""
    err = error_message.lower()
    for label in _INVARIANCE_LABELS:
        if "wrong result" in err and label in err:
            return label
    stages = re.findall(r"^TILESMITH_STAGE=(.*)$", error_message, flags=re.MULTILINE)
    if stages:
        return stages[-1]
    passes = re.findall(r"\b(?:tirx|tir|tvm|s_tir)\.(?:transform\.)?[A-Za-z_]\w*", error_message)
    if passes:
        return passes[-1]
    sources = re.findall(r"/([a-z_]+)\.cc:\d+", error_message)
    if sources:
        return sources[-1]
    return ""


def classify_tilelang(message: str) -> Optional[str]:
    err = message.lower()
    if "m_warp * n_warp" in err or "no valid warp partition" in err:
        return "warp_partition"
    if "for the current cuda mma emitter" in err:
        return "unsupported_feature"
    if "m must be divisible" in err or "kmperwarp" in err:
        return "alignment"
    if "unsupported k_dim" in err:
        return "unsupported_k_dim"
    if "stride" in err and "check failed" in err:
        return "stride_alignment"
    if "no available layout" in err or "layout infer conflict" in err:
        return "layout_inference"
    if "shared memory" in err or "shared_memory" in err or "out of resource" in err:
        return "shared_memory_overflow"
    if "dtype mismatch" in err:
        return "dtype_mismatch"
    if "isvalidcpasync" in err or "ptx_cp_async" in err or "cp_async" in err:
        return "ptx_async_boundary"
    if "internalerror" in err and ("check failed" in err or "codegen" in err):
        return "tilelang_codegen_error"
    if "tvm_kernels.cu" in err and (
        "detected in the compilation of" in err
        or re.search(r"\.(?:cu|h|hpp|cuh)\(\d+\): error", err)
    ):
        return "tilelang_cuda_compile_error"
    return None


def classify_triton(message: str) -> Optional[str]:
    err = message.lower()
    if "multiple values for argument" in err:
        return "codegen_duplicate_arg"
    if "expected dtype" in err and "but got" in err:
        return "dtype_unsupported_op"
    if "object has no attribute 'clamp'" in err or "has no attribute" in err:
        return "codegen_api_mismatch"
    if "passmanager::run failed" in err:
        return "triton_pass_failure"
    if "compilationerror" in err or "triton.compiler" in err:
        return "triton_compile_error"
    if "out of resources" in err:
        return "shared_memory_overflow"
    return None


def classify_cutile(message: str) -> Optional[str]:
    err = message.lower()
    if "tilesmith_cutile_crash=" in err:
        return "cutile_frontend_crash"
    if _CUTILE_PREFIX + "compilertimeouterror" in err:
        return "timeout"
    if _CUTILE_PREFIX + "compilerexecutionerror" in err:
        return "cutile_tileiras_failure"
    if _CUTILE_PREFIX + "internalcompilererror" in err or _CUTILE_PREFIX + "internalerror" in err:
        return "cutile_internal_error"
    if any(_CUTILE_PREFIX + name in err for name in _CUTILE_FRONTEND):
        return "cutile_frontend_error"
    if "minimum driver version required" in err or "'tileiras' compiler not found" in err:
        return "environment"
    return None


def classify_root_cause(error_message: str) -> str:
    err = error_message.lower()
    if "oracle unstable" in err:
        return "oracle_unstable"
    if "tilesmith_rejected=" in err:
        return "unsupported_feature"
    if "tilesmith_target=gfx" in err and "unsupported conversion from '" in err:
        return "unsupported_feature"
    if "tilesmith_target=" in err and "insufficient registers" in err:
        return "register_limit"
    if "wrong result" in err and "repeat determinism" in err:
        return "nondeterminism"
    if "wrong result" in err and "schedule invariance" in err:
        return "schedule_mismatch"
    if "wrong result" in err and "canary" in err:
        return "output_out_of_bounds"
    if "wrong result" in err:
        return "wrong_result"
    for fn in (classify_tilelang, classify_triton):
        result = fn(error_message)
        if result is not None:
            return result
    if "segfault" in err or "segmentation fault" in err or "signal 11" in err:
        return "segfault"
    if "cuda error" in err and ("alloc" in err or "out of memory" in err or "oom" in err):
        return "gpu_oom"
    if "cublas_status_alloc_failed" in err or "cublascreate" in err or "out of memory" in err:
        return "gpu_oom"
    if "assertion" in err and ("failed" in err or "error" in err):
        return "assertion_failure"
    if "timeout" in err:
        return "timeout"
    return "other"


def classify_with_location(error_message: str) -> Tuple[str, str]:
    return classify_root_cause(error_message), failure_location(error_message)
