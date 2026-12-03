"""Selective CUDA hardware-sanitizer secondary oracle (compute-sanitizer).

Functional 0-ULP output checking cannot detect silent memory-safety bugs
(out-of-bounds global/shared reads into allocator padding, uninitialized shared
memory reads, warp-barrier divergence, or shared-memory RAW/WAR/WAW data races
that happen not to lose a race on a single run).

This module runs NVIDIA `compute-sanitizer` (`memcheck`, `synccheck`,
`initcheck`, `racecheck`) selectively on executable programs that *passed*
functional verification, strictly filtering out PyTorch/ATen/CUB/cuBLAS frames
so only violations inside compiled DSL kernels (TileLang, Triton, cuTile) are
reported as bugs.
"""
import os
import re
import shutil

SANITIZER_TOOLS = ("memcheck", "synccheck", "initcheck", "racecheck")
_TOOL_WEIGHTS = (0.40, 0.25, 0.20, 0.15)

HIGH_RISK_SLICES = frozenset((
    "strided", "pipeline", "atomic", "schedule", "memory", "tlayout",
    "wspec", "gemm", "attention", "attnbwd", "loop", "warp", "thread",
))

HIGH_RISK_PASSES = frozenset((
    "merge_static_smem", "no_storage_rewrite", "smem_merge", "inplace",
    "auto_ws", "noasync", "novec256", "ldgstg", "alias", "index64",
))

_LIBRARY_FRAME_TOKENS = (
    "at::", "c10::", "cub::", "thrust::", "cutlass::", "nvjet_", "cudnn",
    "cublas", "ampere_", "hopper_", "volta_", "turing_", "sm80_", "sm89_",
    "sm90_", "elementwise_kernel", "vectorized_elementwise_kernel",
    "unrolled_elementwise_kernel", "reduce_kernel", "index_elementwise",
    "fill_kernel", "catarray", "distribution", "curand", "philox",
    "copy_kernel", "direct_copy_kernel", "legacy_elementwise", "radixsort",
    "device_radix_sort", "gemm_kernel", "gemvk", "splitkreduce",
)

_VIOLATION_HEADERS = (
    "invalid __global__",
    "invalid __shared__",
    "invalid __local__",
    "invalid __constant__",
    "misaligned",
    "out-of-range",
    "address is out of bounds",
    "barrier error",
    "divergent thread",
    "uninitialized __global__",
    "uninitialized __shared__",
    "uninitialized __local__",
    "error: race reported",
    "illegal instruction",
    "illegal address",
)

_FRAME_RE = re.compile(
    r"(?:\bat\s+(?:0x[0-9a-fA-F]+\s+in\s+)?|\bin\s+)([A-Za-z_][\w:<>*, &()\[\]]+)"
)

_SANITIZER_BIN = None


def find_compute_sanitizer() -> str:
    """Locate NVIDIA compute-sanitizer binary, or empty string if unavailable."""
    global _SANITIZER_BIN
    if _SANITIZER_BIN is None:
        found = shutil.which("compute-sanitizer")
        if not found:
            for cand in ("/usr/local/cuda/bin/compute-sanitizer", "/usr/bin/compute-sanitizer"):
                if os.path.isfile(cand) and os.access(cand, os.X_OK):
                    found = cand
                    break
        _SANITIZER_BIN = found or ""
    return _SANITIZER_BIN


def is_high_risk(program) -> bool:
    """True when `program` exercises memory/sync/layout-sensitive compiler paths."""
    p = program.params
    if program.slice in HIGH_RISK_SLICES:
        return True
    if p.get("cfg_emi", "none") != "none":
        return True
    if p.get("cfg_pass", "none") in HIGH_RISK_PASSES or p.get("cfg_pass2", "none") in HIGH_RISK_PASSES:
        return True
    if p.get("cfg_opt_extra", "none") != "none":
        return True
    if p.get("cfg_worker_warps", 0) not in (0, None):
        return True
    return False


def should_audit(program, base_prob: float, rng) -> tuple:
    """Decide whether to run compute-sanitizer on a passing executable program."""
    if base_prob <= 0.0 or not find_compute_sanitizer():
        return False, ""
    prob = min(0.35, base_prob * 2.5) if is_high_risk(program) else base_prob
    if rng.random() >= prob:
        return False, ""
    tool = rng.choices(SANITIZER_TOOLS, weights=_TOOL_WEIGHTS, k=1)[0]
    return True, tool


def _is_library_frame(frame: str) -> bool:
    low = frame.lower()
    return any(tok in low for tok in _LIBRARY_FRAME_TOKENS)


def _extract_frames(lines: list) -> list:
    frames = []
    for line in lines:
        low = line.lower()
        if "by thread" in low:
            # e.g. "by thread (0,0,0) in block (0,0,0) in kernel_name" or "by thread (0,0,0) in block (0,0,0)"
            parts = line.rsplit(" in ", 1)
            if len(parts) == 2:
                cand = parts[1].strip()
                if cand and not cand.lower().startswith(("block ", "block(", "warp ", "grid ")):
                    frames.append(cand.split("(", 1)[0].strip() or cand)
            continue
        m = _FRAME_RE.search(line)
        if m:
            cand = m.group(1).strip()
            if (
                cand
                and not cand.startswith("0x")
                and cand.lower() not in ("block", "thread", "warp", "grid", "shared", "global", "local")
                and not cand.lower().startswith(("block ", "block(", "0x"))
            ):
                frames.append(cand)
    return frames


def parse_sanitizer_output(output: str, tool: str) -> list:
    """Parse compute-sanitizer output and return only DSL-kernel violations.

    Every violation whose frames belong exclusively to PyTorch / ATen / CUB /
    cuBLAS / CUTLASS runtime kernels is discarded to guarantee 0% false
    positives from reference tensor computations.
    """
    blocks = []
    cur = []
    for raw in (output or "").splitlines():
        if not raw.startswith("========="):
            continue
        body = raw[9:].strip()
        if not body:
            if cur:
                blocks.append(cur)
                cur = []
            continue
        low = body.lower()
        if low.startswith((
            "compute-sanitizer",
            "error summary:",
            "racecheck summary:",
            "target application returned",
            "program hit",
            "warning:",
            "info:",
            "note:",
        )):
            continue
        if any(h in low for h in _VIOLATION_HEADERS):
            if cur:
                blocks.append(cur)
            cur = [body]
        elif cur:
            cur.append(body)
    if cur:
        blocks.append(cur)

    dsl_violations = []
    for blk in blocks:
        header = blk[0]
        if not any(h in header.lower() for h in _VIOLATION_HEADERS):
            continue
        frames = _extract_frames(blk)
        # Require an explicit non-library GPU kernel frame to avoid PyTorch/CUB false positives.
        dsl_frames = [f for f in frames if not _is_library_frame(f)]
        if not dsl_frames:
            continue
        dsl_violations.append({
            "tool": tool,
            "header": header,
            "frames": dsl_frames[:4],
            "text": "\n".join(blk[:12]),
        })
    return dsl_violations


def build_sanitizer_command(tool: str, base_cmd: list) -> list:
    """Wrap `base_cmd` under NVIDIA compute-sanitizer."""
    binary = find_compute_sanitizer()
    if not binary:
        raise RuntimeError("compute-sanitizer binary not found")
    cmd = [
        binary,
        "--tool",
        tool,
        "--error-exitcode",
        "77",
        "--print-limit",
        "8",
    ]
    if tool == "racecheck":
        cmd.extend(["--racecheck-report", "hazard"])
    cmd.extend(base_cmd)
    return cmd
