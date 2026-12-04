"""Lowered-IR-guided CUDA hardware-sanitizer secondary oracle (Pillar 7).

Functional 0-ULP output checking cannot detect silent memory-safety bugs
(out-of-bounds global/shared reads into allocator padding, uninitialized shared
memory reads, warp-barrier divergence, or shared-memory RAW/WAR/WAW data races
that happen not to lose a race on a single run).

Instead of blind uniform sampling, this module scores each passing executable
kernel directly from its observed lowered IR / PTX / CUDA features (`lowering`)
plus compiler-transform metadata, computes a per-tool risk profile across
(`memcheck`, `synccheck`, `initcheck`, `racecheck`), boosts auditing on novel
lowering paths, and deduplicates clean audits by lowered risk signature.
"""
import hashlib
import os
import re
import shutil

SANITIZER_TOOLS = ("memcheck", "synccheck", "initcheck", "racecheck")
_FALLBACK_WEIGHTS = (0.40, 0.25, 0.20, 0.15)

HIGH_RISK_SLICES = frozenset((
    "strided", "pipeline", "atomic", "schedule", "memory", "tlayout",
    "wspec", "gemm", "attention", "attnbwd", "loop", "warp", "thread",
))

HIGH_RISK_PASSES = frozenset((
    "merge_static_smem", "no_storage_rewrite", "smem_merge", "inplace",
    "auto_ws", "noasync", "novec256", "ldgstg", "alias", "index64",
))

# Lowered IR / PTX / CUDA feature substrings mapped to per-tool risk affinity.
_IR_TOOL_TOKENS = {
    "racecheck": (
        "cp.async", "ldmatrix", "mma", "wgmma", "tma", "bar.sync", "syncthreads",
        "local_store", "local_alloc", "async_copy", "st.shared", "ld.shared",
        "mbarrier", "shfl", "scan", "buf_dyn_shmem", "shared",
    ),
    "synccheck": (
        "bar.", "barrier", "syncthreads", "warpsync", "shfl", "vote",
        "elect", "warp_specialize", "mbarrier", "redux",
    ),
    "memcheck": (
        "cast:uint4", "cast:float4", "cast:int4", "cast:short4", "cast:half",
        "atom", "red.", "ld.local", "st.local", "ldg", "stg",
        "gather", "scatter", "tma", "cp.async",
    ),
    "initcheck": (
        "local_alloc", "alloc_shared", "buf_dyn_shmem", "st.shared",
        "ld.shared", "cp.async", "ld.local", "st.local", "smem",
    ),
}

_SMEM_PASSES = frozenset(("smem_merge", "merge_static_smem", "inplace", "no_storage_rewrite", "smem_noreuse"))
_MEM_PASSES = frozenset(("ldgstg", "index64", "alias", "novec256", "novec", "noasync"))
_SYNC_PASSES = frozenset(("let_inline", "no_shuffle_elect", "auto_ws", "unswitch_else", "replay_binds"))

_MEM_SLICES = frozenset(("strided", "memory", "atomic", "bsparse", "decode", "conv", "gmm"))
_SYNC_SLICES = frozenset(("pipeline", "schedule", "wspec", "warp", "thread", "scan", "loop", "attention", "attnbwd"))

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


def lowering_risk_profile(program, lowering=None) -> tuple:
    """Compute per-tool risk scores and matched lowered-IR risk tokens.

    Returns `(scores_dict, matched_tokens_frozenset)` where `scores_dict` maps
    each tool in `SANITIZER_TOOLS` to a non-negative risk intensity.
    """
    scores = {tool: 0.0 for tool in SANITIZER_TOOLS}
    matched = set()
    p = program.params

    # 1. White-box lowered-IR / PTX / CUDA feature scoring.
    if lowering:
        low_feats = [f.lower() for f in lowering]
        for tool, tokens in _IR_TOOL_TOKENS.items():
            hits = set()
            for tok in tokens:
                if any(tok in feat for feat in low_feats):
                    hits.add(tok)
            if hits:
                # Sub-linear saturation so many copies of one family don't drown others.
                scores[tool] += min(4.0, 1.0 + 0.65 * (len(hits) - 1))
                matched.update(f"{tool}:{tok}" for tok in hits)

    # 2. Compiler-transform and slice-level risk modifiers.
    if p.get("cfg_emi", "none") != "none":
        scores["synccheck"] += 1.5
        scores["racecheck"] += 1.0
        matched.add("cfg:emi")

    passes = {p.get("cfg_pass", "none"), p.get("cfg_pass2", "none")} - {"none", None}
    if passes & _SMEM_PASSES:
        scores["initcheck"] += 2.0
        scores["racecheck"] += 1.5
        matched.add("cfg:smem_pass")
    if passes & _MEM_PASSES:
        scores["memcheck"] += 2.0
        matched.add("cfg:mem_pass")
    if passes & _SYNC_PASSES:
        scores["synccheck"] += 1.8
        scores["racecheck"] += 1.0
        matched.add("cfg:sync_pass")

    if p.get("cfg_opt_extra", "none") != "none":
        scores["memcheck"] += 1.0
        scores["racecheck"] += 1.0
        matched.add("cfg:triton_extra")

    if p.get("cfg_worker_warps", 0) not in (0, None):
        scores["racecheck"] += 1.5
        scores["synccheck"] += 1.5
        matched.add(f"cfg:ww={p.get('cfg_worker_warps')}")

    if program.slice in _MEM_SLICES:
        scores["memcheck"] += 1.0
    if program.slice in _SYNC_SLICES:
        scores["racecheck"] += 0.8
        scores["synccheck"] += 0.8

    return scores, frozenset(matched)


def risk_signature(program, matched_tokens) -> str:
    """Compact signature deduplicating repeated clean audits of the same lowered risk class."""
    raw = "|".join([program.backend, program.slice] + sorted(matched_tokens))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def should_audit(
    program,
    base_prob: float,
    rng,
    lowering=None,
    fresh_lowering: bool = False,
    audited_sigs=None,
) -> tuple:
    """Decide whether and which compute-sanitizer tool to run on a passing program.

    Uses lowered-IR risk stratification when `lowering` is observed, boosts novel
    lowering paths, selects the sanitizer tool proportionally to its IR-derived
    risk score, and down-weights already cleanly-audited risk signatures.
    Returns `(run_bool, tool_name)` (or `(False, '')`).
    """
    if base_prob <= 0.0 or not find_compute_sanitizer():
        return False, ""

    scores, matched = lowering_risk_profile(program, lowering)
    total_risk = sum(scores.values())

    if lowering:
        # White-box IR-guided probability scaling.
        if total_risk <= 0.0:
            prob = base_prob * 0.15
        else:
            # Smoothly scales from 1.0x up to 3.0x base_prob with risk intensity.
            scale = min(3.0, 0.8 + 0.35 * total_risk)
            if fresh_lowering:
                scale = min(3.5, scale * 1.4)
            prob = min(0.40, base_prob * scale)
    else:
        prob = min(0.35, base_prob * 2.5) if is_high_risk(program) else base_prob

    # Tool selection: proportional to IR risk profile (fallback to default weights if flat).
    if total_risk > 0.0:
        weights = [scores[t] + 0.05 for t in SANITIZER_TOOLS]
    else:
        weights = list(_FALLBACK_WEIGHTS)
    tool = rng.choices(SANITIZER_TOOLS, weights=weights, k=1)[0]

    # Risk-signature deduplication: strongly down-weight repeated clean audits of identical IR profile.
    if audited_sigs is not None and matched:
        sig_key = (risk_signature(program, matched), tool)
        if sig_key in audited_sigs:
            prob *= 0.15

    if rng.random() >= prob:
        return False, ""
    return True, tool


def _is_library_frame(frame: str) -> bool:
    low = frame.lower()
    return any(tok in low for tok in _LIBRARY_FRAME_TOKENS)


def _extract_frames(lines: list) -> list:
    frames = []
    for line in lines:
        low = line.lower()
        if "by thread" in low:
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
