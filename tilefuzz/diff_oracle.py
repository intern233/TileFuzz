"""Metamorphic Same-Backend Self-Differential Oracle on Rich IEEE-754 Inputs (Pillar 8).

Breaks the dyadic-integer exact-oracle restriction shared by template fuzzers:
given a passing executable program P, derives a semantically equivalent same-backend
counterpart P_peer differing ONLY along a semantics-preserving compilation axis
(Tile-EMI CFG transform, compiler pass toggle, optimization level -O0 vs -O3, or
worker-warp / scheduler option), and executes BOTH on identical GPU inputs inside
one isolated subprocess.

For pure floating-point deterministic kernels (no integer-truncation / floor / ceil
discontinuities), replaces `_slice_values` with rich non-dyadic IEEE-754 mantissas
(irrational-scaled normal floats, near-subnormals, and signed zeros within the
slice's legalized `[lo, hi]` interval), catching mantissa, narrowing, denormal, and
optimization-level miscompilations without requiring a bit-exact Python reference.
"""
import textwrap

from tilefuzz.program import SliceProgram
from tilefuzz.slices import SLICES, emit_slice, make_program

# Slices with inherently non-deterministic parallel atomic ordering or custom multi-stage setups
# where same-backend floating-point reassociation can differ unpredictably.
_SKIP_SLICES = frozenset(("atomic", "edge"))

# Slices whose primary math involves dot/reduction accumulation where -O0 vs -O3 or pass toggles
# may legitimately contract FMA or reorder floating-point summation by a few ULPs.
_REASSOC_SLICES = frozenset((
    "gemm", "pipeline", "attention", "attnbwd", "linattn", "decode",
    "reduce", "scan", "conv", "gmm", "moe", "bsparse", "scaled",
    "schedule", "wspec", "loop", "math", "thread", "warp",
))

_FLOAT_DTYPES = frozenset(("f16", "bf16", "f32", "f64", "f8e4", "f8e5"))
_KNOWN_DTYPES = _FLOAT_DTYPES | frozenset(("i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "bool"))
_DISCONTINUOUS_OPS = frozenset((
    "floor", "ceil", "div", "mod", "select",
    "shl", "shr", "and", "or", "xor", "clmul", "wadd", "wsub", "wmul",
))
_DISCONTINUOUS_KINDS = frozenset(("argmax", "argmin", "xor_sum"))
_NO_RICH_FP_SLICES = frozenset((
    "special", "round", "math", "pyfront", "moe", "bsparse", "decode", "dynshape", "scaled", "gluon",
))


def is_deterministic_for_diff(program: SliceProgram) -> bool:
    """True if `program` has deterministic native-exec semantics suitable for self-differential testing."""
    sl = program.slice
    p = program.params
    if p.get("cfg_target", "native") != "native":
        return False
    if sl in _SKIP_SLICES:
        return False
    if sl == "pipeline" and p.get("stage3") == "atomic_colsum":
        return False
    if sl == "schedule" and p.get("atom", "none") != "none":
        return False
    if sl in ("conv", "compose") and p.get("store") == "atomic":
        return False
    return True


def is_pure_float_program(program: SliceProgram) -> bool:
    """True when all active dtype knobs are floats and no step introduces integer/floor discontinuities."""
    if program.slice in _NO_RICH_FP_SLICES:
        # These slices either construct special value tables directly or use integer indices/thresholds.
        return False
    p = program.params
    if program.slice == "schedule" and p.get("kind") != "gemm":
        return False
    if p.get("kind") in _DISCONTINUOUS_KINDS:
        return False
    dtype_vals = []
    for k, v in p.items():
        if not isinstance(v, str):
            continue
        if k == "dt" or k == "mma_dt" or (k == "acc" and v in _KNOWN_DTYPES):
            dtype_vals.append(v)
        elif k.endswith("_dt"):
            # Ignore inactive pre*/post* stage dtypes when the corresponding *_op is 'none'.
            op_key = k[:-3] + "_op"
            if op_key in p and p[op_key] == "none":
                continue
            dtype_vals.append(v)
    if not dtype_vals or not all(v in _FLOAT_DTYPES for v in dtype_vals):
        return False
    for k, v in p.items():
        if (k == "op" or k.endswith("_op")) and v in _DISCONTINUOUS_OPS:
            return False
    return True


def derive_diff_peer(program: SliceProgram, rng):
    """Derive `(peer_program, axis_label, strict_bitwise)` for same-backend differential testing.

    Returns `None` when no sound semantics-preserving differential axis applies.
    Never toggles `cfg_fusion` or `cfg_ftz` (which deliberately change FP rounding semantics).
    """
    if not is_deterministic_for_diff(program):
        return None

    p = dict(program.params)
    backend = program.backend
    space = SLICES[program.slice].space(backend)
    reassoc = (
        program.slice in _REASSOC_SLICES
        or (program.slice == "strided" and p.get("op") in ("reduce_col", "reduce_row"))
    )

    # 1. Strip active EMI transform back to 'none' (metamorphic EMI oracle: EMI(P) == P).
    if p.get("cfg_emi", "none") != "none":
        peer_p = dict(p, cfg_emi="none")
        return make_program(program.slice, peer_p, backend), f"emi:{p['cfg_emi']}>none", not reassoc

    # 2. Strip active TileLang compiler pass bundle back to default {}.
    if backend == "tilelang" and (p.get("cfg_pass", "none") != "none" or p.get("cfg_pass2", "none") != "none"):
        label = f"pass:{p.get('cfg_pass', 'none')}"
        if p.get("cfg_pass2", "none") != "none":
            label += f"+{p['cfg_pass2']}"
        peer_p = dict(p, cfg_pass="none")
        if "cfg_pass2" in peer_p:
            peer_p["cfg_pass2"] = "none"
        return make_program(program.slice, peer_p, backend), label, not reassoc

    # 3. Strip active cuTile worker_warps / occupancy, or compare opt_level against -O0.
    if backend == "cutile":
        if p.get("cfg_worker_warps", 0) not in (0, None):
            peer_p = dict(p, cfg_worker_warps=0)
            return make_program(program.slice, peer_p, backend), f"ww:{p['cfg_worker_warps']}>0", not reassoc
        if p.get("cfg_occupancy", 0) not in (0, None):
            peer_p = dict(p, cfg_occupancy=0)
            return make_program(program.slice, peer_p, backend), f"occ:{p['cfg_occupancy']}>0", not reassoc
        if "opt" in space and 0 in space["opt"] and p.get("opt", 3) != 0:
            peer_p = dict(p, opt=0)
            if "opt2" in peer_p:
                peer_p["opt2"] = 0
            if "pair" in peer_p:
                peer_p["pair"] = 0
            return make_program(program.slice, peer_p, backend), f"opt:{p.get('opt', 3)}>0", False

    # 4. Strip active Triton optimization options (excluding cfg_fusion / cfg_ftz).
    if backend == "triton":
        if p.get("cfg_opt_extra", "none") != "none":
            peer_p = dict(p, cfg_opt_extra="none")
            return make_program(program.slice, peer_p, backend), f"opt:{p['cfg_opt_extra']}>none", not reassoc
        if p.get("cfg_maxnreg", 0) not in (0, None):
            peer_p = dict(p, cfg_maxnreg=0)
            return make_program(program.slice, peer_p, backend), f"maxnreg:{p['cfg_maxnreg']}>0", False
        if p.get("cfg_stages", 0) not in (0, None):
            peer_p = dict(p, cfg_stages=0)
            return make_program(program.slice, peer_p, backend), f"stages:{p['cfg_stages']}>0", False

    # 5. Default program -> synthesize an active semantics-preserving peer (opt/EMI differential).
    if "cfg_emi" in space and len(space["cfg_emi"]) > 1:
        mode = rng.choice([m for m in space["cfg_emi"] if m != "none"])
        peer_p = dict(p, cfg_emi=mode)
        peer = make_program(program.slice, peer_p, backend)
        if peer.params != program.params:
            return peer, f"synth_emi:none>{mode}", not reassoc

    if backend == "tilelang" and "cfg_pass" in space:
        cands = [c for c in ("novec", "nocse", "no_storage_rewrite") if c in space["cfg_pass"]]
        if cands:
            chosen = rng.choice(cands)
            peer = make_program(program.slice, dict(p, cfg_pass=chosen), backend)
            if peer.params != program.params:
                return peer, f"synth_pass:none>{chosen}", not reassoc

    return None


_DRIVER_TEMPLATE = textwrap.dedent("""\
    import importlib.util
    import os
    import sys
    import torch

    RICH_FP = {rich_fp!r}
    STRICT_BITWISE = {strict_bitwise!r}
    AXIS = {axis!r}
    SLICE_NAME = {slice_name!r}


    def _load_mod(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod


    def _rich_slice_values(shape, lo, hi, frac, seed, salt):
        g = torch.Generator().manual_seed(seed * 1000003 + salt + 7919)
        span = float(hi) - float(lo)
        if span <= 0.0:
            return torch.full(tuple(shape), float(lo), dtype=torch.float64)
        # Full-mantissa continuous non-dyadic values inside [lo, hi]
        u = torch.rand(tuple(shape), generator=g, dtype=torch.float64)
        vals = float(lo) + span * u
        flat = vals.reshape(-1)
        n = flat.numel()
        # Inject signed zero & near-subnormal magnitudes when 0 lies strictly inside [lo, hi]
        if float(lo) < 0.0 < float(hi) and n >= 8:
            flat[0] = -0.0
            flat[1] = 0.0
            flat[2] = min(float(hi), 1e-4)
            flat[3] = max(float(lo), -1e-4)
            flat[4] = min(float(hi), 6.103515625e-5)  # fp16 smallest normal
            flat[5] = max(float(lo), -6.103515625e-5)
        return vals


    def _run_module(mod):
        captured = []
        if RICH_FP and hasattr(mod, "_slice_values"):
            mod._slice_values = _rich_slice_values

        def _cap_compare(actual, expected, label):
            captured.append((str(label), actual.detach().cpu().clone()))

        def _cap_mcheck(got, want, label, fmt, ulps, signed_zero):
            captured.append((str(label), got.detach().cpu().clone()))

        if hasattr(mod, "_slice_compare"):
            mod._slice_compare = _cap_compare
        if hasattr(mod, "_slice_mcheck"):
            mod._slice_mcheck = _cap_mcheck
        mod.main()
        return captured


    def _check_pair(a, b, idx):
        if tuple(a.shape) != tuple(b.shape):
            raise RuntimeError(f"WRONG RESULT: self_diff({{AXIS}}, rich_fp={{RICH_FP}}) slice={{SLICE_NAME}} output #{{idx}} shape {{tuple(a.shape)}} != {{tuple(b.shape)}}")
        if not a.dtype.is_floating_point:
            if not torch.equal(a, b):
                diff = (a != b).nonzero()
                first = tuple(int(v) for v in diff[0])
                raise RuntimeError(
                    f"WRONG RESULT: self_diff({{AXIS}}, rich_fp={{RICH_FP}}) slice={{SLICE_NAME}} "
                    f"differs at {{diff.shape[0]}}/{{a.numel()}} elements; first {{first}}: "
                    f"got {{a[first].item()!r}} vs peer {{b[first].item()!r}}"
                )
            return

        af = a.double()
        bf = b.double()
        nan_a, nan_b = torch.isnan(af), torch.isnan(bf)
        if not torch.equal(nan_a, nan_b):
            bad = (nan_a != nan_b).nonzero()
            first = tuple(int(v) for v in bad[0])
            raise RuntimeError(
                f"WRONG RESULT: self_diff({{AXIS}}, rich_fp={{RICH_FP}}) slice={{SLICE_NAME}} "
                f"NaN mismatch at {{bad.shape[0]}}/{{a.numel()}} elements; first {{first}}: "
                f"got {{af[first].item()!r}} vs peer {{bf[first].item()!r}}"
            )
        inf_a, inf_b = torch.isinf(af), torch.isinf(bf)
        if not torch.equal(inf_a, inf_b) or (bool(inf_a.any()) and not torch.equal(af[inf_a], bf[inf_b])):
            bad = ((inf_a != inf_b) | (inf_a & (af != bf))).nonzero()
            first = tuple(int(v) for v in bad[0])
            raise RuntimeError(
                f"WRONG RESULT: self_diff({{AXIS}}, rich_fp={{RICH_FP}}) slice={{SLICE_NAME}} "
                f"Inf mismatch at {{bad.shape[0]}}/{{a.numel()}} elements; first {{first}}: "
                f"got {{af[first].item()!r}} vs peer {{bf[first].item()!r}}"
            )

        finite = (~nan_a) & (~inf_a)
        if not bool(finite.any()):
            return
        dt_name = str(a.dtype)
        if "float8" in dt_name:
            rtol, atol = 0.25, 0.1
        elif STRICT_BITWISE:
            # Tight tolerance for non-reassociating transforms (handles occasional 1-ULP FMA contraction).
            if "float64" in dt_name:
                rtol, atol = 1e-12, 1e-14
            elif "float32" in dt_name:
                rtol, atol = 1e-5, 1e-6
            elif "bfloat16" in dt_name:
                rtol, atol = 2e-2, 1e-3
            else:
                rtol, atol = 5e-3, 1e-4
        else:
            # Conservative FMA / accumulation-order tolerance for GEMM / reduction / -O0 vs -O3 diffs.
            if "float64" in dt_name:
                rtol, atol = 1e-9, 1e-11
            elif "float32" in dt_name:
                rtol, atol = 2e-3, 5e-4
            elif "bfloat16" in dt_name:
                rtol, atol = 6e-2, 2e-2
            else:
                rtol, atol = 2e-2, 1e-2

        diff = torch.abs(af - bf)
        scale = torch.maximum(torch.abs(af), torch.abs(bf))
        bad_mask = finite & (diff > (atol + rtol * scale))
        if bool(bad_mask.any()):
            bad = bad_mask.nonzero()
            first = tuple(int(v) for v in bad[0])
            raise RuntimeError(
                f"WRONG RESULT: self_diff({{AXIS}}, rich_fp={{RICH_FP}}) slice={{SLICE_NAME}} "
                f"differs at {{bad.shape[0]}}/{{a.numel()}} elements; first {{first}}: "
                f"got {{af[first].item()!r}} vs peer {{bf[first].item()!r}}"
            )


    def main():
        here = os.path.dirname(os.path.abspath(__file__))
        mod_a = _load_mod("diff_prog_a", os.path.join(here, "prog_a.py"))
        mod_b = _load_mod("diff_prog_b", os.path.join(here, "prog_b.py"))
        try:
            outs_a = _run_module(mod_a)
            outs_b = _run_module(mod_b)
        except Exception as exc:
            # Clean front-end rejection on the synthesized peer is not a differential bug.
            for m in (mod_a, mod_b):
                if hasattr(m, "_slice_reject"):
                    m._slice_reject(exc)
            raise
        if not outs_a or not outs_b:
            print("SELF_DIFF_SKIPPED_EMPTY")
            return
        # Compare the first variant's outputs from A and B (ignoring repeat-run duplicates).
        n_cmp = min(len(outs_a), len(outs_b))
        for idx in range(n_cmp):
            _check_pair(outs_a[idx][1], outs_b[idx][1], idx)
        print("SELF_DIFF_PASSED")


    if __name__ == "__main__":
        main()
""")


def build_self_diff_bundle(program: SliceProgram, peer: SliceProgram, axis: str, strict_bitwise: bool, config):
    """Return `(prog_a_code, prog_b_code, driver_code, rich_fp)` for isolated self-diff execution."""
    rich_fp = is_pure_float_program(program)
    code_a = emit_slice(program, config)
    code_b = emit_slice(peer, config)
    driver = _DRIVER_TEMPLATE.format(
        rich_fp=rich_fp,
        strict_bitwise=strict_bitwise,
        axis=axis,
        slice_name=program.slice,
    )
    return code_a, code_b, driver, rich_fp
