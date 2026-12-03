"""IEEE-754 special-value and integer-boundary slice (Triton, TileLang, cuTile).

Closes the exact-dyadic value blind spot by testing deterministic IEEE-754 special
values (NaN, +-0.0, +-Inf, +-FLT_MAX, powers of two) and two's-complement extreme
integer boundaries (INT_MIN, INT_MIN+1, INT_MAX, -1, 0, 1, UINT_MAX) across
operations with unambiguous bit-level semantics. Uses exact reference checking
(_slice_mcheck with NaN equivalence and signed-zero verification).
"""
from .base import (
    CUTILE_OPT_LEVELS,
    GUARD,
    IMPORTS,
    Slice,
    cutile_dtype_knobs,
    legalize_cutile_configs,
    pair_variants,
)
from .cast import cutile_launch, cutile_load, cutile_store, tilelang_launch
from .chain import cast_allowed
from .dtypes import DTYPES
from .runtime import SOURCES

FLOAT_DTS = ("f16", "bf16", "f32", "f64", "f8e4", "f8e5")
INT_DTS = ("i8", "i16", "i32", "i64", "u8")
ALL_DTS = FLOAT_DTS + INT_DTS

FLOAT_OPS = ("neg", "abs", "cmp_eq", "cmp_lt", "cmp_le", "isnan_sel", "select_lt", "add", "sub", "mul", "cast")
INT_OPS = ("bit_not", "bit_xor", "bit_and", "bit_or", "cmp_lt", "cmp_eq", "select_lt", "min", "max", "shr", "cast")
ALL_OPS = tuple(dict.fromkeys(FLOAT_OPS + INT_OPS))

# Small finite value tables per dtype category (exact in every target format).
_FLOAT_SPEC = {
    "f16": (0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 65504.0, -65504.0, float("inf"), float("-inf"), float("nan")),
    "bf16": (0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 3.3895313892515355e38, -3.3895313892515355e38, float("inf"), float("-inf"), float("nan")),
    "f32": (0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 3.4028234663852886e38, -3.4028234663852886e38, float("inf"), float("-inf"), float("nan")),
    "f64": (0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 1.7976931348623157e308, -1.7976931348623157e308, float("inf"), float("-inf"), float("nan")),
    # e4m3fn has no Inf (only finite values up to +-448 and NaN)
    "f8e4": (0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 448.0, -448.0, float("nan")),
    "f8e5": (0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 57344.0, -57344.0, float("inf"), float("-inf"), float("nan")),
}


def _int_table(dt: str) -> tuple:
    d = DTYPES[dt]
    if d.kind == "uint":
        mx = int(d.maxval)
        return (0, 1, 2, 7, 127, 128, mx - 1, mx)
    mn, mx = int(d.minval), int(d.maxval)
    return (mn, mn + 1, -2, -1, 0, 1, 2, mx - 1, mx)


def _special_pair_values(dt: str, n: int, regime: str, seed: int):
    """Deterministic Python lists (xs, ys) of length n exercising IEEE-754 / int boundaries."""
    import random
    import zlib

    salt = zlib.crc32(f"{dt}:{n}:{regime}".encode())
    rng = random.Random(seed * 1000003 + salt)
    if DTYPES[dt].is_float:
        base = list(_FLOAT_SPEC[dt])
        if regime == "signed_zero":
            pool = [0.0, -0.0, 1.0, -1.0, 2.0, -2.0]
        elif regime == "nan_inf":
            pool = [v for v in base if v != 2.0 and v != -2.0]
        else:
            pool = base
    else:
        pool = list(_int_table(dt))
    xs, ys = [], []
    # Deterministically hit all (a, b) diagonal and cross pairs first, then fill randomly.
    k = len(pool)
    for i in range(n):
        if i < k * k:
            xs.append(pool[i // k])
            ys.append(pool[i % k])
        else:
            xs.append(rng.choice(pool))
            ys.append(rng.choice(pool))
    return xs, ys


def _cast_safe(src: str, dst: str, backend: str) -> bool:
    if src == dst or not DTYPES[dst].torch:
        return False
    if not cast_allowed(src, dst, backend):
        return False
    # Only test float->float or int->int casts (float->int on NaN/Inf is undefined in hardware).
    if DTYPES[src].is_float != DTYPES[dst].is_float:
        return False
    # Narrowing Inf into f8e4 (which lacks Inf) has backend-specific saturation vs NaN semantics.
    if dst == "f8e4" and src != "f8e4":
        return False
    # Narrowing signed->unsigned or signed/unsigned mix can be backend-specific on negatives.
    if not DTYPES[src].is_float and DTYPES[src].kind != DTYPES[dst].kind:
        return False
    return True


class SpecialSlice(Slice):
    name = "special"
    backends = ("triton", "tilelang", "cutile")
    pre_steps = 0
    post_steps = 0
    CONFIGS = ("cfg_ftz",)
    SIMPLEST = {"dt": "f32", "out_dt": "f32", "op": "neg", "regime": "nan_inf", "n": 64}

    def space(self, backend):
        space = {
            "dt": ALL_DTS,
            "out_dt": ALL_DTS,
            "op": ALL_OPS,
            "regime": ("nan_inf", "signed_zero", "extreme"),
            "n": (32, 64, 128, 256),
            "pair": (0, 1),
        }
        if backend == "triton":
            space.update(warps=(1, 2, 4, 8), warps2=(1, 2, 4, 8), dynamic=(0, 1))
        elif backend == "cutile":
            space.update(opt=CUTILE_OPT_LEVELS, opt2=CUTILE_OPT_LEVELS)
        else:
            space.update(threads=(32, 64, 128, 256), threads2=(32, 64, 128, 256), stage=("global", "fragment", "shared"))
        space.update(self.config_space(backend))
        return space

    def legalize(self, params, backend):
        space = self.space(backend)
        for knob, values in space.items():
            if params.get(knob) not in values:
                params[knob] = values[0]
        for knob in list(params):
            if knob not in space:
                del params[knob]
        if backend == "cutile":
            cutile_dtype_knobs(params, ["dt", "out_dt"])
            legalize_cutile_configs(params)

        dt = params["dt"]
        is_float = DTYPES[dt].is_float
        # FP8 supports load/cast/select/cmp only (no arithmetic in fp8).
        if DTYPES[dt].is_fp8:
            allowed_ops = ("cast",)
        elif is_float:
            allowed_ops = FLOAT_OPS
        else:
            allowed_ops = INT_OPS
        if params["op"] not in allowed_ops:
            params["op"] = allowed_ops[0]
        op = params["op"]

        # cuTile does not support bitwise ~ on uint or shift_r >= bits; keep shift amount small (1).
        if op == "bit_not" and DTYPES[dt].kind == "uint":
            params["op"] = op = "bit_xor"
        # TileLang bit_not on i8/i16 can differ from Python int; keep bitwise ops clean.
        if backend == "tilelang" and op == "shr" and DTYPES[dt].kind == "int" and dt in ("i8", "i16"):
            params["dt"] = dt = "i32"
        if backend == "cutile" and op in ("bit_not", "bit_xor", "bit_and", "bit_or", "shr") and dt == "u8":
            params["dt"] = dt = "i32"

        if op in ("cmp_eq", "cmp_lt", "cmp_le"):
            params["out_dt"] = "i32"
        elif op == "cast":
            if not _cast_safe(dt, params["out_dt"], backend):
                fallback = next((d for d in ALL_DTS if _cast_safe(dt, d, backend)), None)
                if fallback is None:
                    params["dt"] = dt = "f32"
                    params["out_dt"] = "f16"
                else:
                    params["out_dt"] = fallback
        else:
            params["out_dt"] = dt

        if not DTYPES[dt].is_float:
            params["regime"] = "extreme"

        if backend == "tilelang":
            for knob in ("threads", "threads2"):
                if params["n"] % params[knob]:
                    params[knob] = max(t for t in (32, 64, 128, 256) if params["n"] % t == 0 or t == 32)
        pair_variants(params, backend)
        return {
            "backend": backend,
            "dt": params["dt"],
            "out_dt": params["out_dt"],
            "op": params["op"],
            "regime": params["regime"],
            "n": params["n"],
        }

    def triton_kernel(self, params, plan):
        n, dt, out_dt, op = plan["n"], plan["dt"], plan["out_dt"], plan["op"]
        t_in, t_out = DTYPES[dt].triton, DTYPES[out_dt].triton
        exprs = {
            "neg": "r = -x",
            "abs": "r = tl.abs(x)",
            "cmp_eq": "r = (x == y).to(tl.int32)",
            "cmp_lt": "r = (x < y).to(tl.int32)",
            "cmp_le": "r = (x <= y).to(tl.int32)",
            "isnan_sel": "r = tl.where(x == x, x, y)",
            "select_lt": "r = tl.where(x < y, x, y)",
            "add": "r = x + y",
            "sub": "r = x - y",
            "mul": "r = x * y",
            "cast": f"r = x.to({t_out})",
            "bit_not": "r = ~x",
            "bit_xor": "r = x ^ y",
            "bit_and": "r = x & y",
            "bit_or": "r = x | y",
            "min": "r = tl.minimum(x, y)",
            "max": "r = tl.maximum(x, y)",
            "shr": "r = x >> 1",
        }
        n_expr = "n0" if params["dynamic"] else str(n)
        return "\n".join([
            "@triton.jit",
            "def kernel(X, Y, OUT, n0):",
            f"    offs = tl.arange(0, {n})",
            f"    mask = offs < {n_expr}",
            "    x = tl.load(X + offs, mask=mask)",
            "    y = tl.load(Y + offs, mask=mask)",
            f"    {exprs[op]}",
            f"    tl.store(OUT + offs, r.to({t_out}), mask=mask)",
            "",
            "def launch(X, Y, out, options):",
            f"    kernel[(1,)](X, Y, out, {n}, **options)",
        ])

    def tilelang_kernel(self, params, plan):
        n, dt, out_dt, op = plan["n"], plan["dt"], plan["out_dt"], plan["op"]
        in_t, out_t = DTYPES[dt].tilelang, DTYPES[out_dt].tilelang
        stage = params["stage"]
        lines = []
        if stage == "global":
            x, y = "X[i]", "Y[i]"
        else:
            alloc = "T.alloc_fragment" if stage == "fragment" else "T.alloc_shared"
            lines += [
                f'xs = {alloc}(({n},), "{in_t}")',
                f'ys = {alloc}(({n},), "{in_t}")',
                "T.copy(X[0], xs)",
                "T.copy(Y[0], ys)",
            ]
            x, y = "xs[i]", "ys[i]"
        exprs = {
            "neg": f"-{x}",
            "abs": f"T.abs({x})",
            "cmp_eq": f'T.if_then_else({x} == {y}, T.cast(1, "int32"), T.cast(0, "int32"))',
            "cmp_lt": f'T.if_then_else({x} < {y}, T.cast(1, "int32"), T.cast(0, "int32"))',
            "cmp_le": f'T.if_then_else({x} <= {y}, T.cast(1, "int32"), T.cast(0, "int32"))',
            "isnan_sel": f"T.if_then_else({x} == {x}, {x}, {y})",
            "select_lt": f"T.if_then_else({x} < {y}, {x}, {y})",
            "add": f"({x} + {y})",
            "sub": f"({x} - {y})",
            "mul": f"({x} * {y})",
            "cast": f'T.cast({x}, "{out_t}")',
            "bit_not": f"(~{x})",
            "bit_xor": f"({x} ^ {y})",
            "bit_and": f"({x} & {y})",
            "bit_or": f"({x} | {y})",
            "min": f"T.min({x}, {y})",
            "max": f"T.max({x}, {y})",
            "shr": f"({x} >> 1)",
        }
        res = f'T.cast({exprs[op]}, "{out_t}")'
        if stage == "global":
            lines += [f"for i in T.Parallel({n}):", f"    O[i] = {res}"]
        else:
            lines += [
                f'of = T.alloc_fragment(({n},), "{out_t}")',
                f"for i in T.Parallel({n}):",
                f"    of[i] = {res}",
                "T.copy(of, O[0])",
            ]
        sig = f'X: T.Tensor(({n},), "{in_t}"), Y: T.Tensor(({n},), "{in_t}"), O: T.Tensor(({n},), "{out_t}")'
        return tilelang_launch(sig, lines)

    def cutile_kernel(self, params, plan):
        n, dt, out_dt, op = plan["n"], plan["dt"], plan["out_dt"], plan["op"]
        t_out = DTYPES[out_dt].cutile
        exprs = {
            "neg": "r = -x",
            "abs": "r = abs(x)",
            "cmp_eq": "r = ct.astype(x == y, ct.int32)",
            "cmp_lt": "r = ct.astype(x < y, ct.int32)",
            "cmp_le": "r = ct.astype(x <= y, ct.int32)",
            "isnan_sel": "r = ct.where(x == x, x, y)",
            "select_lt": "r = ct.where(x < y, x, y)",
            "add": "r = x + y",
            "sub": "r = x - y",
            "mul": "r = x * y",
            "cast": f"r = ct.astype(x, {t_out})",
            "bit_not": "r = ~x",
            "bit_xor": "r = x ^ y",
            "bit_and": "r = x & y",
            "bit_or": "r = x | y",
            "min": "r = ct.minimum(x, y)",
            "max": "r = ct.maximum(x, y)",
            "shr": "r = x >> 1",
        }
        return "\n".join(
            [
                "@ct.kernel",
                "def kernel(X, Y, OUT):",
                f"    x = {cutile_load('X', (n,))}",
                f"    y = {cutile_load('Y', (n,))}",
                f"    {exprs[op]}",
                f"    r = ct.astype(r, {t_out})",
                f"    {cutile_store('OUT', (n,), 'r')}",
            ]
            + cutile_launch()
        )

    def reference(self, params, plan):
        return "\n".join([
            "def reference(X_cpu, Y_cpu):",
            "    op = PLAN['op']",
            "    out_t = getattr(torch, PLAN['out_torch'])",
            "    if op == 'neg': r = -X_cpu",
            "    elif op == 'abs': r = torch.abs(X_cpu)",
            "    elif op == 'cmp_eq': r = (X_cpu == Y_cpu).to(torch.int32)",
            "    elif op == 'cmp_lt': r = (X_cpu < Y_cpu).to(torch.int32)",
            "    elif op == 'cmp_le': r = (X_cpu <= Y_cpu).to(torch.int32)",
            "    elif op == 'isnan_sel': r = torch.where(X_cpu == X_cpu, X_cpu, Y_cpu)",
            "    elif op == 'select_lt': r = torch.where(X_cpu < Y_cpu, X_cpu, Y_cpu)",
            "    elif op == 'add': r = X_cpu + Y_cpu",
            "    elif op == 'sub': r = X_cpu - Y_cpu",
            "    elif op == 'mul': r = X_cpu * Y_cpu",
            "    elif op == 'cast': r = X_cpu.to(out_t)",
            "    elif op == 'bit_not': r = ~X_cpu",
            "    elif op == 'bit_xor': r = X_cpu ^ Y_cpu",
            "    elif op == 'bit_and': r = X_cpu & Y_cpu",
            "    elif op == 'bit_or': r = X_cpu | Y_cpu",
            "    elif op == 'min': r = torch.minimum(X_cpu, Y_cpu)",
            "    elif op == 'max': r = torch.maximum(X_cpu, Y_cpu)",
            "    elif op == 'shr': r = X_cpu >> 1",
            "    else: raise ValueError(op)",
            "    return r.to(out_t)",
        ])

    def emit(self, program, config):
        params = dict(program.params)
        plan = self.legalize(params, program.backend)
        if params != program.params:
            raise ValueError("slice program parameters are not legalized")
        seed = config.input_seed if config is not None else 0
        backend = program.backend
        dt, out_dt, op, n = plan["dt"], plan["out_dt"], plan["op"], plan["n"]
        xs, ys = _special_pair_values(dt, n, plan["regime"], seed)
        # Signed-zero checks apply to sign-sensitive float ops (neg, abs, mul, cast, select).
        signed_zero = DTYPES[out_dt].is_float and op in ("neg", "abs", "mul", "cast", "isnan_sel", "select_lt")
        # In float add/sub, Inf + (-Inf) = NaN and finite exact values agree; signed zero on x + (-x) can vary under FMA/opt.
        plan_data = {
            "op": op,
            "dt": dt,
            "out_dt": out_dt,
            "in_torch": DTYPES[dt].torch,
            "out_torch": DTYPES[out_dt].torch,
            "signed_zero": signed_zero,
            "xs": xs,
            "ys": ys,
        }
        lines = [
            "import math",
            "import sys",
            "import torch",
            IMPORTS[backend],
            "",
            SOURCES,
            "",
            "inf, nan = float('inf'), float('nan')",
            f"PLAN = {plan_data!r}",
            "",
            self.kernel_source(params, plan, backend),
            "",
            self.reference(params, plan),
            "",
            "def main():",
            f"    compile_only = _slice_target({params.get('cfg_target', 'native')!r}, {backend!r}, {params.get('cfg_amd', 'none')!r})",
            "    X_cpu = _slice_tensor(PLAN['xs'], PLAN['dt'], device='cpu')",
            "    Y_cpu = _slice_tensor(PLAN['ys'], PLAN['dt'], device='cpu')",
            "    print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
            "    expected = reference(X_cpu, Y_cpu)",
            "    want = _slice_values_of(expected, PLAN['out_dt'])",
            "    X = X_cpu.cuda()",
            "    Y = Y_cpu.cuda()",
            f"    for label, options in {self.variants(params, backend)!r}:",
            "        previous = None",
            "        for run in range(2):",
            f"            storage, out = _slice_output(({n},), PLAN['out_torch'], {GUARD})",
            "            print(f'TILESMITH_STAGE=execute:{label}:{run}', file=sys.stderr, flush=True)",
            "            try:",
            "                launch(X, Y, out, options)",
            "                torch.cuda.synchronize()",
            "            except Exception as exc:",
            "                _slice_reject(exc)",
            "                raise",
            "            if compile_only:",
            "                break",
            f"            guard = torch.cat([storage[:{GUARD}].float(), storage[-{GUARD}:].float()])",
            "            if not bool((guard == 7).all()):",
            "                raise RuntimeError(f'WRONG RESULT: output canary modified by slice=special variant={label}')",
            "            if previous is not None and not torch.equal(_slice_bits(previous), _slice_bits(out)):",
            "                raise RuntimeError(f'WRONG RESULT: repeat determinism of slice=special variant={label}')",
            "            got = _slice_values_of(out, PLAN['out_dt'])",
            "            _slice_mcheck(got, want, f'slice=special variant={label}', PLAN['out_dt'], 0, PLAN['signed_zero'])",
            "            previous = out.clone()",
            "    print('ALL PASSED')",
            "",
            "if __name__ == '__main__':",
            "    try:",
            "        main()",
            "    finally:",
            "        _slice_lowering(globals())",
        ]
        return "\n".join(lines) + "\n"
