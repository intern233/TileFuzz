"""Non-contiguous strided views, broadcasts, misaligned offsets, and high-rank layouts.

Closes the contiguous power-of-two shape blind spot across Triton, TileLang
(via T.StridedTensor with static and dynamic strides), and cuTile (native strided
PyTorch tensor descriptors). Exercises vectorization alignment assumptions,
non-unit inner strides, broadcast stride=0, column-major layouts, nonzero storage
offsets, and degenerate unit axes under an exact dyadic reference oracle.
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
from .cast import cutile_launch, tilelang_launch
from .chain import cast_allowed
from .dtypes import DTYPES
from .runtime import SOURCES

STRIDED_DTS = ("f16", "bf16", "f32", "i16", "i32", "i64")
LAYOUTS = (
    "row_pad",       # outer stride = cols + odd pad
    "col_major",     # transposed view (stride0=1, stride1=rows+pad)
    "step_col",      # inner stride > 1 (x[:, ::step])
    "step_row",      # outer stride = step * cols
    "bcast_row",     # stride0 = 0 (expanded along rows)
    "bcast_col",     # stride1 = 0 (expanded along cols)
    "offset",        # nonzero misaligned base storage offset (1, 3, 7 elements)
    "unit_axis",     # degenerate 1 x N or N x 1 view
)
OPS = ("copy_cast", "add_mul", "reduce_col", "reduce_row")


def _view_dims(params):
    rows, cols = params["rows"], params["cols"]
    layout = params["layout"]
    if layout == "unit_axis":
        return (1, cols) if params["axis_flip"] == 0 else (rows, 1)
    return (rows, cols)


class StridedSlice(Slice):
    name = "strided"
    backends = ("triton", "tilelang", "cutile")
    pre_steps = 0
    post_steps = 0
    SIMPLEST = {
        "dt": "f32",
        "out_dt": "f32",
        "layout": "row_pad",
        "op": "copy_cast",
        "rows": 16,
        "cols": 16,
        "pad": 1,
        "step": 2,
        "axis_flip": 0,
        "dyn_stride": 0,
    }

    def space(self, backend):
        space = {
            "dt": STRIDED_DTS,
            "out_dt": STRIDED_DTS,
            "layout": LAYOUTS,
            "op": OPS,
            "rows": (8, 16, 32, 64),
            "cols": (8, 16, 32, 64),
            "pad": (1, 3, 7, 13),
            "step": (2, 3),
            "axis_flip": (0, 1),
            "dyn_stride": (0, 1),
            "pair": (0, 1),
        }
        if backend == "triton":
            space.update(warps=(1, 2, 4, 8), warps2=(1, 2, 4, 8))
        elif backend == "cutile":
            space.update(opt=CUTILE_OPT_LEVELS, opt2=CUTILE_OPT_LEVELS)
        else:
            space.update(threads=(32, 64, 128, 256), threads2=(32, 64, 128, 256))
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

        dt, op = params["dt"], params["op"]
        if op == "copy_cast":
            if not cast_allowed(dt, params["out_dt"], backend):
                params["out_dt"] = dt
        elif op in ("reduce_col", "reduce_row"):
            # Keep reductions in exact f32/i32/i64 (small integers sum cleanly with 0 rounding).
            if dt in ("f16", "bf16", "i16"):
                params["dt"] = dt = "f32" if DTYPES[dt].is_float else "i32"
            params["out_dt"] = dt
        else:
            params["out_dt"] = dt

        # Canonicalize unused layout knobs so minimization and coverage stay clean.
        layout = params["layout"]
        if layout not in ("row_pad", "col_major", "offset"):
            params["pad"] = 1
        if layout not in ("step_col", "step_row"):
            params["step"] = 2
        if layout != "unit_axis":
            params["axis_flip"] = 0
        if backend == "cutile":
            params["dyn_stride"] = 0
            # cuTile ct.load requires stride[-1] == 1; step_col / col_major / bcast_col use ct.gather.

        rows, cols = _view_dims(params)
        if op == "reduce_col" and cols == 1:
            params["axis_flip"] = 0
            rows, cols = _view_dims(params)
        if op == "reduce_row" and rows == 1:
            params["axis_flip"] = 1
            rows, cols = _view_dims(params)

        if backend == "tilelang":
            size = rows * cols
            for knob in ("threads", "threads2"):
                if size % params[knob]:
                    params[knob] = max(t for t in (32, 64, 128, 256) if size % t == 0 or t == 32)
        pair_variants(params, backend)

        out_shape = (rows,) if op == "reduce_col" else (cols,) if op == "reduce_row" else (rows, cols)
        return {
            "backend": backend,
            "dt": params["dt"],
            "out_dt": params["out_dt"],
            "layout": layout,
            "op": op,
            "rows": rows,
            "cols": cols,
            "out_shape": out_shape,
            "pad": params["pad"],
            "step": params["step"],
            "dyn_stride": params["dyn_stride"],
        }

    def triton_kernel(self, params, plan):
        rows, cols = plan["rows"], plan["cols"]
        op, out_dt = plan["op"], plan["out_dt"]
        t_out = DTYPES[out_dt].triton
        lines = [
            "@triton.jit",
            "def kernel(X, Y, OUT, sx0, sx1, sy0, sy1):",
            f"    r = tl.arange(0, {rows})[:, None]",
            f"    c = tl.arange(0, {cols})[None, :]",
            "    x = tl.load(X + r * sx0 + c * sx1)",
            "    y = tl.load(Y + r * sy0 + c * sy1)",
        ]
        if op == "copy_cast":
            lines += [
                f"    v = x.to({t_out})",
                f"    tl.store(OUT + r * {cols} + c, v)",
            ]
        elif op == "add_mul":
            lines += [
                "    v = (x + y) * 2 - y",
                f"    tl.store(OUT + r * {cols} + c, v.to({t_out}))",
            ]
        elif op == "reduce_col":
            lines += [
                "    v = tl.sum(x + y, axis=1)",
                f"    tl.store(OUT + tl.arange(0, {rows}), v.to({t_out}))",
            ]
        else:
            lines += [
                "    v = tl.sum(x + y, axis=0)",
                f"    tl.store(OUT + tl.arange(0, {cols}), v.to({t_out}))",
            ]
        lines += [
            "",
            "def launch(X, Y, out, options):",
            "    sx0, sx1 = X.stride()",
            "    sy0, sy1 = Y.stride()",
            "    kernel[(1,)](X, Y, out, sx0, sx1, sy0, sy1, **options)",
        ]
        return "\n".join(lines)

    def tilelang_kernel(self, params, plan):
        rows, cols = plan["rows"], plan["cols"]
        dt, out_dt, op = plan["dt"], plan["out_dt"], plan["op"]
        in_t, out_t = DTYPES[dt].tilelang, DTYPES[out_dt].tilelang
        out_shape = plan["out_shape"]
        dyn = bool(plan["dyn_stride"])

        body = []
        if op == "copy_cast":
            body += [
                f"for i, j in T.Parallel({rows}, {cols}):",
                f'    O[i, j] = T.cast(X[i, j], "{out_t}")',
            ]
        elif op == "add_mul":
            body += [
                f"for i, j in T.Parallel({rows}, {cols}):",
                f'    O[i, j] = T.cast((X[i, j] + Y[i, j]) * T.cast(2, "{in_t}") - Y[i, j], "{out_t}")',
            ]
        elif op == "reduce_col":
            body += [
                f'buf = T.alloc_fragment(({rows}, {cols}), "{in_t}")',
                f'acc = T.alloc_fragment(({rows},), "{out_t}")',
                f"for i, j in T.Parallel({rows}, {cols}):",
                "    buf[i, j] = X[i, j] + Y[i, j]",
                "T.reduce_sum(buf, acc, dim=1)",
                "T.copy(acc, O[0])",
            ]
        else:
            body += [
                f'buf = T.alloc_fragment(({rows}, {cols}), "{in_t}")',
                f'acc = T.alloc_fragment(({cols},), "{out_t}")',
                f"for i, j in T.Parallel({rows}, {cols}):",
                "    buf[i, j] = X[i, j] + Y[i, j]",
                "T.reduce_sum(buf, acc, dim=0)",
                "T.copy(acc, O[0])",
            ]

        body_str = "\n".join("                " + ln for ln in body)
        if dyn:
            stride_decl = '        sx0, sx1 = T.dynamic("sx0"), T.dynamic("sx1")\n        sy0, sy1 = T.dynamic("sy0"), T.dynamic("sy1")'
            sig = (
                f'X: T.StridedTensor(({rows}, {cols}), (sx0, sx1), "{in_t}"), '
                f'Y: T.StridedTensor(({rows}, {cols}), (sy0, sy1), "{in_t}"), '
                f'O: T.Tensor({out_shape!r}, "{out_t}")'
            )
            key_expr = "(options['threads'], repr(sorted(options.get('pass_configs', {}).items())))"
            build_call = "build(options['threads'], options.get('pass_configs'))"
            build_sig = "def build(threads, configs):"
        else:
            stride_decl = ""
            sig = (
                f'X: T.StridedTensor(({rows}, {cols}), sx, "{in_t}"), '
                f'Y: T.StridedTensor(({rows}, {cols}), sy, "{in_t}"), '
                f'O: T.Tensor({out_shape!r}, "{out_t}")'
            )
            key_expr = "(options['threads'], X.stride(), Y.stride(), repr(sorted(options.get('pass_configs', {}).items())))"
            build_call = "build(options['threads'], X.stride(), Y.stride(), options.get('pass_configs'))"
            build_sig = "def build(threads, sx, sy, configs):"

        return f"""{build_sig}
    @tilelang.jit(pass_configs=configs)
    def kern():
{stride_decl}
        @T.prim_func
        def main({sig}):
            with T.Kernel(1, threads=threads) as bx:
{body_str}
        return main
    return kern()


_KERNELS = {{}}


def launch(X, Y, out, options):
    key = {key_expr}
    if key not in _KERNELS:
        _KERNELS[key] = {build_call}
    _KERNELS[key](X, Y, out)"""

    def cutile_kernel(self, params, plan):
        rows, cols = plan["rows"], plan["cols"]
        op, out_dt = plan["op"], plan["out_dt"]
        t_out = DTYPES[out_dt].cutile
        use_gather = plan["layout"] in ("col_major", "step_col", "bcast_col")
        lines = ["@ct.kernel", "def kernel(X, Y, OUT):"]
        if use_gather:
            lines += [
                f"    r = ct.reshape(ct.arange({rows}, dtype=ct.int32), ({rows}, 1))",
                f"    c = ct.reshape(ct.arange({cols}, dtype=ct.int32), (1, {cols}))",
                "    x = ct.gather(X, (r, c), padding_value=0)",
                "    y = ct.gather(Y, (r, c), padding_value=0)",
            ]
        else:
            lines += [
                f"    x = ct.load(X, index=(0, 0), shape=({rows}, {cols}), padding_mode=ct.PaddingMode.ZERO)",
                f"    y = ct.load(Y, index=(0, 0), shape=({rows}, {cols}), padding_mode=ct.PaddingMode.ZERO)",
            ]
        if op == "copy_cast":
            lines += [
                f"    v = ct.astype(x, {t_out})",
                "    ct.store(OUT, index=(0, 0), tile=v)",
            ]
        elif op == "add_mul":
            lines += [
                "    v = (x + y) * 2 - y",
                f"    ct.store(OUT, index=(0, 0), tile=ct.astype(v, {t_out}))",
            ]
        elif op == "reduce_col":
            lines += [
                "    v = ct.sum(x + y, axis=1)",
                f"    ct.store(OUT, index=(0,), tile=ct.astype(v, {t_out}))",
            ]
        else:
            lines += [
                "    v = ct.sum(x + y, axis=0)",
                f"    ct.store(OUT, index=(0,), tile=ct.astype(v, {t_out}))",
            ]
        return "\n".join(lines + cutile_launch())

    def reference(self, params, plan):
        return "\n".join([
            "def reference(x, y):",
            "    op = PLAN['op']",
            "    if op == 'copy_cast': return _slice_cast(x, PLAN['out_dt'])",
            "    if op == 'add_mul': return _slice_cast((x + y) * 2 - y, PLAN['out_dt'])",
            "    if op == 'reduce_col': return _slice_cast((x + y).sum(dim=1), PLAN['out_dt'])",
            "    return _slice_cast((x + y).sum(dim=0), PLAN['out_dt'])",
        ])

    def emit(self, program, config):
        params = dict(program.params)
        plan = self.legalize(params, program.backend)
        if params != program.params:
            raise ValueError("slice program parameters are not legalized")
        seed = config.input_seed if config is not None else 0
        backend = program.backend
        rows, cols, layout = plan["rows"], plan["cols"], plan["layout"]
        pad, step = plan["pad"], plan["step"]
        plan_data = {
            "op": plan["op"],
            "dt": plan["dt"],
            "out_dt": plan["out_dt"],
            "in_torch": DTYPES[plan["dt"]].torch,
            "out_torch": DTYPES[plan["out_dt"]].torch,
            "rows": rows,
            "cols": cols,
            "out_shape": list(plan["out_shape"]),
            "layout": layout,
            "pad": pad,
            "step": step,
        }
        view_helper = """def _make_strided(salt, seed):
    rows, cols, layout, pad, step = PLAN['rows'], PLAN['cols'], PLAN['layout'], PLAN['pad'], PLAN['step']
    dt = PLAN['in_torch']
    if layout == 'row_pad':
        base = _slice_values((rows, cols + pad), -4, 4, 0, seed, salt)
        v = base[:, :cols]
    elif layout == 'col_major':
        base = _slice_values((cols, rows + pad), -4, 4, 0, seed, salt)
        v = base[:, :rows].transpose(0, 1)
    elif layout == 'step_col':
        base = _slice_values((rows, cols * step), -4, 4, 0, seed, salt)
        v = base[:, ::step]
    elif layout == 'step_row':
        base = _slice_values((rows * step, cols), -4, 4, 0, seed, salt)
        v = base[::step, :]
    elif layout == 'bcast_row':
        base = _slice_values((1, cols), -4, 4, 0, seed, salt)
        v = base.expand(rows, cols)
    elif layout == 'bcast_col':
        base = _slice_values((rows, 1), -4, 4, 0, seed, salt)
        v = base.expand(rows, cols)
    elif layout == 'offset':
        base = _slice_values((rows * cols + pad,), -4, 4, 0, seed, salt)
        v = base[pad:pad + rows * cols].view(rows, cols)
    else:
        v = _slice_values((rows, cols), -4, 4, 0, seed, salt)
    # Build matching strided GPU view preserving exact stride & storage offset
    tdt = getattr(torch, dt)
    if layout == 'row_pad':
        gbase = base.to(tdt if tdt.is_floating_point else torch.int64).to(tdt).cuda()
        g = gbase[:, :cols]
    elif layout == 'col_major':
        gbase = base.to(tdt if tdt.is_floating_point else torch.int64).to(tdt).cuda()
        g = gbase[:, :rows].transpose(0, 1)
    elif layout == 'step_col':
        gbase = base.to(tdt if tdt.is_floating_point else torch.int64).to(tdt).cuda()
        g = gbase[:, ::step]
    elif layout == 'step_row':
        gbase = base.to(tdt if tdt.is_floating_point else torch.int64).to(tdt).cuda()
        g = gbase[::step, :]
    elif layout == 'bcast_row':
        gbase = base.to(tdt if tdt.is_floating_point else torch.int64).to(tdt).cuda()
        g = gbase.expand(rows, cols)
    elif layout == 'bcast_col':
        gbase = base.to(tdt if tdt.is_floating_point else torch.int64).to(tdt).cuda()
        g = gbase.expand(rows, cols)
    elif layout == 'offset':
        gbase = base.to(tdt if tdt.is_floating_point else torch.int64).to(tdt).cuda()
        g = gbase[pad:pad + rows * cols].view(rows, cols)
    else:
        g = v.to(tdt if tdt.is_floating_point else torch.int64).to(tdt).cuda()
    return v, g"""
        lines = [
            "import sys",
            "import torch",
            IMPORTS[backend],
            "",
            SOURCES,
            "",
            f"PLAN = {plan_data!r}",
            "",
            view_helper,
            "",
            self.kernel_source(params, plan, backend),
            "",
            self.reference(params, plan),
            "",
            "def main():",
            f"    seed = {seed!r}",
            f"    compile_only = _slice_target({params.get('cfg_target', 'native')!r}, {backend!r}, {params.get('cfg_amd', 'none')!r})",
            "    x, X = _make_strided(1, seed)",
            "    y, Y = _make_strided(2, seed)",
            "    print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
            "    expected = reference(x, y)",
            f"    for label, options in {self.variants(params, backend)!r}:",
            "        previous = None",
            "        for run in range(2):",
            f"            storage, out = _slice_output(tuple(PLAN['out_shape']), PLAN['out_torch'], {GUARD})",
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
            "                raise RuntimeError(f'WRONG RESULT: output canary modified by slice=strided variant={label}')",
            "            if previous is not None and not torch.equal(_slice_bits(previous), _slice_bits(out)):",
            "                raise RuntimeError(f'WRONG RESULT: repeat determinism of slice=strided variant={label}')",
            "            _slice_compare(out, expected, f'slice=strided variant={label}')",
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
