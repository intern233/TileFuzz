"""Cross-slice multi-stage producer-consumer pipelines.

Single-skeleton slices test GEMM, reductions, scans, transposes, casts, and
atomics in isolation. Real GPU tile compiler bugs frequently arise across
heterogeneous producer-consumer boundaries inside one kernel — e.g., converting
a TensorCore MMA accumulator fragment layout directly into a row/column
reduction, prefix scan, in-tile transpose, chained second GEMM (via registers
or shared memory), or cross-CTA atomic epilogue.

All operands are exact small ternary integers in {-1, 0, 1}, and intermediate
values are bounded before narrowing casts or chained MMA so every stage is
0-ULP bit-for-bit exact in float32 and matches the PyTorch float64 reference
without floating-point ordering ambiguity (including cross-CTA atomic_add).
"""
from .base import CUTILE_OPT_LEVELS, GUARD, HIP_TARGETS, IMPORTS, Slice, legalize_cutile_configs, pair_variants
from .dtypes import DTYPES
from .gemm import warp_partition

STAGE2_OPS = ("row_max_sub", "row_sum_add", "col_sum_add", "cumsum_row", "transpose_add")
STAGE3_OPS = ("cast_store", "clamp_cast", "chain_gemm", "atomic_colsum")


class PipelineSlice(Slice):
    name = "pipeline"
    backends = ("triton", "tilelang", "cutile")
    SIMPLEST = {
        "mma_dt": "f16",
        "out_dt": "f32",
        "bm": 32,
        "bn": 32,
        "bk": 32,
        "gm": 1,
        "gk": 1,
        "stage2": "row_max_sub",
        "stage3": "cast_store",
        "mid_stage": "smem",
        "policy": "FullRow",
        "loop": "pipelined",
        "stages": 1,
    }

    def space(self, backend):
        space = {
            "mma_dt": ("f16", "bf16") if backend == "tilelang" else ("f16", "bf16", "f32"),
            "out_dt": ("f32", "f16", "bf16", "i32"),
            "bm": (32, 64),
            "bn": (32, 64),
            "bk": (16, 32),
            "gm": (1, 2),
            "gk": (1, 2),
            "stage2": STAGE2_OPS,
            "stage3": STAGE3_OPS,
            "pair": (0, 1),
        }
        if backend == "triton":
            space.update(stages=(1, 2), warps=(2, 4, 8), warps2=(2, 4, 8))
        elif backend == "cutile":
            space.update(opt=CUTILE_OPT_LEVELS, opt2=CUTILE_OPT_LEVELS)
        else:
            space.update(
                mid_stage=("smem", "reg"),
                policy=("FullRow", "Square"),
                loop=("pipelined", "serial"),
                stages=(1, 2),
                threads=(64, 128, 256),
                threads2=(64, 128, 256),
            )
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

        if params["stage2"] == "transpose_add":
            params["bn"] = params["bm"]
        if params["stage3"] == "atomic_colsum":
            params["out_dt"] = "f32"
        if params["stage3"] == "chain_gemm" and params["out_dt"] == "i32":
            params["out_dt"] = "f32"

        bm, bn, bk = params["bm"], params["bn"], params["bk"]
        if backend == "tilelang":
            hip = params["cfg_target"] in HIP_TARGETS
            if params["loop"] == "serial":
                params["stages"] = 1
            if params["stage3"] != "chain_gemm":
                params["mid_stage"] = "smem"
            if params["stage3"] == "chain_gemm" and params["mid_stage"] == "reg":
                params["policy"] = "FullRow"
            width = 64 if hip else 32
            pol = params["policy"]

            def partitioned(threads):
                if threads < width or not warp_partition(bm, bn, threads // width, pol):
                    return False
                if params["stage3"] == "chain_gemm" and not warp_partition(bm, bn, threads // width, pol):
                    return False
                return True

            for knob in ("threads", "threads2"):
                if not partitioned(params[knob]):
                    params[knob] = next((t for t in (64, 128, 256) if partitioned(t)), width)
        elif backend == "cutile":
            legalize_cutile_configs(params)

        m = params["gm"] * bm
        n = bn
        k = params["gk"] * bk
        out_shape = (n,) if params["stage3"] == "atomic_colsum" else (m, n)
        plan = {
            "backend": backend,
            "m": m,
            "n": n,
            "k": k,
            "in_dt": params["mma_dt"],
            "out_dt": params["out_dt"],
            "out_shape": out_shape,
            "pre": [],
            "post": [],
            "valid": out_shape,
        }
        pair_variants(params, backend)
        return plan

    def plan_data(self, params, plan):
        return {
            "m": plan["m"],
            "n": plan["n"],
            "k": plan["k"],
            "bm": params["bm"],
            "bn": params["bn"],
            "stage2": params["stage2"],
            "stage3": params["stage3"],
            "out_dt": plan["out_dt"],
        }

    def emit(self, program, config):
        params = dict(program.params)
        plan = self.legalize(params, program.backend)
        if params != program.params:
            raise ValueError("slice program parameters are not legalized")
        backend = program.backend
        seed = config.input_seed if config is not None else 0
        from .runtime import SOURCES

        m, n, k = plan["m"], plan["n"], plan["k"]
        mma_torch = DTYPES[params["mma_dt"]].torch
        out_torch = DTYPES[plan["out_dt"]].torch
        lines = [
            "import sys",
            "import torch",
            IMPORTS[backend],
            "",
            SOURCES,
            "",
            f"PLAN = {self.plan_data(params, plan)!r}",
            "",
            self.kernel_source(params, plan, backend),
            "",
            REFERENCE,
            "",
            "def main():",
            f"    seed = {seed!r}",
            f"    compile_only = _slice_target({params.get('cfg_target', 'native')!r}, {backend!r}, "
            f"{params.get('cfg_amd', 'none')!r})",
            f"    a = _slice_values(({m}, {k}), -1, 1, 0, seed, 1)",
            f"    b = _slice_values(({k}, {n}), -1, 1, 0, seed, 2)",
            f"    d = _slice_values(({n}, {n}), -1, 1, 0, seed, 3)",
            "    print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
            "    expected = reference(a, b, d)",
            f"    A = _slice_storage(a, {mma_torch!r})",
            f"    B = _slice_storage(b, {mma_torch!r})",
            f"    D = _slice_storage(d, {mma_torch!r})",
            f"    for label, options in {self.variants(params, backend)!r}:",
            "        previous = None",
            "        for run in range(2):",
            f"            storage, out = _slice_output(tuple(expected.shape), {out_torch!r}, {GUARD})",
            "            print(f'TILESMITH_STAGE=execute:{label}:{run}', file=sys.stderr, flush=True)",
            "            try:",
            "                launch(A, B, D, out, options)",
            "                torch.cuda.synchronize()",
            "            except Exception as exc:",
            "                _slice_reject(exc)",
            "                raise",
            "            if compile_only:",
            "                break",
            f"            guard = torch.cat([storage[:{GUARD}].float(), storage[-{GUARD}:].float()])",
            "            if not bool((guard == 7).all()):",
            f"                raise RuntimeError(f'WRONG RESULT: output canary modified by slice={self.name} variant={{label}}')",
            "            if previous is not None and not torch.equal(_slice_bits(previous), _slice_bits(out)):",
            f"                raise RuntimeError(f'WRONG RESULT: repeat determinism of slice={self.name} variant={{label}}')",
            f"            _slice_compare(out, expected, f'slice={self.name} variant={{label}}')",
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

    # ---- Triton --------------------------------------------------------------
    def triton_kernel(self, params, plan):
        bm, bn, bk = params["bm"], params["bn"], params["bk"]
        m, n, k = plan["m"], plan["n"], plan["k"]
        mma_t = DTYPES[params["mma_dt"]].triton
        out_t = DTYPES[plan["out_dt"]].triton
        prec = ", input_precision='ieee'" if params["mma_dt"] == "f32" else ""
        s2, s3 = params["stage2"], params["stage3"]

        body = [
            "    pid = tl.program_id(0)",
            f"    rm = pid * {bm} + tl.arange(0, {bm})",
            f"    rn = tl.arange(0, {bn})",
            f"    rk = tl.arange(0, {bk})",
            f"    acc = tl.zeros([{bm}, {bn}], dtype=tl.float32)",
            f"    for ks in tl.range(0, {k}, {bk}, num_stages={params['stages']}):",
            f"        a = tl.load(A + rm[:, None] * {k} + (ks + rk)[None, :])",
            f"        b = tl.load(B + (ks + rk)[:, None] * {n} + rn[None, :])",
            f"        acc = tl.dot(a, b, acc=acc{prec})",
        ]
        if s2 == "row_max_sub":
            body.append("    y = acc - tl.max(acc, axis=1)[:, None]")
        elif s2 == "row_sum_add":
            body.append("    y = acc + tl.sum(acc, axis=1)[:, None]")
        elif s2 == "col_sum_add":
            body.append("    y = acc + tl.sum(acc, axis=0)[None, :]")
        elif s2 == "cumsum_row":
            body.append("    y = tl.cumsum(acc, axis=1)")
        else:  # transpose_add (bm == bn)
            body.append("    y = acc + tl.trans(acc)")

        if s3 == "cast_store":
            body.append(f"    tl.store(OUT + rm[:, None] * {n} + rn[None, :], y.to({out_t}))")
        elif s3 == "clamp_cast":
            body.append("    y = tl.minimum(tl.maximum(y, -8.0), 8.0)")
            body.append(f"    tl.store(OUT + rm[:, None] * {n} + rn[None, :], y.to({out_t}))")
        elif s3 == "chain_gemm":
            body += [
                f"    p = tl.minimum(tl.maximum(y, -4.0), 4.0).to({mma_t})",
                f"    d = tl.load(D + rn[:, None] * {n} + rn[None, :])",
                f"    o = tl.dot(p, d{prec})",
                f"    tl.store(OUT + rm[:, None] * {n} + rn[None, :], o.to({out_t}))",
            ]
        else:  # atomic_colsum
            body += [
                "    y = tl.minimum(tl.maximum(y, -8.0), 8.0)",
                "    cs = tl.sum(y, axis=0)",
                "    tl.atomic_add(OUT + rn, cs)",
            ]

        zero_line = "    out.zero_()\n" if s3 == "atomic_colsum" else ""
        return "\n".join(
            ["@triton.jit", "def kernel(A, B, D, OUT):"]
            + body
            + [
                "",
                "def launch(A, B, D, out, options):",
                f"{zero_line}    kernel[({params['gm']},)](A, B, D, out, **options)",
            ]
        )

    # ---- TileLang ------------------------------------------------------------
    def tilelang_kernel(self, params, plan):
        bm, bn, bk = params["bm"], params["bn"], params["bk"]
        m, n, k = plan["m"], plan["n"], plan["k"]
        mma_t = DTYPES[params["mma_dt"]].tilelang
        out_t = DTYPES[plan["out_dt"]].tilelang
        s2, s3 = params["stage2"], params["stage3"]
        policy = f"T.GemmWarpPolicy.{params['policy']}"
        loop = (
            f"T.Pipelined({params['gk']}, num_stages={params['stages']})"
            if params["loop"] == "pipelined"
            else f"T.serial({params['gk']})"
        )

        lines = [
            f'As = T.alloc_shared(({bm}, {bk}), "{mma_t}")',
            f'Bs = T.alloc_shared(({bk}, {bn}), "{mma_t}")',
            f'C = T.alloc_fragment(({bm}, {bn}), "float32")',
            f'Y = T.alloc_fragment(({bm}, {bn}), "float32")',
            "T.clear(C)",
            f"for ko in {loop}:",
            f"    T.copy(A[bx * {bm}, ko * {bk}], As)",
            f"    T.copy(B[ko * {bk}, 0], Bs)",
            f"    T.gemm(As, Bs, C, policy={policy})",
        ]

        if s2 == "row_max_sub":
            lines += [
                f'rmax = T.alloc_fragment(({bm},), "float32")',
                "T.reduce_max(C, rmax, dim=1)",
                f"for i, j in T.Parallel({bm}, {bn}):",
                "    Y[i, j] = C[i, j] - rmax[i]",
            ]
        elif s2 == "row_sum_add":
            lines += [
                f'rsum = T.alloc_fragment(({bm},), "float32")',
                "T.reduce_sum(C, rsum, dim=1)",
                f"for i, j in T.Parallel({bm}, {bn}):",
                "    Y[i, j] = C[i, j] + rsum[i]",
            ]
        elif s2 == "col_sum_add":
            lines += [
                f'csum = T.alloc_fragment(({bn},), "float32")',
                "T.reduce_sum(C, csum, dim=0)",
                f"for i, j in T.Parallel({bm}, {bn}):",
                "    Y[i, j] = C[i, j] + csum[j]",
            ]
        elif s2 == "cumsum_row":
            lines += ["T.cumsum(C, Y, dim=1, reverse=False)"]
        else:  # transpose_add (bm == bn)
            lines += [
                f'Cs = T.alloc_shared(({bm}, {bn}), "float32")',
                "T.copy(C, Cs)",
                f"for i, j in T.Parallel({bm}, {bn}):",
                "    Y[i, j] = C[i, j] + Cs[j, i]",
            ]

        if s3 == "cast_store":
            lines += [
                f"for i, j in T.Parallel({bm}, {bn}):",
                f'    O[bx * {bm} + i, j] = T.cast(Y[i, j], "{out_t}")',
            ]
        elif s3 == "clamp_cast":
            lines += [
                f"for i, j in T.Parallel({bm}, {bn}):",
                f'    O[bx * {bm} + i, j] = T.cast(T.min(T.max(Y[i, j], -8.0), 8.0), "{out_t}")',
            ]
        elif s3 == "chain_gemm":
            lines += [
                f'Ds = T.alloc_shared(({bn}, {bn}), "{mma_t}")',
                f'O_f = T.alloc_fragment(({bm}, {bn}), "float32")',
                "T.copy(D[0, 0], Ds)",
                "T.clear(O_f)",
            ]
            if params["mid_stage"] == "smem":
                lines += [
                    f'Ps = T.alloc_shared(({bm}, {bn}), "{mma_t}")',
                    f"for i, j in T.Parallel({bm}, {bn}):",
                    f'    Ps[i, j] = T.cast(T.min(T.max(Y[i, j], -4.0), 4.0), "{mma_t}")',
                    f"T.gemm(Ps, Ds, O_f, policy={policy})",
                ]
            else:
                lines += [
                    f'Pf = T.alloc_fragment(({bm}, {bn}), "{mma_t}")',
                    f"for i, j in T.Parallel({bm}, {bn}):",
                    f'    Pf[i, j] = T.cast(T.min(T.max(Y[i, j], -4.0), 4.0), "{mma_t}")',
                    f"T.gemm(Pf, Ds, O_f, policy={policy})",
                ]
            lines += [
                f"for i, j in T.Parallel({bm}, {bn}):",
                f'    O[bx * {bm} + i, j] = T.cast(O_f[i, j], "{out_t}")',
            ]
        else:  # atomic_colsum
            lines += [
                f'Yc = T.alloc_fragment(({bm}, {bn}), "float32")',
                f'col = T.alloc_fragment(({bn},), "float32")',
                f"for i, j in T.Parallel({bm}, {bn}):",
                "    Yc[i, j] = T.min(T.max(Y[i, j], -8.0), 8.0)",
                "T.reduce_sum(Yc, col, dim=0)",
                f"for j in T.Parallel({bn}):",
                "    T.atomic_add(O[j], col[j])",
            ]

        o_sig = f'O: T.Tensor(({n},), "{out_t}")' if s3 == "atomic_colsum" else f'O: T.Tensor(({m}, {n}), "{out_t}")'
        signature = (
            f'A: T.Tensor(({m}, {k}), "{mma_t}"), B: T.Tensor(({k}, {n}), "{mma_t}"), '
            f'D: T.Tensor(({n}, {n}), "{mma_t}"), {o_sig}'
        )
        body = "\n".join("                " + line for line in lines)
        zero_line = "    out.zero_()\n" if s3 == "atomic_colsum" else ""
        return f"""def build(threads, configs):
    @tilelang.jit(pass_configs=configs)
    def kern():
        @T.prim_func
        def main({signature}):
            with T.Kernel({params['gm']}, threads=threads) as bx:
{body}
        return main
    return kern()


_KERNELS = {{}}


def launch(A, B, D, out, options):
    key = (options['threads'], repr(sorted(options.get('pass_configs', {{}}).items())))
    if key not in _KERNELS:
        _KERNELS[key] = build(options['threads'], options.get('pass_configs'))
{zero_line}    _KERNELS[key](A, B, D, out)"""

    # ---- cuTile --------------------------------------------------------------
    def cutile_kernel(self, params, plan):
        bm, bn, bk = params["bm"], params["bn"], params["bk"]
        mma_t = DTYPES[params["mma_dt"]].cutile
        out_t = DTYPES[plan["out_dt"]].cutile
        s2, s3 = params["stage2"], params["stage3"]

        body = [
            "    bid = ct.bid(0)",
            f"    acc = ct.full(({bm}, {bn}), 0, ct.float32)",
            f"    for ko in range({params['gk']}):",
            f"        a = ct.load(A, index=(bid, ko), shape=({bm}, {bk}), padding_mode=ct.PaddingMode.ZERO)",
            f"        b = ct.load(B, index=(ko, 0), shape=({bk}, {bn}), padding_mode=ct.PaddingMode.ZERO)",
            "        acc = ct.mma(a, b, acc)",
        ]
        if s2 == "row_max_sub":
            body.append("    y = acc - ct.max(acc, axis=1, keepdims=True)")
        elif s2 == "row_sum_add":
            body.append("    y = acc + ct.sum(acc, axis=1, keepdims=True)")
        elif s2 == "col_sum_add":
            body.append("    y = acc + ct.sum(acc, axis=0, keepdims=True)")
        elif s2 == "cumsum_row":
            body.append("    y = ct.cumsum(acc, axis=1)")
        else:  # transpose_add (bm == bn)
            body.append("    y = acc + ct.permute(acc, (1, 0))")

        if s3 == "cast_store":
            body.append(f"    ct.store(OUT, index=(bid, 0), tile=ct.astype(y, {out_t}))")
        elif s3 == "clamp_cast":
            body += [
                f"    y = ct.minimum(ct.maximum(y, ct.full(({bm}, {bn}), -8.0, ct.float32)), ct.full(({bm}, {bn}), 8.0, ct.float32))",
                f"    ct.store(OUT, index=(bid, 0), tile=ct.astype(y, {out_t}))",
            ]
        elif s3 == "chain_gemm":
            body += [
                f"    p = ct.astype(ct.minimum(ct.maximum(y, ct.full(({bm}, {bn}), -4.0, ct.float32)), ct.full(({bm}, {bn}), 4.0, ct.float32)), {mma_t})",
                f"    d = ct.load(D, index=(0, 0), shape=({bn}, {bn}), padding_mode=ct.PaddingMode.ZERO)",
                f"    o = ct.mma(p, d, ct.full(({bm}, {bn}), 0, ct.float32))",
                f"    ct.store(OUT, index=(bid, 0), tile=ct.astype(o, {out_t}))",
            ]
        else:  # atomic_colsum
            body += [
                f"    y = ct.minimum(ct.maximum(y, ct.full(({bm}, {bn}), -8.0, ct.float32)), ct.full(({bm}, {bn}), 8.0, ct.float32))",
                "    cs = ct.sum(y, axis=0)",
                f"    idx = ct.arange({bn}, dtype=ct.int32)",
                "    ct.atomic_add(OUT, idx, cs)",
            ]

        zero_line = "    out.zero_()\n" if s3 == "atomic_colsum" else ""
        grid = (params["gm"], 1, 1)
        return "\n".join(
            ["@ct.kernel", "def kernel(A, B, D, OUT):"]
            + body
            + [
                "",
                "def launch(A, B, D, out, options):",
                f"{zero_line}    _slice_cutile_launch(kernel, {grid!r}, (A, B, D, out), options)",
            ]
        )

    def reference(self, params, plan):
        return REFERENCE


REFERENCE = """def reference(a, b, d):
    import torch
    bm, bn = PLAN['bm'], PLAN['bn']
    s2, s3 = PLAN['stage2'], PLAN['stage3']
    gm = PLAN['m'] // bm
    c = a @ b
    blocks = []
    for bi in range(gm):
        blk = c[bi * bm:(bi + 1) * bm, :]
        if s2 == 'row_max_sub':
            y = blk - blk.max(dim=1, keepdim=True).values
        elif s2 == 'row_sum_add':
            y = blk + blk.sum(dim=1, keepdim=True)
        elif s2 == 'col_sum_add':
            y = blk + blk.sum(dim=0, keepdim=True)
        elif s2 == 'cumsum_row':
            y = torch.cumsum(blk, dim=1)
        else:
            y = blk + blk.T
        if s3 == 'clamp_cast':
            y = torch.clamp(y, -8.0, 8.0)
        elif s3 == 'chain_gemm':
            y = torch.clamp(y, -4.0, 4.0) @ d
        elif s3 == 'atomic_colsum':
            y = torch.clamp(y, -8.0, 8.0).sum(dim=0)
        blocks.append(y)
    if s3 == 'atomic_colsum':
        out = torch.stack(blocks, dim=0).sum(dim=0)
    else:
        out = torch.cat(blocks, dim=0)
    return _slice_cast(out.to(torch.float32).to(torch.float64), PLAN['out_dt'])
"""
