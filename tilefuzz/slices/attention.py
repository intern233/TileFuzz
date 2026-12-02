"""Attention: a composite of two dots, an online softmax and a final division.

FlashAttention-style forward kernels are the most common hand-written tile
programs (TileLang's examples/flash_attention, deepseek_mla, flash_decoding;
Triton's 06-fused-attention tutorial; cuTile's FMHA sample) and combine what
the single-feature slices test in isolation: a Q·K^T dot, row reductions,
exp2, a running rescale of an accumulator carried through a pipelined loop,
a second P·V dot on converted probabilities, causal and tail masking, and a
division in the epilogue. Each knob varies one of those parts.

The oracle stays exact. Q and K rows are sparse ternary vectors with at most
`nnz` nonzeros, so every score is a small integer, every exp2(s - m) is an
exact power of two no smaller than 2**-(2 * nnz), and V holds small integers:
the accumulator and the row sums are sums of dyadic rationals that every
accumulator dtype here represents exactly, and the online rescaling by
exp2(m_old - m_new) multiplies by a power of two. The kernel divides with a
correctly rounded division (tl.div_rn, T.ieee_fdiv, ct.truediv with
RoundingMode.RN) and the reference rounds the exact quotient once to float32
(and once more to a narrower output dtype, as the kernel's store does), so
outputs are compared bit for bit.
"""
import math

from .base import CUTILE_OPT_LEVELS, GUARD, HIP_TARGETS, Slice, legalize_cutile_configs, pair_variants
from .dtypes import DTYPES
from .gemm import warp_partition

DTS = ('f16', 'bf16', 'f32')
OUTS = ('f32', 'f16', 'bf16')


class AttentionSlice(Slice):
    name = 'attention'
    backends = ('triton', 'tilelang', 'cutile')
    SIMPLEST = {'sq': 32, 'sk': 64, 'd': 32, 'bm': {'triton': 32, 'tilelang': 32, 'cutile': 32},
                'bn': {'triton': 32, 'tilelang': 32, 'cutile': 32}}

    def space(self, backend):
        space = {'dt': DTS, 'out_dt': OUTS, 'sq': (16, 32, 64, 128), 'sk': (16, 32, 64, 128, 256),
                 'd': (16, 32, 64), 'bm': (16, 32, 64), 'bn': (16, 32, 64), 'nnz': (1, 2, 4),
                 'causal': (0, 1), 'qtail': (0, 1), 'ktail': (0, 1), 'bound': ('full', 'causal'),
                 'pair': (0, 1)}
        if backend == 'triton':
            space.update(kmode=('trans', 'kt'), pmode=('cast', 'f32'), amode=('scale', 'dot'),
                         stages=(1, 2, 3), warps=(1, 2, 4, 8), warps2=(1, 2, 4, 8))
        elif backend == 'cutile':
            space.update(amode=('scale', 'dot'), lat=(0, 2, 8), opt=CUTILE_OPT_LEVELS, opt2=CUTILE_OPT_LEVELS)
        else:
            # S (the Q.K^T accumulator) is copied into P, the A operand of
            # P.V: TileLang infers one fragment layout for both only with
            # warps along M (GemmWarpPolicy.FullRow, as its flash-attention
            # examples use) and 16-bit P; other combinations stop in layout
            # inference ("Layout infer conflict between S and P").
            # The epilogue divides with T.ieee_fdiv or `/`: nvcc builds
            # without fast math, so both round correctly on CUDA; the HIP
            # lowering has no rule for the IEEE intrinsic (TileLang#17).
            space.update(dt=('f16', 'bf16'), div=('ieee', 'plain'), loop=('pipelined', 'serial'), stages=(1, 2, 3),
                         threads=(32, 64, 128, 256), threads2=(32, 64, 128, 256))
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
        params['bm'] = min(params['bm'], params['sq'])
        params['bn'] = min(params['bn'], params['sk'])
        if not params['causal']:
            params['bound'] = 'full'
        size = DTYPES[params['dt']].bits // 8
        bm, bn, d = params['bm'], params['bn'], params['d']
        if backend == 'triton':
            # one program holds S (bm x bn) and the accumulator (bm x d) in
            # registers; the loop pipelines its K and V tiles.
            while params['stages'] > 1 and 2 * bn * d * size * params['stages'] > 64 * 1024:
                params['stages'] -= 1
        elif backend == 'tilelang':
            hip = params['cfg_target'] in HIP_TARGETS
            if hip:
                params['div'] = 'plain'
            if params['loop'] == 'serial':
                params['stages'] = 1
            while params['stages'] > 1 and (bm * d + 2 * bn * d) * size * params['stages'] > 96 * 1024:
                params['stages'] -= 1
            # Both T.gemm calls (bm x bn and bm x d) need a warp partition;
            # a CDNA wavefront has 64 threads.
            width = 64 if hip else 32

            def partitioned(threads):
                return (threads >= width and warp_partition(bm, bn, threads // width, 'FullRow')
                        and warp_partition(bm, d, threads // width, 'FullRow'))
            for knob in ('threads', 'threads2'):
                if not partitioned(params[knob]):
                    params[knob] = next((t for t in (32, 64, 128, 256) if partitioned(t)), width)
        else:
            legalize_cutile_configs(params)
        sq, sk = params['sq'], params['sk']
        sqv = sq - sq // 4 - 1 if params['qtail'] else sq
        skv = sk - sk // 4 - 1 if params['ktail'] else sk
        plan = {'backend': backend, 'sqv': sqv, 'skv': skv, 'in_dt': params['dt'], 'out_dt': params['out_dt'],
                'pre': [], 'post': [], 'semantics': 'floor', 'valid': (sqv, d)}
        pair_variants(params, backend)
        return plan

    def plan_data(self, params, plan):
        return {'causal': params['causal'], 'out_dt': plan['out_dt'], 'sqv': plan['sqv'], 'skv': plan['skv']}

    def emit(self, program, config):
        params = dict(program.params)
        plan = self.legalize(params, program.backend)
        if params != program.params:
            raise ValueError('slice program parameters are not legalized')
        backend = program.backend
        seed = config.input_seed if config is not None else 0
        sqv, skv, d = plan['sqv'], plan['skv'], params['d']
        from .base import IMPORTS
        from .runtime import SOURCES
        torch_dt = DTYPES[params['dt']].torch
        lines = [
            'import sys', 'import torch', IMPORTS[backend], '', SOURCES, '',
            f'PLAN = {self.plan_data(params, plan)!r}', '', self.kernel_source(params, plan, backend), '',
            REFERENCE, '',
            'def main():',
            f'    seed = {seed!r}',
            f"    compile_only = _slice_target({params.get('cfg_target', 'native')!r}, {backend!r}, "
            f"{params.get('cfg_amd', 'none')!r})",
            f'    q = _slice_sparse(({sqv}, {d}), {params["nnz"]}, seed, 1)',
            f'    k = _slice_sparse(({skv}, {d}), {params["nnz"]}, seed, 2)',
            f'    v = _slice_values(({skv}, {d}), -4, 4, 0, seed, 3)',
            "    print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
            '    expected = reference(q, k, v)',
            f'    Q, K, V = (_slice_storage(t, {torch_dt!r}) for t in (q, k, v))',
            f'    for label, options in {self.variants(params, backend)!r}:',
            '        previous = None',
            '        for run in range(2):',
            f'            storage, out = _slice_output(tuple(expected.shape), {DTYPES[plan["out_dt"]].torch!r}, {GUARD})',
            "            print(f'TILESMITH_STAGE=execute:{label}:{run}', file=sys.stderr, flush=True)",
            '            try:',
            '                launch(Q, K, V, out, options)',
            '                torch.cuda.synchronize()',
            '            except Exception as exc:',
            '                _slice_reject(exc)',
            '                raise',
            '            if compile_only:',
            '                break',
            f'            guard = torch.cat([storage[:{GUARD}].float(), storage[-{GUARD}:].float()])',
            '            if not bool((guard == 7).all()):',
            f"                raise RuntimeError(f'WRONG RESULT: output canary modified by slice={self.name} variant={{label}}')",
            '            if previous is not None and not torch.equal(_slice_bits(previous), _slice_bits(out)):',
            f"                raise RuntimeError(f'WRONG RESULT: repeat determinism of slice={self.name} variant={{label}}')",
            f"            _slice_compare(out, expected, f'slice={self.name} variant={{label}}')",
            '            previous = out.clone()',
            "    print('ALL PASSED')",
            '',
            "if __name__ == '__main__':",
            '    try:',
            '        main()',
            '    finally:',
            '        _slice_lowering(globals())',
        ]
        return '\n'.join(lines) + '\n'

    # ---- Triton --------------------------------------------------------------
    def triton_kernel(self, params, plan):
        bm, bn, d = params['bm'], params['bn'], params['d']
        sqv, skv = plan['sqv'], plan['skv']
        dt, out_t = DTYPES[params['dt']].triton, DTYPES[plan['out_dt']].triton
        body = ['    pid = tl.program_id(0)',
                f'    rm = pid * {bm} + tl.arange(0, {bm})', f'    rd = tl.arange(0, {d})',
                f'    q = tl.load(Q + rm[:, None] * {d} + rd[None, :], mask=rm[:, None] < {sqv}, other=0.0)',
                f"    m_i = tl.full([{bm}], float('-inf'), tl.float32)",
                f'    l_i = tl.zeros([{bm}], dtype=tl.float32)',
                f'    acc = tl.zeros([{bm}, {d}], dtype=tl.float32)']
        hi = f'tl.minimum({skv}, (pid + 1) * {bm})' if params['bound'] == 'causal' else str(skv)
        body.append(f'    for start in tl.range(0, {hi}, {bn}, num_stages={params["stages"]}):')
        body.append(f'        rn = start + tl.arange(0, {bn})')
        if params['kmode'] == 'kt':
            body += [f'        kt = tl.load(K + rn[None, :] * {d} + rd[:, None], mask=rn[None, :] < {skv}, other=0.0)',
                     '        s = tl.dot(q, kt)']
        else:
            body += [f'        k = tl.load(K + rn[:, None] * {d} + rd[None, :], mask=rn[:, None] < {skv}, other=0.0)',
                     '        s = tl.dot(q, tl.trans(k))']
        cond = f'rn[None, :] < {skv}'
        if params['causal']:
            cond = f'({cond}) & (rn[None, :] <= rm[:, None])'
        body += [f"        s = tl.where({cond}, s, float('-inf'))",
                 '        m_new = tl.maximum(m_i, tl.max(s, 1))',
                 '        alpha = tl.math.exp2(m_i - m_new)',
                 '        p = tl.math.exp2(s - m_new[:, None])',
                 '        l_i = l_i * alpha + tl.sum(p, 1)',
                 f'        v = tl.load(V + rn[:, None] * {d} + rd[None, :], mask=rn[:, None] < {skv}, other=0.0)']
        pv = 'p.to(v.dtype), v' if params['pmode'] == 'cast' else 'p, v.to(tl.float32)'
        if params['amode'] == 'dot':
            body.append(f'        acc = tl.dot({pv}, acc * alpha[:, None])')
        else:
            body.append(f'        acc = acc * alpha[:, None] + tl.dot({pv})')
        body += ['        m_i = m_new',
                 '    o = tl.div_rn(acc, l_i[:, None])',
                 f'    tl.store(OUT + rm[:, None] * {d} + rd[None, :], o.to({out_t}), mask=rm[:, None] < {sqv})']
        grid = math.ceil(sqv / bm)
        return '\n'.join(['@triton.jit', 'def kernel(Q, K, V, OUT):'] + body + [
            '', 'def launch(Q, K, V, out, options):', f'    kernel[({grid},)](Q, K, V, out, **options)'])

    # ---- TileLang ------------------------------------------------------------
    def tilelang_kernel(self, params, plan):
        bm, bn, d = params['bm'], params['bn'], params['d']
        sqv, skv = plan['sqv'], plan['skv']
        dt, out_t = DTYPES[params['dt']].tilelang, DTYPES[plan['out_dt']].tilelang
        policy = 'T.GemmWarpPolicy.FullRow'
        quotient = 'T.ieee_fdiv(acc[i, j], l[i], "rn")' if params['div'] == 'ieee' else '(acc[i, j] / l[i])'
        blocks = f'T.ceildiv({skv}, {bn})'
        if params['bound'] == 'causal':
            blocks = f'T.min({blocks}, T.ceildiv((bx + 1) * {bm}, {bn}))'
        loop = (f'T.Pipelined({blocks}, num_stages={params["stages"]})' if params['loop'] == 'pipelined'
                else f'T.serial({blocks})')
        cond = f'k * {bn} + j < {skv}'
        if params['causal']:
            cond += f' and k * {bn} + j <= bx * {bm} + i'
        lines = [f'Qs = T.alloc_shared(({bm}, {d}), "{dt}")', f'Ks = T.alloc_shared(({bn}, {d}), "{dt}")',
                 f'Vs = T.alloc_shared(({bn}, {d}), "{dt}")', f'S = T.alloc_fragment(({bm}, {bn}), "float32")',
                 f'P = T.alloc_fragment(({bm}, {bn}), "{dt}")', f'acc = T.alloc_fragment(({bm}, {d}), "float32")',
                 f'm = T.alloc_fragment(({bm},), "float32")', f'm_prev = T.alloc_fragment(({bm},), "float32")',
                 f'alpha = T.alloc_fragment(({bm},), "float32")', f'ssum = T.alloc_fragment(({bm},), "float32")',
                 f'l = T.alloc_fragment(({bm},), "float32")',
                 f'T.copy(Q[bx * {bm}, 0], Qs)', 'T.fill(acc, 0)', 'T.fill(l, 0)',
                 'T.fill(m, -T.infinity("float32"))',
                 f'for k in {loop}:',
                 f'    T.copy(K[k * {bn}, 0], Ks)',
                 '    T.clear(S)',
                 f'    T.gemm(Qs, Ks, S, transpose_B=True, policy={policy})',
                 f'    for i, j in T.Parallel({bm}, {bn}):',
                 f'        S[i, j] = T.if_then_else({cond}, S[i, j], -T.infinity("float32"))',
                 '    T.copy(m, m_prev)',
                 '    T.reduce_max(S, m, dim=1, clear=False)',
                 f'    for i in T.Parallel({bm}):',
                 '        alpha[i] = T.exp2(m_prev[i] - m[i])',
                 f'    for i, j in T.Parallel({bm}, {bn}):',
                 '        S[i, j] = T.exp2(S[i, j] - m[i])',
                 '    T.reduce_sum(S, ssum, dim=1)',
                 f'    for i in T.Parallel({bm}):',
                 '        l[i] = l[i] * alpha[i] + ssum[i]',
                 '    T.copy(S, P)',
                 f'    for i, j in T.Parallel({bm}, {d}):',
                 '        acc[i, j] = acc[i, j] * alpha[i]',
                 f'    T.copy(V[k * {bn}, 0], Vs)',
                 f'    T.gemm(P, Vs, acc, policy={policy})',
                 f'for i, j in T.Parallel({bm}, {d}):',
                 f'    if bx * {bm} + i < {sqv}:',
                 f'        O[bx * {bm} + i, j] = T.cast({quotient}, "{out_t}")']
        signature = (f'Q: T.Tensor(({sqv}, {d}), "{dt}"), K: T.Tensor(({skv}, {d}), "{dt}"), '
                     f'V: T.Tensor(({skv}, {d}), "{dt}"), O: T.Tensor(({sqv}, {d}), "{out_t}")')
        body = '\n'.join('                ' + line for line in lines)
        return f'''def build(threads, configs):
    @tilelang.jit(pass_configs=configs)
    def kern():
        @T.prim_func
        def main({signature}):
            with T.Kernel(T.ceildiv({sqv}, {bm}), threads=threads) as bx:
{body}
        return main
    return kern()


_KERNELS = {{}}


def launch(Q, K, V, out, options):
    key = (options['threads'], repr(sorted(options.get('pass_configs', {{}}).items())))
    if key not in _KERNELS:
        _KERNELS[key] = build(options['threads'], options.get('pass_configs'))
    _KERNELS[key](Q, K, V, out)'''

    # ---- cuTile --------------------------------------------------------------
    def cutile_kernel(self, params, plan):
        bm, bn, d = params['bm'], params['bn'], params['d']
        sqv, skv = plan['sqv'], plan['skv']
        dt, out_t = DTYPES[params['dt']].cutile, DTYPES[plan['out_dt']].cutile
        hint = f', latency={params["lat"]}' if params['lat'] else ''
        blocks = math.ceil(skv / bn)
        body = ['    bid = ct.bid(0)',
                f'    q = ct.load(Q, index=(bid, 0), shape=({bm}, {d}), padding_mode=ct.PaddingMode.ZERO)',
                f"    m_i = ct.full(({bm}, 1), float('-inf'), ct.float32)",
                f'    l_i = ct.full(({bm}, 1), 0, ct.float32)',
                f'    acc = ct.full(({bm}, {d}), 0, ct.float32)',
                f'    rows = bid * {bm} + ct.reshape(ct.arange({bm}, dtype=ct.int32), ({bm}, 1))',
                f'    for kb in range({blocks}):',
                f'        k = ct.load(K, index=(kb, 0), shape=({bn}, {d}), padding_mode=ct.PaddingMode.ZERO{hint})',
                f'        s = ct.mma(q, ct.permute(k, (1, 0)), ct.full(({bm}, {bn}), 0, ct.float32))',
                f'        cols = kb * {bn} + ct.reshape(ct.arange({bn}, dtype=ct.int32), (1, {bn}))',
                f'        mask = ct.broadcast_to(cols < {skv}, ({bm}, {bn}))']
        if params['causal']:
            body.append(f'        mask = mask & ct.broadcast_to(cols <= rows, ({bm}, {bn}))')
        body += [f"        s = ct.where(mask, s, ct.full(({bm}, {bn}), float('-inf'), ct.float32))",
                 '        m_new = ct.maximum(m_i, ct.max(s, axis=1, keepdims=True))',
                 '        alpha = ct.exp2(m_i - m_new)',
                 '        p = ct.exp2(s - m_new)',
                 '        l_i = l_i * alpha + ct.sum(p, axis=1, keepdims=True)',
                 f'        v = ct.load(V, index=(kb, 0), shape=({bn}, {d}), padding_mode=ct.PaddingMode.ZERO{hint})']
        if params['amode'] == 'dot':
            body.append(f'        acc = ct.mma(ct.astype(p, {dt}), v, acc * alpha)')
        else:
            body.append(f'        acc = acc * alpha + ct.mma(ct.astype(p, {dt}), v, ct.full(({bm}, {d}), 0, ct.float32))')
        body += ['        m_i = m_new',
                 '    o = ct.truediv(acc, l_i, rounding_mode=ct.RoundingMode.RN)',
                 f'    ct.store(OUT, index=(bid, 0), tile=ct.astype(o, {out_t}))']
        grid = (math.ceil(sqv / bm), 1, 1)
        return '\n'.join(['@ct.kernel', 'def kernel(Q, K, V, OUT):'] + body + [
            '', 'def launch(Q, K, V, out, options):',
            f'    _slice_cutile_launch(kernel, {grid!r}, (Q, K, V, out), options)'])

    def reference(self, params, plan):
        return REFERENCE


REFERENCE = '''def reference(q, k, v):
    """Exact attention: scores and the softmax numerator and denominator are
    exact in float64; the quotient is rounded once to float32 (the kernel's
    correctly rounded division), then to a narrower output dtype."""
    import torch
    from fractions import Fraction
    s = q @ k.T
    if PLAN['causal']:
        rows = torch.arange(s.shape[0])[:, None]
        cols = torch.arange(s.shape[1])[None, :]
        s = torch.where(cols <= rows, s, torch.full_like(s, float('-inf')))
    m = s.max(1, keepdim=True).values
    p = torch.exp2(s - m)
    l = p.sum(1, keepdim=True)
    acc = p @ v
    out = torch.empty_like(acc)
    fmt = PLAN['out_dt']
    for i in range(acc.shape[0]):
        denominator = Fraction(l[i, 0].item())
        for j in range(acc.shape[1]):
            value = _slice_fround(Fraction(acc[i, j].item()) / denominator, 'f32')
            out[i, j] = value if fmt == 'f32' else _slice_fround(value, fmt)
    return out'''
