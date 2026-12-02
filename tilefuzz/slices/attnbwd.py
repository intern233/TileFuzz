"""Attention backward: the FlashAttention-2 gradient kernels.

The backward pass is the other half of every hand-written attention
(TileLang's examples/flash_attention/example_mha_bwd, Triton's
06-fused-attention _attn_bwd_dkdv / _attn_bwd_dq, cuTile's FMHA backward)
and stresses what the forward does not: transposed score tiles (K.Q^T), a
loop over query blocks with the key block resident, the probabilities fed to
a dot as the A operand twice (P^T.dO and dS^T.Q), a second score-shaped dot
(V.dO^T), an elementwise dS = P * (dP - Delta) with a broadcast row vector,
and two or three accumulators carried through one pipelined loop. `grad`
picks one of the two kernels: `kv` (one program per key block; dK and dV)
or `q` (one program per query block; dQ).

The oracle stays exact. Q, K and dO rows are sparse ternary vectors with at
most `nnz` nonzeros and V and Delta hold small integers, so every score and
every dP is a small integer. The kernel receives the row maximum M of the
masked scores (instead of a log-sum-exp) so P = exp2(S - M) is an exact
power of two no smaller than 2**-(2 * nnz), dP - Delta has at most five
significant bits and dS = P * (dP - Delta) is exact in every 16-bit operand
type. The gradients are sums of at most 256 such dyadic terms below 2**13
with no bit finer than 2**-8: float32 accumulators hold them exactly in any
order, and the stores round once to the output type, as the reference does.
"""
import math

from .base import CUTILE_OPT_LEVELS, GUARD, HIP_TARGETS, Slice, legalize_cutile_configs, pair_variants
from .dtypes import DTYPES
from .gemm import warp_partition

DTS = ('f16', 'bf16', 'f32')
OUTS = ('f32', 'f16', 'bf16')


class AttnbwdSlice(Slice):
    name = 'attnbwd'
    backends = ('triton', 'tilelang', 'cutile')
    SIMPLEST = {'sq': 32, 'sk': 32, 'd': 32, 'bm': {'triton': 32, 'tilelang': 32, 'cutile': 32},
                'bn': {'triton': 32, 'tilelang': 32, 'cutile': 32}}

    def space(self, backend):
        space = {'grad': ('kv', 'q'), 'dt': DTS, 'out_dt': OUTS, 'sq': (16, 32, 64, 128),
                 'sk': (16, 32, 64, 128, 256), 'd': (16, 32, 64), 'bm': (16, 32, 64), 'bn': (16, 32, 64),
                 'nnz': (1, 2, 4), 'causal': (0, 1), 'qtail': (0, 1), 'ktail': (0, 1),
                 'bound': ('full', 'causal'), 'acc': ('add', 'dot'), 'pair': (0, 1)}
        if backend == 'triton':
            # tmode: the transposed operand of the score-shaped dots is
            # loaded transposed or transposed with tl.trans; pmode: P and dS
            # enter their dots converted to the operand type or in float32.
            space.update(tmode=('trans', 'load'), pmode=('cast', 'f32'), stages=(1, 2, 3),
                         warps=(1, 2, 4, 8), warps2=(1, 2, 4, 8))
        elif backend == 'cutile':
            space.update(lat=(0, 2, 8), opt=CUTILE_OPT_LEVELS, opt2=CUTILE_OPT_LEVELS)
        else:
            # P and dS reach their T.gemm as a fragment copy (the layout of
            # the score fragment, warps along M as in the forward slice) or
            # through shared memory; `acc` accumulates into the gradient
            # fragment or into a cleared one added afterwards.
            space.update(dt=('f16', 'bf16'), stage=('fragment', 'shared'), loop=('pipelined', 'serial'),
                         stages=(1, 2, 3), threads=(32, 64, 128, 256), threads2=(32, 64, 128, 256))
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
        # the loop streams the tiles of the other side: two per step
        inner, outer = (bm, bn) if params['grad'] == 'kv' else (bn, bm)
        if backend == 'triton':
            while params['stages'] > 1 and 2 * inner * d * size * params['stages'] > 64 * 1024:
                params['stages'] -= 1
        elif backend == 'tilelang':
            hip = params['cfg_target'] in HIP_TARGETS
            if params['loop'] == 'serial':
                params['stages'] = 1
            scores = bm * bn if params['stage'] == 'shared' else 0
            while params['stages'] > 1 and (2 * outer * d + 2 * inner * d * params['stages'] + scores) * size > 96 * 1024:
                params['stages'] -= 1
            # every T.gemm of the kernel needs a warp partition of its
            # output: the score tile and the gradient tile
            rows = bn if params['grad'] == 'kv' else bm
            cols = bm if params['grad'] == 'kv' else bn
            width = 64 if hip else 32

            def partitioned(threads):
                return (threads >= width and warp_partition(rows, cols, threads // width, 'FullRow')
                        and warp_partition(rows, d, threads // width, 'FullRow'))
            for knob in ('threads', 'threads2'):
                if not partitioned(params[knob]):
                    params[knob] = next((t for t in (32, 64, 128, 256) if partitioned(t)), width)
        else:
            legalize_cutile_configs(params)
        sq, sk = params['sq'], params['sk']
        sqv = sq - sq // 4 - 1 if params['qtail'] else sq
        skv = sk - sk // 4 - 1 if params['ktail'] else sk
        shape = (2, skv, d) if params['grad'] == 'kv' else (sqv, d)
        plan = {'backend': backend, 'sqv': sqv, 'skv': skv, 'in_dt': params['dt'], 'out_dt': params['out_dt'],
                'pre': [], 'post': [], 'semantics': 'floor', 'valid': shape}
        pair_variants(params, backend)
        return plan

    def plan_data(self, params, plan):
        return {'grad': params['grad'], 'causal': params['causal'], 'out_dt': plan['out_dt'],
                'sqv': plan['sqv'], 'skv': plan['skv']}

    def emit(self, program, config):
        params = dict(program.params)
        plan = self.legalize(params, program.backend)
        if params != program.params:
            raise ValueError('slice program parameters are not legalized')
        backend = program.backend
        seed = config.input_seed if config is not None else 0
        sqv, skv, d, nnz = plan['sqv'], plan['skv'], params['d'], params['nnz']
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
            f'    q = _slice_sparse(({sqv}, {d}), {nnz}, seed, 1)',
            f'    k = _slice_sparse(({skv}, {d}), {nnz}, seed, 2)',
            f'    v = _slice_values(({skv}, {d}), -4, 4, 0, seed, 3)',
            f'    do = _slice_sparse(({sqv}, {d}), {nnz}, seed, 4)',
            f'    delta = _slice_values(({sqv},), -4, 4, 0, seed, 5)',
            '    m = row_max(q, k)',
            "    print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
            '    expected = reference(q, k, v, do, m, delta)',
            f'    Q, K, V, DO = (_slice_storage(t, {torch_dt!r}) for t in (q, k, v, do))',
            "    M, DL = (_slice_storage(t, 'float32') for t in (m, delta))",
            f'    for label, options in {self.variants(params, backend)!r}:',
            '        previous = None',
            '        for run in range(2):',
            f'            storage, out = _slice_output(tuple(expected.shape), {DTYPES[plan["out_dt"]].torch!r}, {GUARD})',
            "            print(f'TILESMITH_STAGE=execute:{label}:{run}', file=sys.stderr, flush=True)",
            '            try:',
            '                launch(Q, K, V, DO, M, DL, out, options)',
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
            f"            _slice_compare(out, expected, f'slice={self.name} grad={params['grad']} variant={{label}}')",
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
        out_t = DTYPES[plan['out_dt']].triton
        stages = params['stages']
        kv = params['grad'] == 'kv'
        # the resident side (rows of this program) and the streamed side
        own, own_n = ('rn', bn) if kv else ('rm', bm)
        it, it_v = ('rm', sqv) if kv else ('rn', skv)

        def tile(ptr, idx, valid):
            return f'tl.load({ptr} + {idx}[:, None] * {d} + rd[None, :], mask={idx}[:, None] < {valid}, other=0.0)'

        def transposed_dot(a, ptr, b):
            # a . (tile at ptr)^T, the tile loaded as rows or as columns
            if params['tmode'] == 'load':
                return (f'tl.dot({a}, tl.load({ptr} + {it}[None, :] * {d} + rd[:, None], '
                        f'mask={it}[None, :] < {it_v}, other=0.0))')
            return f'tl.dot({a}, tl.trans({b}))'

        def operand(x, other):
            return f'{x}.to({other}.dtype), {other}' if params['pmode'] == 'cast' else f'{x}, {other}.to(tl.float32)'

        def accumulate(name, a, b):
            if params['acc'] == 'dot':
                return f'        {name} = tl.dot({operand(a, b)}, {name})'
            return f'        {name} += tl.dot({operand(a, b)})'

        body = ['    pid = tl.program_id(0)', f'    {own} = pid * {own_n} + tl.arange(0, {own_n})',
                f'    rd = tl.arange(0, {d})']
        cond = f'(rn[:, None] < {skv}) & (rm[None, :] < {sqv})' if kv else f'(rm[:, None] < {sqv}) & (rn[None, :] < {skv})'
        if params['causal']:
            cond += ' & (rn[:, None] <= rm[None, :])' if kv else ' & (rn[None, :] <= rm[:, None])'
        if kv:
            body += [f'    k = {tile("K", "rn", skv)}', f'    v = {tile("V", "rn", skv)}',
                     f'    dk = tl.zeros([{bn}, {d}], dtype=tl.float32)', f'    dv = tl.zeros([{bn}, {d}], dtype=tl.float32)']
            lo = f'pid * {bn} // {bm} * {bm}' if params['bound'] == 'causal' else '0'
            body += [f'    for start in tl.range({lo}, {sqv}, {bm}, num_stages={stages}):',
                     f'        rm = start + tl.arange(0, {bm})',
                     f'        q = {tile("Q", "rm", sqv)}', f'        do = {tile("DO", "rm", sqv)}',
                     f'        m = tl.load(M + rm, mask=rm < {sqv}, other=0.0)',
                     f'        dl = tl.load(DL + rm, mask=rm < {sqv}, other=0.0)',
                     f'        st = {transposed_dot("k", "Q", "q")}',
                     f'        pt = tl.where({cond}, tl.math.exp2(st - m[None, :]), 0.0)',
                     accumulate('dv', 'pt', 'do'),
                     f'        dpt = {transposed_dot("v", "DO", "do")}',
                     '        dst = pt * (dpt - dl[None, :])',
                     accumulate('dk', 'dst', 'q'),
                     f'    tl.store(DK + rn[:, None] * {d} + rd[None, :], dk.to({out_t}), mask=rn[:, None] < {skv})',
                     f'    tl.store(DV + rn[:, None] * {d} + rd[None, :], dv.to({out_t}), mask=rn[:, None] < {skv})']
            signature, grid, outs = 'Q, K, V, DO, M, DL, DK, DV', math.ceil(skv / bn), 'out[0], out[1]'
        else:
            body += [f'    q = {tile("Q", "rm", sqv)}', f'    do = {tile("DO", "rm", sqv)}',
                     f'    m = tl.load(M + rm, mask=rm < {sqv}, other=0.0)',
                     f'    dl = tl.load(DL + rm, mask=rm < {sqv}, other=0.0)',
                     f'    dq = tl.zeros([{bm}, {d}], dtype=tl.float32)']
            hi = f'tl.minimum({skv}, (pid + 1) * {bm})' if params['bound'] == 'causal' else str(skv)
            body += [f'    for start in tl.range(0, {hi}, {bn}, num_stages={stages}):',
                     f'        rn = start + tl.arange(0, {bn})',
                     f'        k = {tile("K", "rn", skv)}', f'        v = {tile("V", "rn", skv)}',
                     f'        s = {transposed_dot("q", "K", "k")}',
                     f'        p = tl.where({cond}, tl.math.exp2(s - m[:, None]), 0.0)',
                     f'        dp = {transposed_dot("do", "V", "v")}',
                     '        ds = p * (dp - dl[:, None])',
                     accumulate('dq', 'ds', 'k'),
                     f'    tl.store(DQ + rm[:, None] * {d} + rd[None, :], dq.to({out_t}), mask=rm[:, None] < {sqv})']
            signature, grid, outs = 'Q, K, V, DO, M, DL, DQ', math.ceil(sqv / bm), 'out'
        return '\n'.join(['@triton.jit', f'def kernel({signature}):'] + body + [
            '', 'def launch(Q, K, V, DO, M, DL, out, options):',
            f'    kernel[({grid},)](Q, K, V, DO, M, DL, {outs}, **options)'])

    # ---- TileLang ------------------------------------------------------------
    def tilelang_kernel(self, params, plan):
        bm, bn, d = params['bm'], params['bn'], params['d']
        sqv, skv = plan['sqv'], plan['skv']
        dt, out_t = DTYPES[params['dt']].tilelang, DTYPES[plan['out_dt']].tilelang
        policy = 'T.GemmWarpPolicy.FullRow'
        kv = params['grad'] == 'kv'
        rows, cols = (bn, bm) if kv else (bm, bn)
        alloc_a = 'T.alloc_shared' if params['stage'] == 'shared' else 'T.alloc_fragment'

        def loop(start, stop):
            if params['loop'] == 'pipelined':
                return f'T.Pipelined({start}, {stop}, num_stages={params["stages"]})'
            return f'T.serial({start}, {stop})'

        def accumulate(a, b, grad):
            if params['acc'] == 'dot':
                return [f'    T.gemm({a}, {b}, {grad}, policy={policy})']
            return [f'    T.clear(part)', f'    T.gemm({a}, {b}, part, policy={policy})',
                    f'    for i, j in T.Parallel({rows}, {d}):', f'        {grad}[i, j] = {grad}[i, j] + part[i, j]']

        lines = [f'Ks = T.alloc_shared(({bn}, {d}), "{dt}")', f'Vs = T.alloc_shared(({bn}, {d}), "{dt}")',
                 f'Qs = T.alloc_shared(({bm}, {d}), "{dt}")', f'dOs = T.alloc_shared(({bm}, {d}), "{dt}")',
                 f'Ms = T.alloc_shared(({bm},), "float32")', f'Ds = T.alloc_shared(({bm},), "float32")',
                 f'S = T.alloc_fragment(({rows}, {cols}), "float32")',
                 f'dP = T.alloc_fragment(({rows}, {cols}), "float32")',
                 f'A = {alloc_a}(({rows}, {cols}), "{dt}")']
        if params['acc'] != 'dot':
            lines.append(f'part = T.alloc_fragment(({rows}, {d}), "float32")')
        if kv:
            lines += [f'dk = T.alloc_fragment(({bn}, {d}), "float32")', f'dv = T.alloc_fragment(({bn}, {d}), "float32")',
                      f'T.copy(K[bx * {bn}, 0], Ks)', f'T.copy(V[bx * {bn}, 0], Vs)', 'T.clear(dk)', 'T.clear(dv)']
            lo = f'T.floordiv(bx * {bn}, {bm})' if params['bound'] == 'causal' else '0'
            cond = f'bx * {bn} + i < {skv} and k * {bm} + j < {sqv}'
            if params['causal']:
                cond += f' and bx * {bn} + i <= k * {bm} + j'
            lines += [f'for k in {loop(lo, f"T.ceildiv({sqv}, {bm})")}:',
                      f'    T.copy(Q[k * {bm}, 0], Qs)', f'    T.copy(dO[k * {bm}, 0], dOs)',
                      f'    T.copy(M[k * {bm}], Ms)', f'    T.copy(DL[k * {bm}], Ds)',
                      '    T.clear(S)', f'    T.gemm(Ks, Qs, S, transpose_B=True, policy={policy})',
                      f'    for i, j in T.Parallel({bn}, {bm}):',
                      f'        S[i, j] = T.if_then_else({cond}, T.exp2(S[i, j] - Ms[j]), 0)',
                      '    T.clear(dP)', f'    T.gemm(Vs, dOs, dP, transpose_B=True, policy={policy})',
                      '    T.copy(S, A)']
            lines += accumulate('A', 'dOs', 'dv')
            lines += [f'    for i, j in T.Parallel({bn}, {bm}):', '        dP[i, j] = S[i, j] * (dP[i, j] - Ds[j])',
                      '    T.copy(dP, A)']
            lines += accumulate('A', 'Qs', 'dk')
            lines += [f'for i, j in T.Parallel({bn}, {d}):', f'    if bx * {bn} + i < {skv}:',
                      f'        dK[bx * {bn} + i, j] = T.cast(dk[i, j], "{out_t}")',
                      f'        dV[bx * {bn} + i, j] = T.cast(dv[i, j], "{out_t}")']
            outs = f'dK: T.Tensor(({skv}, {d}), "{out_t}"), dV: T.Tensor(({skv}, {d}), "{out_t}")'
            blocks, call = f'T.ceildiv({skv}, {bn})', 'out[0], out[1]'
        else:
            hi = f'T.ceildiv({skv}, {bn})'
            if params['bound'] == 'causal':
                hi = f'T.min({hi}, T.ceildiv((bx + 1) * {bm}, {bn}))'
            cond = f'bx * {bm} + i < {sqv} and k * {bn} + j < {skv}'
            if params['causal']:
                cond += f' and k * {bn} + j <= bx * {bm} + i'
            lines += [f'dq = T.alloc_fragment(({bm}, {d}), "float32")',
                      f'T.copy(Q[bx * {bm}, 0], Qs)', f'T.copy(dO[bx * {bm}, 0], dOs)',
                      f'T.copy(M[bx * {bm}], Ms)', f'T.copy(DL[bx * {bm}], Ds)', 'T.clear(dq)',
                      f'for k in {loop(0, hi)}:',
                      f'    T.copy(K[k * {bn}, 0], Ks)', f'    T.copy(V[k * {bn}, 0], Vs)',
                      '    T.clear(S)', f'    T.gemm(Qs, Ks, S, transpose_B=True, policy={policy})',
                      '    T.clear(dP)', f'    T.gemm(dOs, Vs, dP, transpose_B=True, policy={policy})',
                      f'    for i, j in T.Parallel({bm}, {bn}):',
                      f'        S[i, j] = T.if_then_else({cond}, T.exp2(S[i, j] - Ms[i]), 0)',
                      f'    for i, j in T.Parallel({bm}, {bn}):', '        dP[i, j] = S[i, j] * (dP[i, j] - Ds[i])',
                      '    T.copy(dP, A)']
            lines += accumulate('A', 'Ks', 'dq')
            lines += [f'for i, j in T.Parallel({bm}, {d}):', f'    if bx * {bm} + i < {sqv}:',
                      f'        dQ[bx * {bm} + i, j] = T.cast(dq[i, j], "{out_t}")']
            outs = f'dQ: T.Tensor(({sqv}, {d}), "{out_t}")'
            blocks, call = f'T.ceildiv({sqv}, {bm})', 'out'
        signature = (f'Q: T.Tensor(({sqv}, {d}), "{dt}"), K: T.Tensor(({skv}, {d}), "{dt}"), '
                     f'V: T.Tensor(({skv}, {d}), "{dt}"), dO: T.Tensor(({sqv}, {d}), "{dt}"), '
                     f'M: T.Tensor(({sqv},), "float32"), DL: T.Tensor(({sqv},), "float32"), {outs}')
        body = '\n'.join('                ' + line for line in lines)
        return f'''def build(threads, configs):
    @tilelang.jit(pass_configs=configs)
    def kern():
        @T.prim_func
        def main({signature}):
            with T.Kernel({blocks}, threads=threads) as bx:
{body}
        return main
    return kern()


_KERNELS = {{}}


def launch(Q, K, V, DO, M, DL, out, options):
    key = (options['threads'], repr(sorted(options.get('pass_configs', {{}}).items())))
    if key not in _KERNELS:
        _KERNELS[key] = build(options['threads'], options.get('pass_configs'))
    _KERNELS[key](Q, K, V, DO, M, DL, {call})'''

    # ---- cuTile --------------------------------------------------------------
    def cutile_kernel(self, params, plan):
        bm, bn, d = params['bm'], params['bn'], params['d']
        sqv, skv = plan['sqv'], plan['skv']
        dt, out_t = DTYPES[params['dt']].cutile, DTYPES[plan['out_dt']].cutile
        hint = f', latency={params["lat"]}' if params['lat'] else ''
        kv = params['grad'] == 'kv'
        zero = 'padding_mode=ct.PaddingMode.ZERO'

        def tile(arr, index, rows):
            return f'ct.load({arr}, index=({index}, 0), shape=({rows}, {d}), {zero}{hint})'

        def vector(arr, index, shape):
            return f'ct.reshape(ct.load({arr}, index=({index},), shape=({bm},), {zero}), {shape})'

        def accumulate(name, a, b, rows):
            if params['acc'] == 'dot':
                return f'        {name} = ct.mma(ct.astype({a}, {dt}), {b}, {name})'
            return f'        {name} = {name} + ct.mma(ct.astype({a}, {dt}), {b}, ct.full(({rows}, {d}), 0, ct.float32))'

        body = ['    bid = ct.bid(0)']
        if kv:
            body += [f'    k = {tile("K", "bid", bn)}', f'    v = {tile("V", "bid", bn)}',
                     f'    dk = ct.full(({bn}, {d}), 0, ct.float32)', f'    dv = ct.full(({bn}, {d}), 0, ct.float32)',
                     f'    rows = bid * {bn} + ct.reshape(ct.arange({bn}, dtype=ct.int32), ({bn}, 1))']
            lo = f'bid * {bn} // {bm}' if params['bound'] == 'causal' else '0'
            body += [f'    for qb in range({lo}, {math.ceil(sqv / bm)}):',
                     f'        q = {tile("Q", "qb", bm)}', f'        do = {tile("DO", "qb", bm)}',
                     f'        m = {vector("M", "qb", f"(1, {bm})")}', f'        dl = {vector("DL", "qb", f"(1, {bm})")}',
                     f'        cols = qb * {bm} + ct.reshape(ct.arange({bm}, dtype=ct.int32), (1, {bm}))',
                     f'        mask = ct.broadcast_to(rows < {skv}, ({bn}, {bm})) & ct.broadcast_to(cols < {sqv}, ({bn}, {bm}))']
            if params['causal']:
                body.append(f'        mask = mask & ct.broadcast_to(rows <= cols, ({bn}, {bm}))')
            body += [f'        st = ct.mma(k, ct.permute(q, (1, 0)), ct.full(({bn}, {bm}), 0, ct.float32))',
                     f'        pt = ct.where(mask, ct.exp2(st - m), ct.full(({bn}, {bm}), 0, ct.float32))',
                     accumulate('dv', 'pt', 'do', bn),
                     f'        dpt = ct.mma(v, ct.permute(do, (1, 0)), ct.full(({bn}, {bm}), 0, ct.float32))',
                     '        dst = pt * (dpt - dl)',
                     accumulate('dk', 'dst', 'q', bn),
                     f'    ct.store(DK, index=(bid, 0), tile=ct.astype(dk, {out_t}))',
                     f'    ct.store(DV, index=(bid, 0), tile=ct.astype(dv, {out_t}))']
            signature, grid, outs = 'Q, K, V, DO, M, DL, DK, DV', (math.ceil(skv / bn), 1, 1), 'out[0], out[1]'
        else:
            body += [f'    q = {tile("Q", "bid", bm)}', f'    do = {tile("DO", "bid", bm)}',
                     f'    m = {vector("M", "bid", f"({bm}, 1)")}', f'    dl = {vector("DL", "bid", f"({bm}, 1)")}',
                     f'    dq = ct.full(({bm}, {d}), 0, ct.float32)',
                     f'    rows = bid * {bm} + ct.reshape(ct.arange({bm}, dtype=ct.int32), ({bm}, 1))']
            blocks = math.ceil(skv / bn)
            hi = f'min({blocks}, (bid * {bm} + {bm} + {bn - 1}) // {bn})' if params['bound'] == 'causal' else str(blocks)
            body += [f'    for kb in range({hi}):',
                     f'        k = {tile("K", "kb", bn)}', f'        v = {tile("V", "kb", bn)}',
                     f'        cols = kb * {bn} + ct.reshape(ct.arange({bn}, dtype=ct.int32), (1, {bn}))',
                     f'        mask = ct.broadcast_to(rows < {sqv}, ({bm}, {bn})) & ct.broadcast_to(cols < {skv}, ({bm}, {bn}))']
            if params['causal']:
                body.append(f'        mask = mask & ct.broadcast_to(cols <= rows, ({bm}, {bn}))')
            body += [f'        s = ct.mma(q, ct.permute(k, (1, 0)), ct.full(({bm}, {bn}), 0, ct.float32))',
                     f'        p = ct.where(mask, ct.exp2(s - m), ct.full(({bm}, {bn}), 0, ct.float32))',
                     f'        dp = ct.mma(do, ct.permute(v, (1, 0)), ct.full(({bm}, {bn}), 0, ct.float32))',
                     '        ds = p * (dp - dl)',
                     accumulate('dq', 'ds', 'k', bm),
                     f'    ct.store(DQ, index=(bid, 0), tile=ct.astype(dq, {out_t}))']
            signature, grid, outs = 'Q, K, V, DO, M, DL, DQ', (math.ceil(sqv / bm), 1, 1), 'out'
        return '\n'.join(['@ct.kernel', f'def kernel({signature}):'] + body + [
            '', 'def launch(Q, K, V, DO, M, DL, out, options):',
            f'    _slice_cutile_launch(kernel, {grid!r}, (Q, K, V, DO, M, DL, {outs}), options)'])

    def reference(self, params, plan):
        return REFERENCE


REFERENCE = '''def row_max(q, k):
    """The row maximum of the masked scores (each row sees key 0)."""
    import torch
    s = q @ k.T
    if PLAN['causal']:
        rows = torch.arange(s.shape[0])[:, None]
        cols = torch.arange(s.shape[1])[None, :]
        s = torch.where(cols <= rows, s, torch.full_like(s, float('-inf')))
    return s.max(1).values


def reference(q, k, v, do, m, delta):
    """Exact attention gradients in float64 (every value is a dyadic rational
    with at most 22 significant bits), rounded once to the output type."""
    import torch
    s = q @ k.T
    visible = torch.ones_like(s, dtype=torch.bool)
    if PLAN['causal']:
        visible = torch.arange(s.shape[1])[None, :] <= torch.arange(s.shape[0])[:, None]
    p = torch.where(visible, torch.exp2(s - m[:, None]), torch.zeros_like(s))
    ds = p * (do @ v.T - delta[:, None])
    grads = torch.stack([ds.T @ q, p.T @ do]) if PLAN['grad'] == 'kv' else ds @ k
    name = {'f32': 'float32', 'f16': 'float16', 'bf16': 'bfloat16'}[PLAN['out_dt']]
    return grads.to(getattr(torch, name)).double()'''
