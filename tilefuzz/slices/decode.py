"""Split-KV attention decoding over a paged KV cache (TileLang, Triton).

TileLang's examples/flash_decoding and deepseek_mla (and the paged and
split-KV kernels of deepseek_v32, vLLM-style serving) decode one query token
per sequence against a KV cache in two kernels: a split kernel where each
program takes one (sequence, KV head, split) and runs the online softmax
over that split's share of the sequence for every query head of the KV
head's group (GQA), writing partial results; and a combine kernel that
merges the splits of each (sequence, head). The cache is paged: K and V
live in a pool of fixed-size pages and a per-sequence block table maps a
token's page; sequence lengths are runtime values, so a split's loop
bounds, tails and emptiness (splits past the end) are decided at run time.
The attention slice covers none of this: one kernel, compile-time lengths,
contiguous K and V.

A program fixes the batch, KV heads, group size, head dim, the sequence
lengths (all full, ragged, length-1, around page boundaries), the page size,
the cache layout (paged or contiguous), how a tile is fetched from a page
(one T.copy / pointer block per page when a tile fits in a page, or a
per-row gather through the block table), whether pages are shuffled, the
number of splits, tiles, loop form and the combine (two passes over the
splits, or an online rescale).

The oracle stays exact (see attention): Q and K rows are sparse ternary
vectors, so scores are integers in [-nnz, nnz] and every exp2(s - m) is a
power of two no smaller than 2**-(2 nnz); V holds small integers. The split
kernel stores its unnormalized accumulator, row sum and row max (not
normalized outputs and log-sum-exps, which would round), the combine
rescales them by powers of two and divides once with a correctly rounded
division, and the reference rounds the exact quotient once to float32 (and
to a narrower output dtype). Outputs are compared bit for bit.
"""
import math

from .base import GUARD, HIP_TARGETS, IMPORTS, Slice, launch_options, pair_variants
from .dtypes import DTYPES
from .gemm import warp_partition

# Sequence lengths for maximum length T and page size P (all >= 1).
LENS = {'full': lambda T, P, b: [T] * b,
        'ragged': lambda T, P, b: [T, max(1, T - 5), max(1, T // 3 + 1)][:b],
        'one': lambda T, P, b: [1, T, 2][:b],
        'pagebound': lambda T, P, b: [min(T, P), min(T, P + 1), min(T, max(1, P - 1))][:b]}


def dims(params):
    """(lengths, chunk, padded length, pages per sequence)."""
    T, P, S, bn = params['maxlen'], params['page'], params['splits'], params['bn']
    lens = LENS[params['lens']](T, P, params['b'])
    chunk = -(-T // (S * bn)) * bn  # tokens per split, whole tiles
    padded = S * chunk
    pages = -(-padded // P)
    return lens, chunk, padded, pages


class DecodeSlice(Slice):
    name = 'decode'
    backends = ('tilelang', 'triton')
    SIMPLEST = {'layout': 'paged', 'gather': 'tile', 'table': 'ident', 'splits': 1, 'combine': 'twopass',
                'lens': 'full', 'grp': 1, 'hk': 1, 'b': 1}

    def space(self, backend):
        space = {'dt': ('f16', 'bf16'), 'out_dt': ('f32', 'f16', 'bf16'),
                 'b': (2, 1, 3), 'hk': (1, 2), 'grp': (4, 1, 2, 8, 16), 'd': (32, 16, 64),
                 'maxlen': (128, 64, 256, 40), 'lens': tuple(LENS), 'page': (32, 16, 64),
                 'layout': ('paged', 'contig'), 'gather': ('tile', 'row'), 'table': ('perm', 'ident'),
                 'splits': (4, 1, 2, 8), 'bn': (32, 16, 64), 'bh': (16, 32, 64), 'nnz': (1, 2, 4),
                 'combine': ('twopass', 'online'), 'pair': (0, 1)}
        if backend == 'tilelang':
            # T.ieee_fdiv has no HIP lowering (TileLang#17): plain `/` there
            space.update(div=('ieee', 'plain'), loop=('pipelined', 'serial'), stages=(1, 2, 3), threads=(128, 32, 64, 256),
                         threads2=(128, 32, 64, 256))
        else:
            space.update(stages=(1, 2, 3), warps=(4, 1, 2, 8), warps2=(4, 1, 2, 8))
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
        params['bh'] = max(params['bh'], params['grp'])  # one tile holds the group's query heads
        if params['layout'] == 'contig':
            params['gather'], params['table'] = 'tile', 'ident'
        elif params['gather'] == 'tile' and params['page'] % params['bn']:
            params['bn'] = math.gcd(params['bn'], params['page'])  # a tile lies inside one page
        size = DTYPES[params['dt']].bits // 8
        bh, bn, d = params['bh'], params['bn'], params['d']
        if backend == 'tilelang':
            hip = params['cfg_target'] in HIP_TARGETS
            if hip:
                params['div'] = 'plain'
            if params['loop'] == 'serial':
                params['stages'] = 1
            while params['stages'] > 1 and (bh * d + 2 * bn * d) * size * params['stages'] > 96 * 1024:
                params['stages'] -= 1
            width = 64 if hip else 32

            def partitioned(threads):
                return (threads >= width and warp_partition(bh, bn, threads // width, 'FullRow')
                        and warp_partition(bh, d, threads // width, 'FullRow'))
            if not any(partitioned(t) for t in (32, 64, 128, 256)):
                params['bh'] = bh = 64 if hip else max(bh, 16)
            for knob in ('threads', 'threads2'):
                if not partitioned(params[knob]):
                    params[knob] = next((t for t in (32, 64, 128, 256) if partitioned(t)), width)
        else:
            while params['stages'] > 1 and 2 * bn * d * size * params['stages'] > 64 * 1024:
                params['stages'] -= 1
        pair_variants(params, backend)
        lens, chunk, padded, pages = dims(params)
        return {'backend': backend, 'in_dt': params['dt'], 'out_dt': params['out_dt'], 'lens': lens,
                'chunk': chunk, 'padded': padded, 'pages': pages, 'h': params['hk'] * params['grp'],
                'pre': [], 'post': [], 'semantics': 'floor'}

    def variants(self, params, backend):
        config = launch_options(params, backend)
        if backend == 'triton':
            first = (f"w{params['warps']}", {'num_warps': params['warps'], **config})
            second = (f"w{params['warps2']}", {'num_warps': params['warps2'], **config})
        else:
            first = (f"t{params['threads']}", {'threads': params['threads'], **config})
            second = (f"t{params['threads2']}", {'threads': params['threads2'], **config})
        return [first] if not params['pair'] or first[0] == second[0] else [first, second]

    def plan_data(self, params, plan):
        return {'b': params['b'], 'hk': params['hk'], 'grp': params['grp'], 'h': plan['h'], 'd': params['d'],
                'page': params['page'], 'splits': params['splits'], 'layout': params['layout'],
                'table': params['table'], 'out_dt': plan['out_dt'],
                **{key: plan[key] for key in ('lens', 'chunk', 'padded', 'pages')}}

    def input_shapes(self, plan):
        return None

    # ---- harness ------------------------------------------------------------
    def emit(self, program, config):
        params = dict(program.params)
        backend = program.backend
        plan = self.legalize(params, backend)
        if params != program.params:
            raise ValueError('slice program parameters are not legalized')
        from .runtime import SOURCES
        seed = config.input_seed if config is not None else 0
        torch_dt, out_torch = DTYPES[params['dt']].torch, DTYPES[plan['out_dt']].torch
        nnz = params['nnz']
        lines = [
            'import sys', 'import torch', IMPORTS[backend], '', SOURCES, '',
            f'PLAN = {self.plan_data(params, plan)!r}', '', self.kernel_source(params, plan, backend), '',
            CACHE, '', REFERENCE, '',
            'def main():',
            f'    seed = {seed!r}',
            f"    compile_only = _slice_target({params.get('cfg_target', 'native')!r}, {backend!r}, "
            f"{params.get('cfg_amd', 'none')!r})",
            '    P = PLAN',
            f"    q = _slice_sparse((P['b'] * P['h'], P['d']), {nnz}, seed, 1).reshape(P['b'], P['h'], P['d'])",
            f"    k = _slice_sparse((P['b'] * P['padded'] * P['hk'], P['d']), {nnz}, seed, 2).reshape("
            "P['b'], P['padded'], P['hk'], P['d'])",
            "    v = _slice_values((P['b'], P['padded'], P['hk'], P['d']), -4, 4, 0, seed, 3)",
            "    print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
            '    expected = reference(q, k, v)',
            '    kc, vc, table = cache(k, v, seed)',
            f'    Q, Kc, Vc = (_slice_storage(t, {torch_dt!r}) for t in (q, kc, vc))',
            "    Tab = torch.tensor(table, dtype=torch.int32, device='cuda')",
            "    Lens = torch.tensor(P['lens'], dtype=torch.int32, device='cuda')",
            "    shape = (P['b'], P['h'], P['splits'])",
            f'    for label, options in {self.variants(params, backend)!r}:',
            '        previous = None',
            '        for run in range(2):',
            "            Acc = torch.zeros(shape + (P['d'],), dtype=torch.float32, device='cuda')",
            "            L = torch.zeros(shape, dtype=torch.float32, device='cuda')",
            "            M = torch.zeros(shape, dtype=torch.float32, device='cuda')",
            f"            storage, out = _slice_output((P['b'], P['h'], P['d']), {out_torch!r}, {GUARD})",
            "            print(f'TILESMITH_STAGE=execute:{label}:{run}', file=sys.stderr, flush=True)",
            '            try:',
            '                launch(Q, Kc, Vc, Tab, Lens, Acc, L, M, out, options)',
            '                torch.cuda.synchronize()',
            '            except Exception as exc:',
            '                _slice_reject(exc)',
            '                raise',
            '            if compile_only:',
            '                break',
            f'            guard = torch.cat([storage[:{GUARD}].float(), storage[-{GUARD}:].float()])',
            '            if not bool((guard == 7).all()):',
            "                raise RuntimeError(f'WRONG RESULT: output canary modified by slice=decode variant={label}')",
            '            if previous is not None and not torch.equal(_slice_bits(previous), _slice_bits(out)):',
            "                raise RuntimeError(f'WRONG RESULT: repeat determinism of slice=decode variant={label}')",
            "            _slice_compare(out, expected, f'slice=decode variant={label}')",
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

    def kernel_source(self, params, plan, backend):
        if backend == 'triton':
            return self.triton_kernel(params, plan)
        return self.tilelang_kernel(params, plan)

    def cache_shape(self, params, plan):
        if params['layout'] == 'paged':
            # one spare page past the sequences' pages, never referenced
            return (params['b'] * plan['pages'] + 1, params['page'], params['hk'], params['d'])
        return (params['b'], plan['padded'], params['hk'], params['d'])

    # ---- TileLang -------------------------------------------------------------
    def tilelang_kernel(self, params, plan):
        p = params
        b, hk, grp, d, bh, bn = p['b'], p['hk'], p['grp'], p['d'], p['bh'], p['bn']
        h, S, chunk, P, npg = plan['h'], p['splits'], plan['chunk'], p['page'], plan['pages']
        dt, out_t = DTYPES[p['dt']].tilelang, DTYPES[plan['out_dt']].tilelang
        kshape = self.cache_shape(p, plan)
        policy = 'T.GemmWarpPolicy.FullRow'
        t0 = f'lo + kb * {bn}'

        def fetch(src, dst):
            if p['layout'] == 'contig':
                return [f'T.copy({src}[bb, {t0}:{t0} + {bn}, bk, :], {dst})']
            if p['gather'] == 'tile':
                return [f'page = Tab[bb, ({t0}) // {P}]',
                        f'T.copy({src}[page, ({t0}) % {P}:({t0}) % {P} + {bn}, bk, :], {dst})']
            return [f'for j, c in T.Parallel({bn}, {d}):',
                    f'    {dst}[j, c] = {src}[Tab[bb, ({t0} + j) // {P}], ({t0} + j) % {P}, bk, c]']
        blocks = f'T.ceildiv(T.max(hi - lo, 0), {bn})'
        loop = (f'T.Pipelined({blocks}, num_stages={p["stages"]})' if p['loop'] == 'pipelined'
                else f'T.serial({blocks})')
        lines = [f'Qs = T.alloc_shared(({bh}, {d}), "{dt}")', f'Ks = T.alloc_shared(({bn}, {d}), "{dt}")',
                 f'Vs = T.alloc_shared(({bn}, {d}), "{dt}")', f'Sf = T.alloc_fragment(({bh}, {bn}), "float32")',
                 f'Pf = T.alloc_fragment(({bh}, {bn}), "{dt}")', f'acc = T.alloc_fragment(({bh}, {d}), "float32")',
                 f'm = T.alloc_fragment(({bh},), "float32")', f'm_prev = T.alloc_fragment(({bh},), "float32")',
                 f'alpha = T.alloc_fragment(({bh},), "float32")', f'ssum = T.alloc_fragment(({bh},), "float32")',
                 f'l = T.alloc_fragment(({bh},), "float32")',
                 'lo = T.alloc_var(dtype="int32")', 'hi = T.alloc_var(dtype="int32")']
        if p['layout'] == 'paged' and p['gather'] == 'tile':
            lines.append('page = T.alloc_var(dtype="int32")')
        lines += [f'for r, c in T.Parallel({bh}, {d}):',
                  f'    Qs[r, c] = T.if_then_else(r < {grp}, Q[bb, bk * {grp} + T.min(r, {grp - 1}), c], '
                  f'T.cast(0, "{dt}"))',
                  f'lo = bs * {chunk}', f'hi = T.min(Lens[bb], lo + {chunk})',
                  'T.fill(acc, 0)', 'T.fill(l, 0)', 'T.fill(m, -T.infinity("float32"))',
                  f'for kb in {loop}:']
        body = fetch('Kc', 'Ks') + [
            'T.clear(Sf)', f'T.gemm(Qs, Ks, Sf, transpose_B=True, policy={policy})',
            f'for i, j in T.Parallel({bh}, {bn}):',
            f'    Sf[i, j] = T.if_then_else({t0} + j < hi, Sf[i, j], -T.infinity("float32"))',
            'T.copy(m, m_prev)', 'T.reduce_max(Sf, m, dim=1, clear=False)',
            f'for i in T.Parallel({bh}):', '    alpha[i] = T.exp2(m_prev[i] - m[i])',
            f'for i, j in T.Parallel({bh}, {bn}):', '    Sf[i, j] = T.exp2(Sf[i, j] - m[i])',
            'T.reduce_sum(Sf, ssum, dim=1)',
            f'for i in T.Parallel({bh}):', '    l[i] = l[i] * alpha[i] + ssum[i]',
            'T.copy(Sf, Pf)',
            f'for i, j in T.Parallel({bh}, {d}):', '    acc[i, j] = acc[i, j] * alpha[i]'] + fetch('Vc', 'Vs') + [
            f'T.gemm(Pf, Vs, acc, policy={policy})']
        lines += ['    ' + line for line in body]
        lines += [f'for i, j in T.Parallel({bh}, {d}):',
                  f'    if i < {grp}:', f'        Acc[bb, bk * {grp} + i, bs, j] = acc[i, j]',
                  f'for i in T.Parallel({bh}):',
                  f'    if i < {grp}:', f'        L[bb, bk * {grp} + i, bs] = l[i]',
                  f'        M[bb, bk * {grp} + i, bs] = m[i]']
        split_body = '\n'.join('                ' + line for line in lines)
        if p['combine'] == 'twopass':
            comb = ['mx = T.alloc_var(dtype="float32")', 'den = T.alloc_var(dtype="float32")',
                    f'o = T.alloc_fragment(({d},), "float32")',
                    'mx = M[bb, hh, 0]', f'for s in T.serial({S}):', '    mx = T.max(mx, M[bb, hh, s])',
                    'den = T.float32(0)', f'for s in T.serial({S}):', '    den = den + T.exp2(M[bb, hh, s] - mx) * L[bb, hh, s]',
                    'T.clear(o)', f'for s in T.serial({S}):', f'    for j in T.Parallel({d}):',
                    '        o[j] = o[j] + T.exp2(M[bb, hh, s] - mx) * Acc[bb, hh, s, j]']
        else:
            comb = ['mx = T.alloc_var(dtype="float32")', 'den = T.alloc_var(dtype="float32")',
                    'nx = T.alloc_var(dtype="float32")', f'o = T.alloc_fragment(({d},), "float32")',
                    'mx = M[bb, hh, 0]', 'den = L[bb, hh, 0]',
                    f'for j in T.Parallel({d}):', '    o[j] = Acc[bb, hh, 0, j]',
                    f'for s in T.serial(1, {S}):', '    nx = T.max(mx, M[bb, hh, s])',
                    '    den = den * T.exp2(mx - nx) + L[bb, hh, s] * T.exp2(M[bb, hh, s] - nx)',
                    f'    for j in T.Parallel({d}):',
                    '        o[j] = o[j] * T.exp2(mx - nx) + Acc[bb, hh, s, j] * T.exp2(M[bb, hh, s] - nx)',
                    '    mx = nx']
        quotient = 'T.ieee_fdiv(o[j], den, "rn")' if p['div'] == 'ieee' else '(o[j] / den)'
        comb += [f'for j in T.Parallel({d}):', f'    O[bb, hh, j] = T.cast({quotient}, "{out_t}")']
        comb_body = '\n'.join('                ' + line for line in comb)
        return f'''def build(threads, configs):
    @tilelang.jit(pass_configs=configs)
    def split_kern():
        @T.prim_func
        def split(Q: T.Tensor(({b}, {h}, {d}), "{dt}"), Kc: T.Tensor({kshape}, "{dt}"),
                  Vc: T.Tensor({kshape}, "{dt}"), Tab: T.Tensor(({b}, {npg}), "int32"), Lens: T.Tensor(({b},), "int32"),
                  Acc: T.Tensor(({b}, {h}, {S}, {d}), "float32"), L: T.Tensor(({b}, {h}, {S}), "float32"),
                  M: T.Tensor(({b}, {h}, {S}), "float32")):
            with T.Kernel({S}, {hk}, {b}, threads=threads) as (bs, bk, bb):
{split_body}
        return split

    @tilelang.jit(pass_configs=configs)
    def combine_kern():
        @T.prim_func
        def combine(Acc: T.Tensor(({b}, {h}, {S}, {d}), "float32"), L: T.Tensor(({b}, {h}, {S}), "float32"),
                    M: T.Tensor(({b}, {h}, {S}), "float32"), O: T.Tensor(({b}, {h}, {d}), "{out_t}")):
            with T.Kernel({h}, {b}, threads=32) as (hh, bb):
{comb_body}
        return combine
    return split_kern(), combine_kern()


_KERNELS = {{}}


def launch(Q, Kc, Vc, Tab, Lens, Acc, L, M, out, options):
    key = (options['threads'], repr(sorted(options.get('pass_configs', {{}}).items())))
    if key not in _KERNELS:
        _KERNELS[key] = build(options['threads'], options.get('pass_configs'))
    split, combine = _KERNELS[key]
    split(Q, Kc, Vc, Tab, Lens, Acc, L, M)
    combine(Acc, L, M, out)'''

    # ---- Triton ---------------------------------------------------------------
    def triton_kernel(self, params, plan):
        p = params
        hk, grp, d, bh, bn = p['hk'], p['grp'], p['d'], p['bh'], p['bn']
        h, S, chunk, P, npg = plan['h'], p['splits'], plan['chunk'], p['page'], plan['pages']
        out_t = DTYPES[plan['out_dt']].triton
        kshape = self.cache_shape(p, plan)
        s0, s1, s2 = kshape[1] * kshape[2] * kshape[3], kshape[2] * kshape[3], kshape[3]
        if p['layout'] == 'contig':
            rows = f'bb * {s0} + t[:, None] * {s1}'
        elif p['gather'] == 'tile':
            rows = (f'tl.load(TAB + bb * {npg} + start // {P}) * {s0} + '
                    f'(start % {P} + tl.arange(0, {bn}))[:, None] * {s1}')
        else:
            rows = f'tl.load(TAB + bb * {npg} + t // {P})[:, None] * {s0} + (t % {P})[:, None] * {s1}'
        body = ['bs = tl.program_id(0)', 'bk = tl.program_id(1)', 'bb = tl.program_id(2)',
                f'r = tl.arange(0, {bh})', f'rd = tl.arange(0, {d})',
                f'q = tl.load(Q + bb * {h * d} + (bk * {grp} + r)[:, None] * {d} + rd[None, :], '
                f'mask=r[:, None] < {grp}, other=0.0)',
                f'lo = bs * {chunk}', f'hi = tl.minimum(tl.load(LENS + bb), lo + {chunk})',
                f"m_i = tl.full([{bh}], float('-inf'), tl.float32)", f'l_i = tl.zeros([{bh}], dtype=tl.float32)',
                f'acc = tl.zeros([{bh}, {d}], dtype=tl.float32)',
                f'for start in tl.range(lo, hi, {bn}, num_stages={p["stages"]}):',
                f'    t = start + tl.arange(0, {bn})',
                f'    off = {rows} + bk * {s2} + rd[None, :]',
                '    k = tl.load(KC + off)',
                '    s = tl.dot(q, tl.trans(k))',
                "    s = tl.where(t[None, :] < hi, s, float('-inf'))",
                '    m_new = tl.maximum(m_i, tl.max(s, 1))', '    alpha = tl.math.exp2(m_i - m_new)',
                '    pr = tl.math.exp2(s - m_new[:, None])', '    l_i = l_i * alpha + tl.sum(pr, 1)',
                '    v = tl.load(VC + off)', '    acc = acc * alpha[:, None] + tl.dot(pr.to(v.dtype), v)',
                '    m_i = m_new',
                f'hd = bb * {h} + bk * {grp} + r',
                f'tl.store(ACC + (hd * {S} + bs)[:, None] * {d} + rd[None, :], acc, mask=r[:, None] < {grp})',
                f'tl.store(L + hd * {S} + bs, l_i, mask=r < {grp})',
                f'tl.store(M + hd * {S} + bs, m_i, mask=r < {grp})']
        if p['combine'] == 'twopass':
            comb = ['hh = tl.program_id(0)', 'bb = tl.program_id(1)', f'rs = tl.arange(0, {S})',
                    f'rd = tl.arange(0, {d})', f'base = bb * {h} + hh',
                    f'mm = tl.load(M + base * {S} + rs)', 'mx = tl.max(mm, 0)', 'w = tl.math.exp2(mm - mx)',
                    f'den = tl.sum(w * tl.load(L + base * {S} + rs), 0)',
                    f'a = tl.load(ACC + (base * {S} + rs)[:, None] * {d} + rd[None, :])',
                    'o = tl.sum(w[:, None] * a, 0)']
        else:
            comb = ['hh = tl.program_id(0)', 'bb = tl.program_id(1)', f'rd = tl.arange(0, {d})',
                    f'base = bb * {h} + hh', f'mx = tl.load(M + base * {S})', f'den = tl.load(L + base * {S})',
                    f'o = tl.load(ACC + base * {S * d} + rd)',
                    f'for s in tl.static_range(1, {S}):', f'    ms = tl.load(M + base * {S} + s)',
                    '    nx = tl.maximum(mx, ms)', '    sc = tl.math.exp2(mx - nx)', '    w = tl.math.exp2(ms - nx)',
                    f'    den = den * sc + tl.load(L + base * {S} + s) * w',
                    f'    o = o * sc + tl.load(ACC + (base * {S} + s) * {d} + rd) * w', '    mx = nx']
        comb.append(f'tl.store(O + base * {d} + rd, tl.div_rn(o, den).to({out_t}))')
        return '\n'.join(['@triton.jit', 'def split_kernel(Q, KC, VC, TAB, LENS, ACC, L, M):']
                         + ['    ' + line for line in body]
                         + ['', '', '@triton.jit', 'def combine_kernel(ACC, L, M, O):']
                         + ['    ' + line for line in comb]
                         + ['', '', 'def launch(Q, Kc, Vc, Tab, Lens, Acc, L, M, out, options):',
                            f'    split_kernel[({S}, {hk}, {p["b"]})](Q, Kc, Vc, Tab, Lens, Acc, L, M, **options)',
                            f'    combine_kernel[({h}, {p["b"]})](Acc, L, M, out)'])


CACHE = '''def cache(k, v, seed):
    """The KV cache as the kernel reads it, and the block table: contiguous
    (b, padded, hk, d), or pages of P tokens in a pool (identity or shuffled
    page order; the last page is a spare nobody references)."""
    import random
    import torch
    P = PLAN
    if P['layout'] == 'contig':
        return k, v, [[0] * P['pages'] for _ in range(P['b'])]
    count = P['b'] * P['pages']
    order = list(range(count))
    if P['table'] == 'perm':
        random.Random(seed * 7919 + 17).shuffle(order)
    page = P['page']
    shape = (count + 1, page, P['hk'], P['d'])
    kc = torch.full(shape, 3.0, dtype=torch.float64)
    vc = torch.full(shape, -3.0, dtype=torch.float64)
    table = []
    for b in range(P['b']):
        row = []
        for j in range(P['pages']):
            slot = order[b * P['pages'] + j]
            lo, hi = j * page, min((j + 1) * page, P['padded'])
            kc[slot, :hi - lo] = k[b, lo:hi]
            vc[slot, :hi - lo] = v[b, lo:hi]
            row.append(slot)
        table.append(row)
    return kc, vc, table'''


REFERENCE = '''def reference(q, k, v):
    """Exact decoding attention of each (sequence, head) over its first
    lens[b] tokens: exact scores, softmax numerator and denominator in
    float64, the quotient rounded once to float32, then to the output dtype."""
    import torch
    from fractions import Fraction
    P = PLAN
    out = torch.empty(P['b'], P['h'], P['d'], dtype=torch.float64)
    for b in range(P['b']):
        n = P['lens'][b]
        for hh in range(P['h']):
            kv = hh // P['grp']
            s = k[b, :n, kv] @ q[b, hh]
            p = torch.exp2(s - s.max())
            acc = p @ v[b, :n, kv]
            denominator = Fraction(p.sum().item())
            for j in range(P['d']):
                value = _slice_fround(Fraction(acc[j].item()) / denominator, 'f32')
                out[b, hh, j] = value if P['out_dt'] == 'f32' else _slice_fround(value, P['out_dt'])
    return out'''
