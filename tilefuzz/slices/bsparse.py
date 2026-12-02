"""Block-sparse tiles skipped at run time (TileLang, Triton).

TileLang's examples/blocksparse_gemm and blocksparse_attention (and
deepseek_nsa, minference, seer_attention, the sparse GQA decoders) decide
per tile at run time whether to compute it: a block mask read inside the
pipelined K loop guards the tile's copies and GEMM (`if Mask[by, bx, k]:`),
or a per-tile list of selected block indices and its length drive a loop
whose trip count and tile addresses come from memory. No other slice puts a
data-dependent branch around the copies and GEMMs of a software-pipelined
loop, or loads a tile from an address read in the same loop.

A program is a GEMM (mask over output tile x K block) or an attention
forward (mask over query block x key block, optionally causal). Knobs: the
mask's form (`mask`: a bool/int8/int32 tensor tested in the loop, staged
into a fragment or shared buffer first or read from global memory; `index`:
selected block indices with a count, in ascending, descending or shuffled
order), its density pattern, tiles, dtypes, loop form and stages, and the
epilogue.

The oracle is exact: GEMM inputs are small integers; attention follows the
attention slice (sparse ternary Q/K, integer V, one correctly rounded
division). Attention always selects key block 0, and a causal program walks
its blocks in ascending order: every row then meets a finite score in its
first computed block (as the examples assume), so the online softmax never
rescales from -inf to -inf.
"""
from .base import GUARD, HIP_TARGETS, IMPORTS, Slice, launch_options, pair_variants
from .dtypes import DTYPES
from .gemm import mma_k_min, warp_partition

DENSITY = {'half': 0.5, 'sparse': 0.2, 'dense': 0.85, 'full': 1.0, 'empty_rows': 0.5}
EXACT = {'f32': 2 ** 24, 'f16': 2048, 'bf16': 256}


class BsparseSlice(Slice):
    name = 'bsparse'
    backends = ('tilelang', 'triton')
    SIMPLEST = {'kind': 'gemm', 'mode': 'mask', 'stage': 'global', 'mdt': 'int8', 'order': 'asc', 'density': 'full'}

    def space(self, backend):
        space = {'kind': ('gemm', 'attn'), 'mode': ('mask', 'index'), 'mdt': ('int8', 'bool', 'int32'),
                 'order': ('asc', 'desc', 'shuffle'), 'density': tuple(DENSITY),
                 'dt': ('f16', 'bf16'), 'out_dt': ('f32', 'f16', 'bf16'),
                 'mb': (2, 1, 3), 'nb': (2, 1), 'kb': (4, 2, 7, 1),
                 'bm': (64, 32, 16, 128), 'bn': (64, 32, 16), 'bk': (32, 16, 64),
                 'd': (32, 16, 64), 'causal': (0, 1), 'nnz': (1, 2, 4), 'stages': (2, 0, 1, 3),
                 'pair': (0, 1)}
        if backend == 'tilelang':
            space.update(stage=('global', 'fragment', 'shared'), loop=('pipelined', 'serial'),
                         epi=('copy', 'shared', 'par'), div=('ieee', 'plain'),
                         threads=(128, 64, 256, 32), threads2=(128, 64, 256, 32))
        else:
            space.update(warps=(4, 1, 2, 8), warps2=(4, 1, 2, 8))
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
        p = params
        if p['mode'] == 'index':
            p['mdt'] = 'int32'
            if backend == 'tilelang':
                p['stage'] = 'global'
        else:
            p['order'] = 'asc'
        if p['kind'] == 'gemm':
            p['causal'], p['nnz'], p['d'] = 0, 1, 16
            p['bk'] = max(p['bk'], mma_k_min(p['dt']), 16)
            if p['kb'] * p['bk'] * 4 > EXACT[p['out_dt']]:  # |values| <= 2: |partial sums| <= 4k
                p['out_dt'] = 'f32'
        else:
            p['nb'], p['bk'] = 1, 16
            p['density'] = 'half' if p['density'] == 'empty_rows' else p['density']  # block 0 is always on
            if p['causal']:
                p['order'] = 'asc'
            if backend == 'tilelang':
                p['epi'] = 'par'
        hip = p['cfg_target'] in HIP_TARGETS
        if backend == 'tilelang':
            if hip:
                p['div'] = 'plain'  # T.ieee_fdiv has no HIP lowering (TileLang#17)
            if p['kind'] == 'gemm':
                p['div'] = 'ieee'
            if p['loop'] == 'serial':
                p['stages'] = 0
            width = 64 if hip else 32
            bm, bn = p['bm'], p['bn']
            policy = 'FullRow' if p['kind'] == 'attn' else 'Square'

            def partitioned(threads):
                if threads < width:
                    return False
                if p['kind'] == 'attn':
                    return (warp_partition(bm, bn, threads // width, 'FullRow')
                            and warp_partition(bm, p['d'], threads // width, 'FullRow'))
                n = bn // 2 if hip else bn
                return warp_partition(bm, n, threads // width, policy) and (not hip or bn % 16 == 0)
            if not any(partitioned(t) for t in (32, 64, 128, 256)):
                p['bm'], p['bn'] = 64, 64
            for knob in ('threads', 'threads2'):
                if not partitioned(p[knob]):
                    p[knob] = next((t for t in (128, 64, 256, 32) if partitioned(t)), width)
        size = DTYPES[p['dt']].bits // 8
        if p['kind'] == 'gemm':
            per_stage = (p['bm'] + p['bn']) * p['bk'] * size
        else:
            per_stage = 2 * p['bn'] * p['d'] * size + p['bm'] * p['d'] * size
        while p['stages'] > 1 and per_stage * p['stages'] > 96 * 1024:
            p['stages'] -= 1
        pair_variants(p, backend)
        if p['kind'] == 'gemm':
            shape = (p['mb'], p['nb'], p['kb'])
        else:
            shape = (p['mb'], p['kb'])
        return {'backend': backend, 'in_dt': p['dt'], 'out_dt': p['out_dt'], 'mshape': shape,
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

    def dims(self, params):
        p = params
        if p['kind'] == 'gemm':
            return {'m': p['mb'] * p['bm'], 'n': p['nb'] * p['bn'], 'k': p['kb'] * p['bk']}
        return {'sq': p['mb'] * p['bm'], 'sk': p['kb'] * p['bn'], 'd': p['d']}

    def plan_data(self, params, plan):
        p = params
        return {'kind': p['kind'], 'mode': p['mode'], 'order': p['order'], 'density': DENSITY[p['density']],
                'empty_rows': p['density'] == 'empty_rows', 'causal': p['causal'], 'mshape': plan['mshape'],
                'bm': p['bm'], 'bn': p['bn'], 'bk': p['bk'], 'out_dt': plan['out_dt'], **self.dims(p)}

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
        p = params
        in_torch, out_torch = DTYPES[p['dt']].torch, DTYPES[plan['out_dt']].torch
        mtorch = {'int8': 'int8', 'bool': 'bool', 'int32': 'int32'}[p['mdt']]
        if p['kind'] == 'gemm':
            inputs = ["    a = _slice_values((P['m'], P['k']), -2, 2, 0, seed, 1)",
                      "    b = _slice_values((P['k'], P['n']), -2, 2, 0, seed, 2)",
                      "    print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
                      '    expected = reference_gemm(a, b, mask)',
                      f'    X, Y = _slice_storage(a, {in_torch!r}), _slice_storage(b, {in_torch!r})',
                      '    Z = Y']
            shape = "(P['m'], P['n'])"
        else:
            inputs = [f"    q = _slice_sparse((P['sq'], P['d']), {p['nnz']}, seed, 1)",
                      f"    k = _slice_sparse((P['sk'], P['d']), {p['nnz']}, seed, 2)",
                      "    v = _slice_values((P['sk'], P['d']), -4, 4, 0, seed, 3)",
                      "    print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
                      '    expected = reference_attn(q, k, v, mask)',
                      f'    X, Y, Z = (_slice_storage(t, {in_torch!r}) for t in (q, k, v))']
            shape = "(P['sq'], P['d'])"
        lines = [
            'import sys', 'import torch', IMPORTS[backend], '', SOURCES, '',
            f'PLAN = {self.plan_data(params, plan)!r}', '', self.kernel_source(params, plan, backend), '',
            MASKS, '', REFERENCE, '',
            'def main():',
            f'    seed = {seed!r}',
            f"    compile_only = _slice_target({p.get('cfg_target', 'native')!r}, {backend!r}, "
            f"{p.get('cfg_amd', 'none')!r})",
            '    P = PLAN',
            '    mask, idx, cnt = masks(seed)',
        ] + inputs + [
            f"    Mask = torch.tensor(mask, dtype=torch.{mtorch}, device='cuda')",
            "    Idx = torch.tensor(idx, dtype=torch.int32, device='cuda')",
            "    Cnt = torch.tensor(cnt, dtype=torch.int32, device='cuda')",
            f'    for label, options in {self.variants(params, backend)!r}:',
            '        previous = None',
            '        for run in range(2):',
            f'            storage, out = _slice_output({shape}, {out_torch!r}, {GUARD})',
            "            print(f'TILESMITH_STAGE=execute:{label}:{run}', file=sys.stderr, flush=True)",
            '            try:',
            '                launch(X, Y, Z, Mask, Idx, Cnt, out, options)',
            '                torch.cuda.synchronize()',
            '            except Exception as exc:',
            '                _slice_reject(exc)',
            '                raise',
            '            if compile_only:',
            '                break',
            f'            guard = torch.cat([storage[:{GUARD}].float(), storage[-{GUARD}:].float()])',
            '            if not bool((guard == 7).all()):',
            "                raise RuntimeError(f'WRONG RESULT: output canary modified by slice=bsparse variant={label}')",
            '            if previous is not None and not torch.equal(_slice_bits(previous), _slice_bits(out)):',
            "                raise RuntimeError(f'WRONG RESULT: repeat determinism of slice=bsparse variant={label}')",
            "            _slice_compare(out, expected, f'slice=bsparse variant={label}')",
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

    # ---- TileLang -------------------------------------------------------------
    def tilelang_kernel(self, params, plan):
        p = params
        dims = self.dims(p)
        dt, out_t = DTYPES[p['dt']].tilelang, DTYPES[plan['out_dt']].tilelang
        mdt = p['mdt']
        mshape = plan['mshape']
        nk = mshape[-1]
        tile = '[by, bx' if p['kind'] == 'gemm' else '[bx'
        lines = []
        if p['mode'] == 'mask':
            if p['stage'] == 'global':
                test = f'Mask{tile}, k]'
            else:
                alloc = 'T.alloc_fragment' if p['stage'] == 'fragment' else 'T.alloc_shared'
                lines += [f'mk = {alloc}(({nk},), "{mdt}")', f'T.copy(Mask{tile}, :], mk)']
                test = 'mk[k]'
            cond = test if mdt == 'bool' else f'{test} != 0'
            count = str(nk)
            head = [f'if {cond}:']
            blk = 'k'
        else:
            lines.append('kk = T.alloc_var(dtype="int32")')
            count = f'Cnt{tile}]'
            head = [f'kk = Idx{tile}, k]']
            blk = 'kk'
        ind = '        ' if p['mode'] == 'mask' else '    '
        loop = (f'T.Pipelined({count}, num_stages={p["stages"]})' if p['loop'] == 'pipelined'
                else f'T.serial({count})')
        if p['kind'] == 'gemm':
            m, n, k = dims['m'], dims['n'], dims['k']
            bm, bn, bk = p['bm'], p['bn'], p['bk']
            pre = [f'As = T.alloc_shared(({bm}, {bk}), "{dt}")', f'Bs = T.alloc_shared(({bk}, {bn}), "{dt}")',
                   f'Cl = T.alloc_fragment(({bm}, {bn}), "float32")']
            body = [f'T.copy(A[by * {bm}:(by + 1) * {bm}, {blk} * {bk}:({blk} + 1) * {bk}], As)',
                    f'T.copy(B[{blk} * {bk}:({blk} + 1) * {bk}, bx * {bn}:(bx + 1) * {bn}], Bs)',
                    'T.gemm(As, Bs, Cl)']
            lines = pre + lines + ['T.clear(Cl)', f'for k in {loop}:'] + ['    ' + h for h in head] + [
                ind + line for line in body]
            if p['epi'] == 'copy':
                lines.append(f'T.copy(Cl, O[by * {bm}:(by + 1) * {bm}, bx * {bn}:(bx + 1) * {bn}])')
            elif p['epi'] == 'shared':
                lines += [f'Cs = T.alloc_shared(({bm}, {bn}), "{out_t}")', 'T.copy(Cl, Cs)',
                          f'T.copy(Cs, O[by * {bm}:(by + 1) * {bm}, bx * {bn}:(bx + 1) * {bn}])']
            else:
                lines += [f'for i, j in T.Parallel({bm}, {bn}):',
                          f'    O[by * {bm} + i, bx * {bn} + j] = T.cast(Cl[i, j], "{out_t}")']
            signature = (f'A: T.Tensor(({m}, {k}), "{dt}"), B: T.Tensor(({k}, {n}), "{dt}"), '
                         f'Z: T.Tensor(({k}, {n}), "{dt}"), ')
            grid = f'T.ceildiv({n}, {bn}), T.ceildiv({m}, {bm})'
            names = '(bx, by)'
            out_shape = (m, n)
        else:
            sq, sk, d = dims['sq'], dims['sk'], dims['d']
            bm, bn = p['bm'], p['bn']
            policy = 'T.GemmWarpPolicy.FullRow'
            quotient = 'T.ieee_fdiv(acc[i, j], l[i], "rn")' if p['div'] == 'ieee' else '(acc[i, j] / l[i])'
            cond = f'{blk} * {bn} + j <= bx * {bm} + i' if p['causal'] else None
            pre = [f'Qs = T.alloc_shared(({bm}, {d}), "{dt}")', f'Ks = T.alloc_shared(({bn}, {d}), "{dt}")',
                   f'Vs = T.alloc_shared(({bn}, {d}), "{dt}")', f'S = T.alloc_fragment(({bm}, {bn}), "float32")',
                   f'Pf = T.alloc_fragment(({bm}, {bn}), "{dt}")', f'acc = T.alloc_fragment(({bm}, {d}), "float32")',
                   f'm = T.alloc_fragment(({bm},), "float32")', f'm_prev = T.alloc_fragment(({bm},), "float32")',
                   f'alpha = T.alloc_fragment(({bm},), "float32")', f'ssum = T.alloc_fragment(({bm},), "float32")',
                   f'l = T.alloc_fragment(({bm},), "float32")']
            body = [f'T.copy(K[{blk} * {bn}:({blk} + 1) * {bn}, :], Ks)', 'T.clear(S)',
                    f'T.gemm(Qs, Ks, S, transpose_B=True, policy={policy})']
            if cond:
                body += [f'for i, j in T.Parallel({bm}, {bn}):',
                         f'    S[i, j] = T.if_then_else({cond}, S[i, j], -T.infinity("float32"))']
            body += ['T.copy(m, m_prev)', 'T.reduce_max(S, m, dim=1, clear=False)',
                     f'for i in T.Parallel({bm}):', '    alpha[i] = T.exp2(m_prev[i] - m[i])',
                     f'for i, j in T.Parallel({bm}, {bn}):', '    S[i, j] = T.exp2(S[i, j] - m[i])',
                     'T.reduce_sum(S, ssum, dim=1)', f'for i in T.Parallel({bm}):',
                     '    l[i] = l[i] * alpha[i] + ssum[i]', 'T.copy(S, Pf)',
                     f'for i, j in T.Parallel({bm}, {d}):', '    acc[i, j] = acc[i, j] * alpha[i]',
                     f'T.copy(V[{blk} * {bn}:({blk} + 1) * {bn}, :], Vs)', f'T.gemm(Pf, Vs, acc, policy={policy})']
            lines = pre + lines + [f'T.copy(Q[bx * {bm}:(bx + 1) * {bm}, :], Qs)', 'T.fill(acc, 0)', 'T.fill(l, 0)',
                                   'T.fill(m, -T.infinity("float32"))', f'for k in {loop}:'] + [
                '    ' + h for h in head] + [ind + line for line in body] + [
                f'for i, j in T.Parallel({bm}, {d}):', f'    O[bx * {bm} + i, j] = T.cast({quotient}, "{out_t}")']
            signature = (f'Q: T.Tensor(({sq}, {d}), "{dt}"), K: T.Tensor(({sk}, {d}), "{dt}"), '
                         f'V: T.Tensor(({sk}, {d}), "{dt}"), ')
            grid = f'T.ceildiv({sq}, {bm})'
            names = 'bx'
            out_shape = (sq, d)
        signature += (f'Mask: T.Tensor({mshape}, "{mdt}"), Idx: T.Tensor({mshape}, "int32"), '
                      f'Cnt: T.Tensor({mshape[:-1]}, "int32"), O: T.Tensor({out_shape}, "{out_t}")')
        inner = '\n'.join('                ' + line for line in lines)
        return f'''def build(threads, configs):
    @tilelang.jit(pass_configs=configs)
    def kern():
        @T.prim_func
        def main({signature}):
            with T.Kernel({grid}, threads=threads) as {names}:
{inner}
        return main
    return kern()


_KERNELS = {{}}


def launch(X, Y, Z, Mask, Idx, Cnt, out, options):
    key = (options['threads'], repr(sorted(options.get('pass_configs', {{}}).items())))
    if key not in _KERNELS:
        _KERNELS[key] = build(options['threads'], options.get('pass_configs'))
    _KERNELS[key](X, Y, Z, Mask, Idx, Cnt, out)'''

    # ---- Triton ---------------------------------------------------------------
    def triton_kernel(self, params, plan):
        p = params
        dims = self.dims(p)
        out_t = DTYPES[plan['out_dt']].triton
        nk = plan['mshape'][-1]
        if p['kind'] == 'gemm':
            m, n, k = dims['m'], dims['n'], dims['k']
            bm, bn, bk = p['bm'], p['bn'], p['bk']
            row = f'(pm * {p["nb"]} + pn)'
            head = ['pm = tl.program_id(1)', 'pn = tl.program_id(0)', f'rm = pm * {bm} + tl.arange(0, {bm})',
                    f'rn = pn * {bn} + tl.arange(0, {bn})', f'acc = tl.zeros(({bm}, {bn}), dtype=tl.float32)']
            body = [f'rk = blk * {bk} + tl.arange(0, {bk})',
                    f'a = tl.load(X + rm[:, None] * {k} + rk[None, :])',
                    f'b = tl.load(Y + rk[:, None] * {n} + rn[None, :])', 'acc += tl.dot(a, b)']
            tail = [f'tl.store(O + rm[:, None] * {n} + rn[None, :], acc.to({out_t}))']
            grid = f'({p["nb"]}, {p["mb"]})'
        else:
            sq, sk, d = dims['sq'], dims['sk'], dims['d']
            bm, bn = p['bm'], p['bn']
            row = 'pm'
            head = ['pm = tl.program_id(0)', f'rm = pm * {bm} + tl.arange(0, {bm})', f'rd = tl.arange(0, {d})',
                    f'q = tl.load(X + rm[:, None] * {d} + rd[None, :])',
                    f"m_i = tl.full([{bm}], float('-inf'), tl.float32)", f'l_i = tl.zeros([{bm}], dtype=tl.float32)',
                    f'acc = tl.zeros([{bm}, {d}], dtype=tl.float32)']
            body = [f'rn = blk * {bn} + tl.arange(0, {bn})',
                    f'kt = tl.load(Y + rn[:, None] * {d} + rd[None, :])', 's = tl.dot(q, tl.trans(kt))']
            if p['causal']:
                body.append("s = tl.where(rn[None, :] <= rm[:, None], s, float('-inf'))")
            body += ['m_new = tl.maximum(m_i, tl.max(s, 1))', 'alpha = tl.math.exp2(m_i - m_new)',
                     'pr = tl.math.exp2(s - m_new[:, None])', 'l_i = l_i * alpha + tl.sum(pr, 1)',
                     f'v = tl.load(Z + rn[:, None] * {d} + rd[None, :])',
                     'acc = acc * alpha[:, None] + tl.dot(pr.to(v.dtype), v)', 'm_i = m_new']
            tail = [f'tl.store(O + rm[:, None] * {d} + rd[None, :], tl.div_rn(acc, l_i[:, None]).to({out_t}))']
            grid = f'({p["mb"]},)'
        if p['mode'] == 'mask':
            loop = [f'for kb in tl.range(0, {nk}, num_stages={p["stages"]}):',
                    f'    if tl.load(MASK + {row} * {nk} + kb) != 0:', '        blk = kb']
        else:
            loop = [f'for kb in tl.range(0, tl.load(CNT + {row}), num_stages={p["stages"]}):',
                    f'    blk = tl.load(IDX + {row} * {nk} + kb)']
        ind = '        ' if p['mode'] == 'mask' else '    '
        lines = head + loop + [ind + line for line in body] + tail
        return '\n'.join(['@triton.jit', 'def kernel(X, Y, Z, MASK, IDX, CNT, O):']
                         + ['    ' + line for line in lines]
                         + ['', '', 'def launch(X, Y, Z, Mask, Idx, Cnt, out, options):',
                            '    if Mask.dtype == torch.bool:',
                            '        Mask = Mask.view(torch.int8)',
                            f'    kernel[{grid}](X, Y, Z, Mask, Idx, Cnt, out, **options)'])


MASKS = '''def masks(seed):
    """The block mask, and per tile its selected block indices (padded with
    -1) and their count. Attention always selects key block 0 (every row
    then has a finite score in its first block)."""
    import random
    P = PLAN
    rng = random.Random(seed * 104729 + 7)
    *rows, nk = P['mshape']
    tiles = 1
    for r in rows:
        tiles *= r
    flat = []
    for t in range(tiles):
        empty = P['empty_rows'] and t % 2 == 1
        bits = [0 if empty else int(rng.random() < P['density']) for _ in range(nk)]
        if P['kind'] == 'attn':
            bits[0] = 1
        flat.append(bits)
    idx, cnt = [], []
    for bits in flat:
        chosen = [j for j, bit in enumerate(bits) if bit]
        if P['order'] == 'desc':
            chosen.reverse()
        elif P['order'] == 'shuffle':
            rng.shuffle(chosen)
        cnt.append(len(chosen))
        idx.append(chosen + [-1] * (nk - len(chosen)))

    def shape(values):
        if len(rows) == 2:
            return [values[i * rows[1]:(i + 1) * rows[1]] for i in range(rows[0])]
        return values
    return shape(flat), shape(idx), shape(cnt)'''


REFERENCE = '''def reference_gemm(a, b, mask):
    """Exact block-sparse product: output tile (i, j) sums the K blocks its
    mask selects."""
    import torch
    P = PLAN
    bm, bn, bk = P['bm'], P['bn'], P['bk']
    out = torch.zeros(P['m'], P['n'], dtype=torch.float64)
    for i in range(P['mshape'][0]):
        for j in range(P['mshape'][1]):
            for k in range(P['mshape'][2]):
                if mask[i][j][k]:
                    out[i * bm:(i + 1) * bm, j * bn:(j + 1) * bn] += (
                        a[i * bm:(i + 1) * bm, k * bk:(k + 1) * bk] @ b[k * bk:(k + 1) * bk, j * bn:(j + 1) * bn])
    return out


def reference_attn(q, k, v, mask):
    """Exact attention over the selected key blocks (and the causal limit):
    exact scores, numerator and denominator, one rounding to float32, then
    to the output dtype."""
    import torch
    from fractions import Fraction
    P = PLAN
    bm, bn = P['bm'], P['bn']
    out = torch.empty(P['sq'], P['d'], dtype=torch.float64)
    for i in range(P['sq']):
        keys = [j for j in range(P['sk']) if mask[i // bm][j // bn] and (not P['causal'] or j <= i)]
        s = k[keys] @ q[i]
        p = torch.exp2(s - s.max())
        acc = p @ v[keys]
        denominator = Fraction(p.sum().item())
        for c in range(P['d']):
            value = _slice_fround(Fraction(acc[c].item()) / denominator, 'f32')
            out[i, c] = value if P['out_dt'] == 'f32' else _slice_fround(value, P['out_dt'])
    return out'''
