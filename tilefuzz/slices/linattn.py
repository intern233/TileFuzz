"""Chunked causal linear attention (TileLang, Triton, cuTile).

TileLang's examples/linear_attention (and the chunked kernels of
flash-linear-attention, retention and Mamba-2 style models) split the
sequence into chunks of bc tokens. Within a chunk the output is the masked
quadratic form (Q K^T, lower triangle) V; across chunks a running state
S = sum K^T V (dk x dv) carries the history, and every chunk adds Q S.
The state is a loop-carried float32 accumulator that one GEMM produces
(S += K^T V) and another consumes as an operand after a cast to the input
dtype (O += Q S), so the loop body reads a buffer the previous iteration
wrote; with software pipelining that is where multi-buffering and barrier
placement must be right. No other slice carries a GEMM result into the next
iteration's GEMM operand.

Forms:
  recurrent  one kernel per (value block, head, sequence) walks the chunks,
             updating the state after the chunk's outputs use it;
  twostage   kernel 1 stores each chunk's local state K_c^T V_c, kernel 2
             (one program per chunk) sums the states of the chunks before it
             in a loop whose trip count is the program's chunk index.

Knobs also choose the input layout (b, t, h, d) or (b, h, t, d), how K^T
reaches the state GEMM (transpose_A, or a transposed shared copy), where the
masked intra-chunk scores are staged for their GEMM (shared or fragment),
how the state is cast (T.copy or an elementwise loop), the order of the two
output GEMMs, the causal-mask spelling, and runtime sequence lengths (full
or ragged; tokens past a length hold garbage the outputs must never see).

The oracle is exact: Q and K rows are sparse ternary (scores are integers of
magnitude <= nnz), V is in {-1, 0, 1} and nothing is normalized, so the
state holds integers of magnitude <= the sequence length (<= 256, exact in
bfloat16 and float16) and outputs are integers. The reference rounds them
once to the output dtype; outputs past a sequence's length must keep the
canary value 7. Outputs are compared bit for bit.

cuTile loads whole tiles of the 4-D arrays (a chunk of one head) and
reshapes them to 2-D; K^T comes from ct.permute or from a load whose
`order` swaps the token and feature axes. The chunk loop runs ct.cdiv(n,
bc) trips from the loaded length or every chunk (later chunks only feed
rows past the length); the two-stage output kernel's prefix loop runs
ct.bid(0) trips. Outputs past a length are kept by a read-modify-write
of the output tile or dropped by a ct.scatter whose rows go out of bounds.
"""
from .base import CUTILE_OPT_LEVELS, GUARD, HIP_TARGETS, IMPORTS, Slice, launch_options, legalize_cutile_configs, \
    pair_variants
from .dtypes import DTYPES
from .gemm import warp_partition

# Sequence lengths for maximum length T (all >= 1).
LENS = {'full': lambda T, b: [T] * b,
        'ragged': lambda T, b: [T, max(1, T - 7), max(1, T // 3 + 1)][:b]}


def dims(params):
    """(lengths, padded length, chunks)."""
    T, bc = params['maxlen'], params['bc']
    padded = -(-T // bc) * bc
    return LENS[params['lens']](T, params['b']), padded, padded // bc


class LinattnSlice(Slice):
    name = 'linattn'
    backends = ('tilelang', 'triton', 'cutile')
    SIMPLEST = {'form': 'recurrent', 'layout': 'bthd', 'kt': 'transA', 'pstage': 'shared', 'scast': 'copy',
                'order': 'intra', 'mask': 'where', 'lens': 'full', 'b': 1, 'h': 1}

    def space(self, backend):
        space = {'dt': ('f16', 'bf16'), 'out_dt': ('f32', 'f16', 'bf16'),
                 'form': ('recurrent', 'twostage'), 'layout': ('bthd', 'bhtd'),
                 'b': (2, 1, 3), 'h': (2, 1, 4), 'dk': (32, 16, 64), 'dv': (32, 16, 64),
                 'maxlen': (128, 64, 256, 40, 100, 200), 'lens': tuple(LENS), 'bc': (32, 16, 64),
                 'bv': (32, 16, 64), 'nnz': (1, 2, 4), 'order': ('intra', 'inter'), 'mask': ('where', 'mul'),
                 'pair': (0, 1)}
        if backend == 'tilelang':
            space.update(kt=('transA', 'copyT'), pstage=('shared', 'fragment'), scast=('copy', 'loop'),
                         load=('copy', 'parallel'), loop=('pipelined', 'serial'), stages=(2, 1, 3),
                         threads=(128, 32, 64, 256), threads2=(128, 32, 64, 256))
        elif backend == 'cutile':
            space.update(kt=('permute', 'order'), acc=('plus', 'arg'), loop=('dyn', 'all'),
                         ostore=('rmw', 'scatter'), lat=(0, 2, 8), opt=CUTILE_OPT_LEVELS, opt2=CUTILE_OPT_LEVELS)
        else:
            space.update(kt=('trans', 'load'), acc=('plus', 'arg'), stages=(2, 1, 3),
                         warps=(4, 1, 2, 8), warps2=(4, 1, 2, 8))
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
        params['bv'] = min(params['bv'], params['dv'])
        if params['form'] == 'twostage':
            params['bv'] = params['dv']  # one program per chunk takes every value column
        size = DTYPES[params['dt']].bits // 8
        bc, dk, bv = params['bc'], params['dk'], params['bv']
        if backend == 'tilelang':
            if params['loop'] == 'serial':
                params['stages'] = 1
            while params['stages'] > 1 and ((2 * bc * dk + bc * bv) * params['stages'] + bc * bc + 2 * dk * bv) \
                    * size > 96 * 1024:
                params['stages'] -= 1
            hip = params['cfg_target'] in HIP_TARGETS
            width = 64 if hip else 32
            # scores kept in registers feed the next GEMM's A operand: both GEMMs split rows only (FullRow)
            row = 'FullRow' if params['pstage'] == 'fragment' else 'Square'
            # MFMA tiles columns in 16s where mma.sync tiles them in 8s (see compose)
            ncol = 2 if hip else 1
            shapes = [(bc, bc // ncol, row), (bc, bv // ncol, row), (dk, bv // ncol, 'Square')]

            def partitioned(threads):
                return threads >= width and all(warp_partition(m, n, threads // width, pol) for m, n, pol in shapes)
            for knob in ('threads', 'threads2'):
                if not partitioned(params[knob]):
                    params[knob] = next((t for t in (32, 64, 128, 256) if partitioned(t)), width)
        elif backend == 'cutile':
            legalize_cutile_configs(params)
        else:
            while params['stages'] > 1 and (2 * bc * dk + bc * bv) * size * params['stages'] > 64 * 1024:
                params['stages'] -= 1
        pair_variants(params, backend)
        lens, padded, chunks = dims(params)
        return {'backend': backend, 'in_dt': params['dt'], 'out_dt': params['out_dt'], 'lens': lens,
                'padded': padded, 'chunks': chunks, 'pre': [], 'post': [], 'semantics': 'floor'}

    def variants(self, params, backend):
        config = launch_options(params, backend)
        if backend == 'triton':
            first = (f"w{params['warps']}", {'num_warps': params['warps'], **config})
            second = (f"w{params['warps2']}", {'num_warps': params['warps2'], **config})
        elif backend == 'cutile':
            first = (f"o{params['opt']}", {'opt_level': params['opt'], **config})
            second = (f"o{params['opt2']}", {'opt_level': params['opt2'], **config})
        else:
            first = (f"t{params['threads']}", {'threads': params['threads'], **config})
            second = (f"t{params['threads2']}", {'threads': params['threads2'], **config})
        return [first] if not params['pair'] or first[0] == second[0] else [first, second]

    def plan_data(self, params, plan):
        return {'b': params['b'], 'h': params['h'], 'dk': params['dk'], 'dv': params['dv'], 'bc': params['bc'],
                'layout': params['layout'], 'out_dt': plan['out_dt'],
                **{key: plan[key] for key in ('lens', 'padded', 'chunks')}}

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
            INPUTS, '', REFERENCE, '',
            'def main():',
            f'    seed = {seed!r}',
            f"    compile_only = _slice_target({params.get('cfg_target', 'native')!r}, {backend!r}, "
            f"{params.get('cfg_amd', 'none')!r})",
            '    P = PLAN',
            f'    q, k, v = inputs({nnz}, seed)',
            "    print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
            '    expected = reference(q, k, v)',
            f'    Q, K, V = (_slice_storage(stored(t), {torch_dt!r}) for t in (q, k, v))',
            "    Lens = torch.tensor(P['lens'], dtype=torch.int32, device='cuda')",
            f'    for label, options in {self.variants(params, backend)!r}:',
            '        previous = None',
            '        for run in range(2):',
            "            H = torch.zeros((P['b'], P['h'], P['chunks'], P['dk'], P['dv']), dtype=torch.float32, "
            "device='cuda')",
            f"            storage, out = _slice_output((P['b'], P['padded'], P['h'], P['dv']), {out_torch!r}, "
            f"{GUARD})",
            "            print(f'TILESMITH_STAGE=execute:{label}:{run}', file=sys.stderr, flush=True)",
            '            try:',
            '                launch(Q, K, V, Lens, H, out, options)',
            '                torch.cuda.synchronize()',
            '            except Exception as exc:',
            '                _slice_reject(exc)',
            '                raise',
            '            if compile_only:',
            '                break',
            f'            guard = torch.cat([storage[:{GUARD}].float(), storage[-{GUARD}:].float()])',
            '            if not bool((guard == 7).all()):',
            "                raise RuntimeError(f'WRONG RESULT: output canary modified by slice=linattn variant={label}')",
            '            if previous is not None and not torch.equal(_slice_bits(previous), _slice_bits(out)):',
            "                raise RuntimeError(f'WRONG RESULT: repeat determinism of slice=linattn variant={label}')",
            "            _slice_compare(out, expected, f'slice=linattn variant={label}')",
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
        if backend == 'cutile':
            return self.cutile_kernel(params, plan)
        return self.tilelang_kernel(params, plan)

    def input_shape(self, params, plan, d):
        if params['layout'] == 'bthd':
            return (params['b'], plan['padded'], params['h'], d)
        return (params['b'], params['h'], plan['padded'], d)

    # ---- TileLang -------------------------------------------------------------
    def tilelang_kernel(self, params, plan):
        p = params
        b, h, dk, dv, bc, bv = p['b'], p['h'], p['dk'], p['dv'], p['bc'], p['bv']
        Tp, C = plan['padded'], plan['chunks']
        dt, out_t = DTYPES[p['dt']].tilelang, DTYPES[plan['out_dt']].tilelang
        qshape, vshape = self.input_shape(p, plan, dk), self.input_shape(p, plan, dv)
        oshape = (b, Tp, h, dv)

        def rows(t0, extent):
            return (f'bb, {t0}:{t0} + {extent}, hh' if p['layout'] == 'bthd' else f'bb, hh, {t0}:{t0} + {extent}')

        def elem(t, c):
            return f'bb, {t}, hh, {c}' if p['layout'] == 'bthd' else f'bb, hh, {t}, {c}'

        policy = ', policy=T.GemmWarpPolicy.FullRow' if p['pstage'] == 'fragment' else ''
        t0 = f'c * {bc}'  # inline: an alloc_var reassigned in a pipelined loop is TileLang42

        def load(src, dst, extent, col0, width):
            if p['load'] == 'copy':
                return [f'T.copy({src}[{rows(t0, extent)}, {col0}:{col0} + {width}], {dst})']
            return [f'for i, e in T.Parallel({extent}, {width}):',
                    f'    {dst}[i, e] = {src}[{elem(f"{t0} + i", f"{col0} + e")}]']

        def masked():
            if p['mask'] == 'where':
                return [f'for i, j in T.Parallel({bc}, {bc}):',
                        '    Af[i, j] = T.if_then_else(j <= i, Af[i, j], T.float32(0))']
            return [f'for i, j in T.Parallel({bc}, {bc}):', '    Af[i, j] = Af[i, j] * T.cast(j <= i, "float32")']

        def stage_scores():
            return ['T.copy(Af, Ab)']

        def cast_state(src, dst):
            if p['scast'] == 'copy':
                return [f'T.copy({src}, {dst})']
            return [f'for i, j in T.Parallel({dk}, {bv}):', f'    {dst}[i, j] = T.cast({src}[i, j], "{dt}")']

        def update(dst):
            if p['kt'] == 'transA':
                return [f'T.gemm(Ks, Vs, {dst}, transpose_A=True)']
            return [f'for i, j in T.Parallel({dk}, {bc}):', '    Kt[i, j] = Ks[j, i]', f'T.gemm(Kt, Vs, {dst})']

        def outputs(col0):
            intra = [f'T.gemm(Ab, Vs, Of{policy})']
            inter = [f'T.gemm(Qs, Ss, Of{policy})']
            first, second = (intra, inter) if p['order'] == 'intra' else (inter, intra)
            return (['T.clear(Of)'] + first + second
                    + [f'for i, j in T.Parallel({bc}, {bv}):',
                       f'    if {t0} + i < n:',
                       f'        O[bb, {t0} + i, hh, {col0} + j] = T.cast(Of[i, j], "{out_t}")'])
        ab = (f'Ab = T.alloc_shared(({bc}, {bc}), "{dt}")' if p['pstage'] == 'shared'
              else f'Ab = T.alloc_fragment(({bc}, {bc}), "{dt}")')
        kt = [f'Kt = T.alloc_shared(({dk}, {bc}), "{dt}")'] if p['kt'] == 'copyT' else []
        state = ([f'Ks = T.alloc_shared(({bc}, {dk}), "{dt}")', f'Vs = T.alloc_shared(({bc}, {bv}), "{dt}")',
                  f'Sf = T.alloc_fragment(({dk}, {bv}), "float32")', 'n = T.alloc_var(dtype="int32")'] + kt)
        common = state + [f'Qs = T.alloc_shared(({bc}, {dk}), "{dt}")',
                          f'Af = T.alloc_fragment(({bc}, {bc}), "float32")', ab,
                          f'Of = T.alloc_fragment(({bc}, {bv}), "float32")', f'Ss = T.alloc_shared(({dk}, {bv}), "{dt}")']
        intra = ['T.clear(Af)', f'T.gemm(Qs, Ks, Af, transpose_B=True{policy})'] + masked() + stage_scores()
        nvb = dv // bv
        if p['form'] == 'recurrent':
            blocks = f'T.ceildiv(n, {bc})'
            loop = (f'T.Pipelined({blocks}, num_stages={p["stages"]})' if p['loop'] == 'pipelined'
                    else f'T.serial({blocks})')
            body = (load('Q', 'Qs', bc, 0, dk) + load('K', 'Ks', bc, 0, dk)
                    + load('V', 'Vs', bc, 'bv0', bv) + intra + cast_state('Sf', 'Ss') + outputs('bv0') + update('Sf'))
            lines = common + ['n = Lens[bb]', 'T.clear(Sf)', f'for c in {loop}:'] + ['    ' + x for x in body]
            kernel = '\n'.join('                ' + line for line in [f'bv0 = bx * {bv}'] + lines)
            return f'''def build(threads, configs):
    @tilelang.jit(pass_configs=configs)
    def kern():
        @T.prim_func
        def main(Q: T.Tensor({qshape}, "{dt}"), K: T.Tensor({qshape}, "{dt}"), V: T.Tensor({vshape}, "{dt}"),
                 Lens: T.Tensor(({b},), "int32"), O: T.Tensor({oshape}, "{out_t}")):
            with T.Kernel({nvb}, {h}, {b}, threads=threads) as (bx, hh, bb):
{kernel}
        return main
    return kern()


_KERNELS = {{}}


def launch(Q, K, V, Lens, H, out, options):
    key = (options['threads'], repr(sorted(options.get('pass_configs', {{}}).items())))
    if key not in _KERNELS:
        _KERNELS[key] = build(options['threads'], options.get('pass_configs'))
    _KERNELS[key](Q, K, V, Lens, out)'''
        # twostage: chunk states, then per-chunk outputs over the prefix of states
        stage1 = (state + ['n = Lens[bb]', f'if {t0} < n:']
                  + ['    ' + x for x in load('K', 'Ks', bc, 0, dk) + load('V', 'Vs', bc, 0, dv)
                     + ['T.clear(Sf)'] + update('Sf') + ['T.copy(Sf, H[bb, hh, c, :, :])']])
        blocks = 'c'
        loop = (f'T.Pipelined({blocks}, num_stages={p["stages"]})' if p['loop'] == 'pipelined'
                else f'T.serial({blocks})')
        stage2 = ([x for x in common if not x.startswith('Kt ')] + [f'Hs = T.alloc_shared(({dk}, {dv}), "float32")', 'n = Lens[bb]', f'if {t0} < n:']
                  + ['    ' + x for x in ['T.clear(Sf)', f'for cc in {loop}:', '    T.copy(H[bb, hh, cc, :, :], Hs)',
                                          f'    for i, j in T.Parallel({dk}, {dv}):', '        Sf[i, j] = Sf[i, j] + Hs[i, j]']
                     + load('Q', 'Qs', bc, 0, dk) + load('K', 'Ks', bc, 0, dk) + load('V', 'Vs', bc, 0, dv)
                     + intra + cast_state('Sf', 'Ss') + outputs(0)])
        k1 = '\n'.join('                ' + line for line in stage1)
        k2 = '\n'.join('                ' + line for line in stage2)
        hshape = (b, h, C, dk, dv)
        return f'''def build(threads, configs):
    @tilelang.jit(pass_configs=configs)
    def states_kern():
        @T.prim_func
        def states(K: T.Tensor({qshape}, "{dt}"), V: T.Tensor({vshape}, "{dt}"), Lens: T.Tensor(({b},), "int32"),
                   H: T.Tensor({hshape}, "float32")):
            with T.Kernel({C}, {h}, {b}, threads=threads) as (c, hh, bb):
{k1}
        return states

    @tilelang.jit(pass_configs=configs)
    def outputs_kern():
        @T.prim_func
        def outputs(Q: T.Tensor({qshape}, "{dt}"), K: T.Tensor({qshape}, "{dt}"), V: T.Tensor({vshape}, "{dt}"),
                    Lens: T.Tensor(({b},), "int32"), H: T.Tensor({hshape}, "float32"),
                    O: T.Tensor({oshape}, "{out_t}")):
            with T.Kernel({C}, {h}, {b}, threads=threads) as (c, hh, bb):
{k2}
        return outputs
    return states_kern(), outputs_kern()


_KERNELS = {{}}


def launch(Q, K, V, Lens, H, out, options):
    key = (options['threads'], repr(sorted(options.get('pass_configs', {{}}).items())))
    if key not in _KERNELS:
        _KERNELS[key] = build(options['threads'], options.get('pass_configs'))
    states, outputs = _KERNELS[key]
    states(K, V, Lens, H)
    outputs(Q, K, V, Lens, H, out)'''

    # ---- Triton ---------------------------------------------------------------
    def triton_kernel(self, params, plan):
        p = params
        b, h, dk, dv, bc, bv = p['b'], p['h'], p['dk'], p['dv'], p['bc'], p['bv']
        Tp, C = plan['padded'], plan['chunks']
        out_t = DTYPES[plan['out_dt']].triton

        def base(d):
            # element offset of (bb, t, hh, 0) as an expression of t
            if p['layout'] == 'bthd':
                return lambda t: f'bb * {Tp * h * d} + ({t}) * {h * d} + hh * {d}'
            return lambda t: f'bb * {h * Tp * d} + hh * {Tp * d} + ({t}) * {d}'
        qb, vb = base(dk), base(dv)
        mask = ('a = tl.where(t[:, None] >= t[None, :], a, 0.0)' if p['mask'] == 'where'
                else 'a = a * (t[:, None] >= t[None, :]).to(tl.float32)')
        if p['kt'] == 'trans':
            kt = ['kt = tl.trans(k)']
        else:
            kt = [f'kt = tl.load(K + {qb("t[None, :]")} + rk[:, None])']
        intra = 'tl.dot(a.to(v.dtype), v)'
        inter = 'tl.dot(q, s.to(q.dtype))'
        o = f'o = {intra} + {inter}' if p['order'] == 'intra' else f'o = {inter} + {intra}'
        upd = 's = s + tl.dot(kt, v)' if p['acc'] == 'plus' else 's = tl.dot(kt, v, s)'
        store = (f'tl.store(O + bb * {Tp * h * dv} + t[:, None] * {h * dv} + hh * {dv} + (cv0 + rv)[None, :], '
                 f'o.to({out_t}), mask=t[:, None] < n)')
        loads = [f'q = tl.load(Q + {qb("t[:, None]")} + rk[None, :])',
                 f'k = tl.load(K + {qb("t[:, None]")} + rk[None, :])',
                 f'v = tl.load(V + {vb("t[:, None]")} + cv0 + rv[None, :])']
        head = ['hh = tl.program_id(1)', 'bb = tl.program_id(2)', 'n = tl.load(LENS + bb)',
                f'rk = tl.arange(0, {dk})', f'rv = tl.arange(0, {bv})', f'rc = tl.arange(0, {bc})']
        if p['form'] == 'recurrent':
            body = head + [f'cv0 = tl.program_id(0) * {bv}', f's = tl.zeros([{dk}, {bv}], dtype=tl.float32)',
                           f'for c in tl.range(0, tl.cdiv(n, {bc}), num_stages={p["stages"]}):',
                           f'    t = c * {bc} + rc'] + ['    ' + x for x in loads + kt + [
                               'a = tl.dot(q, tl.trans(k))', mask, o, store, upd]]
            return '\n'.join(['@triton.jit', 'def linattn_kernel(Q, K, V, LENS, O):'] + ['    ' + x for x in body]
                             + ['', '', 'def launch(Q, K, V, Lens, H, out, options):',
                                f'    linattn_kernel[({dv // bv}, {h}, {b})](Q, K, V, Lens, out, **options)'])
        hoff = f'(bb * {h} + hh) * {C}'
        states = head + ['c = tl.program_id(0)', 'cv0 = 0', f't = c * {bc} + rc', f'if c * {bc} < n:'] + [
            '    ' + x for x in loads[1:] + kt + [f's = tl.zeros([{dk}, {bv}], dtype=tl.float32)', upd,
                                                 f'tl.store(H + ({hoff} + c) * {dk * dv} + rk[:, None] * {dv} + '
                                                 'rv[None, :], s)']]
        outs = head + ['c = tl.program_id(0)', 'cv0 = 0', f't = c * {bc} + rc', f'if c * {bc} < n:'] + [
            '    ' + x for x in [f's = tl.zeros([{dk}, {bv}], dtype=tl.float32)',
                                 f'for cc in tl.range(0, c, num_stages={p["stages"]}):',
                                 f'    s += tl.load(H + ({hoff} + cc) * {dk * dv} + rk[:, None] * {dv} + rv[None, :])']
            + loads + ['a = tl.dot(q, tl.trans(k))', mask, o, store]]
        return '\n'.join(['@triton.jit', 'def states_kernel(K, V, LENS, H):'] + ['    ' + x for x in states]
                         + ['', '', '@triton.jit', 'def outputs_kernel(Q, K, V, LENS, H, O):']
                         + ['    ' + x for x in outs]
                         + ['', '', 'def launch(Q, K, V, Lens, H, out, options):',
                            f'    states_kernel[({C}, {h}, {b})](K, V, Lens, H, **options)',
                            f'    outputs_kernel[({C}, {h}, {b})](Q, K, V, Lens, H, out, **options)'])

    # ---- cuTile ---------------------------------------------------------------
    def cutile_kernel(self, params, plan):
        p = params
        b, h, dk, dv, bc, bv = p['b'], p['h'], p['dk'], p['dv'], p['bc'], p['bv']
        Tp, C = plan['padded'], plan['chunks']
        dt, out_t = DTYPES[p['dt']].cutile, DTYPES[plan['out_dt']].cutile
        hint = f', latency={p["lat"]}' if p['lat'] else ''
        bthd = p['layout'] == 'bthd'

        def tile(array, c, col, width):
            """The (bc, width) tile of chunk c, column tile col, as 2-D."""
            index, shape = ((f'bb, {c}, hh, {col}', f'1, {bc}, 1, {width}') if bthd
                            else (f'bb, hh, {c}, {col}', f'1, 1, {bc}, {width}'))
            return f'ct.reshape(ct.load({array}, index=({index}), shape=({shape}){hint}), ({bc}, {width}))'

        def ktile(c):
            if p['kt'] == 'permute':
                return ['kt = ct.permute(k, (1, 0))']
            # order permutes the array axes: tokens and features swap places
            index, shape, order = (((f'bb, 0, hh, {c}'), f'1, {dk}, 1, {bc}', '(0, 3, 2, 1)') if bthd
                                   else ((f'bb, hh, 0, {c}'), f'1, 1, {dk}, {bc}', '(0, 1, 3, 2)'))
            return [f'kt = ct.reshape(ct.load(K, index=({index}), shape=({shape}), order={order}{hint}), ({dk}, {bc}))']

        def zeros(m, n):
            return f'ct.full(({m}, {n}), 0, ct.float32)'

        tri = f'ct.broadcast_to(cols <= rows, ({bc}, {bc}))'
        mask = (f'a = ct.where({tri}, a, {zeros(bc, bc)})' if p['mask'] == 'where'
                else f'a = a * ct.astype({tri}, ct.float32)')
        intra = f'ct.mma(ct.astype(a, {dt}), v, {zeros(bc, bv)})'
        inter = f'ct.mma(q, ct.astype(s, {dt}), {zeros(bc, bv)})'
        o = f'o = {intra} + {inter}' if p['order'] == 'intra' else f'o = {inter} + {intra}'
        upd = (f's = s + ct.mma(kt, v, {zeros(dk, bv)})' if p['acc'] == 'plus' else 's = ct.mma(kt, v, s)')
        if p['ostore'] == 'rmw':
            store = [f'live = ct.broadcast_to(c * {bc} + rows < n, ({bc}, {bv}))',
                     f'old = ct.reshape(ct.load(O, index=(bb, c, hh, vb), shape=(1, {bc}, 1, {bv})), ({bc}, {bv}))',
                     f'res = ct.where(live, ct.astype(o, {out_t}), old)',
                     f'ct.store(O, index=(bb, c, hh, vb), tile=ct.reshape(res, (1, {bc}, 1, {bv})))']
        else:
            # O is viewed as (b * padded, h * dv); rows past the length go out of bounds
            store = [f'orow = ct.where(c * {bc} + rows < n, bb * {Tp} + c * {bc} + rows, {b * Tp})',
                     f'ocol = hh * {dv} + vb * {bv} + ct.reshape(ct.arange({bv}, dtype=ct.int32), (1, {bv}))',
                     f'ct.scatter(O, (orow, ocol), ct.astype(o, {out_t}))']
        head = ['hh = ct.bid(1)', 'bb = ct.bid(2)', 'n = ct.gather(LENS, bb)',
                f'rows = ct.reshape(ct.arange({bc}, dtype=ct.int32), ({bc}, 1))',
                f'cols = ct.reshape(ct.arange({bc}, dtype=ct.int32), (1, {bc}))']
        trips = f'ct.cdiv(n, {bc})' if p['loop'] == 'dyn' else str(C)
        chunk = ([f'q = {tile("Q", "c", 0, dk)}', f'k = {tile("K", "c", 0, dk)}', f'v = {tile("V", "c", "vb", bv)}']
                 + ktile('c') + [f'a = ct.mma(q, ct.permute(k, (1, 0)), {zeros(bc, bc)})', mask, o])
        view = (f'out.view({b * Tp}, {h * dv})' if p['ostore'] == 'scatter' else 'out')
        if p['form'] == 'recurrent':
            body = head + ['vb = ct.bid(0)', f's = {zeros(dk, bv)}', f'for c in range({trips}):'] + [
                '    ' + x for x in chunk + store + [upd]]
            return '\n'.join(['@ct.kernel', 'def linattn_kernel(Q, K, V, LENS, O):'] + ['    ' + x for x in body] + [
                '', '', 'def launch(Q, K, V, Lens, H, out, options):',
                f'    _slice_cutile_launch(linattn_kernel, ({dv // bv}, {h}, {b}), (Q, K, V, Lens, {view}), options)'])
        # twostage: every chunk's local state, then outputs over the prefix of states
        states = head + ['c = ct.bid(0)', 'vb = 0', f'k = {tile("K", "c", 0, dk)}', f'v = {tile("V", "c", 0, dv)}'] \
            + ktile('c') + [f's = {zeros(dk, dv)}', upd,
                            f'ct.store(H, index=(bb, hh, c, 0, 0), tile=ct.reshape(s, (1, 1, 1, {dk}, {dv})))']
        outs = head + ['c = ct.bid(0)', 'vb = 0', f's = {zeros(dk, dv)}', 'for cc in range(c):',
                       f'    s = s + ct.reshape(ct.load(H, index=(bb, hh, cc, 0, 0), shape=(1, 1, 1, {dk}, {dv})), '
                       f'({dk}, {dv}))'] + [x for x in chunk if not x.startswith('kt =')] + store
        return '\n'.join(['@ct.kernel', 'def states_kernel(K, V, LENS, H):'] + ['    ' + x for x in states]
                         + ['', '', '@ct.kernel', 'def outputs_kernel(Q, K, V, LENS, H, O):']
                         + ['    ' + x for x in outs]
                         + ['', '', 'def launch(Q, K, V, Lens, H, out, options):',
                            f'    _slice_cutile_launch(states_kernel, ({C}, {h}, {b}), (K, V, Lens, H), options)',
                            f'    _slice_cutile_launch(outputs_kernel, ({C}, {h}, {b}), (Q, K, V, Lens, H, {view}), '
                            'options)'])


INPUTS = '''def inputs(nnz, seed):
    """Q and K as sparse ternary rows, V in {-1, 0, 1}, each (b, padded, h, d)
    in float64; tokens at or past a sequence's length hold the garbage value 3."""
    P = PLAN
    b, T, h = P['b'], P['padded'], P['h']
    q = _slice_sparse((b * T * h, P['dk']), nnz, seed, 1).reshape(b, T, h, P['dk'])
    k = _slice_sparse((b * T * h, P['dk']), nnz, seed, 2).reshape(b, T, h, P['dk'])
    v = _slice_values((b, T, h, P['dv']), -1, 1, 0, seed, 3)
    for t in (q, k, v):
        for bb, n in enumerate(P['lens']):
            t[bb, n:] = 3.0
    return q, k, v


def stored(t):
    """A (b, padded, h, d) tensor in the kernel's input layout."""
    return t.contiguous() if PLAN['layout'] == 'bthd' else t.permute(0, 2, 1, 3).contiguous()'''


REFERENCE = '''def reference(q, k, v):
    """Causal linear attention O_t = sum_{s <= t} (q_t . k_s) v_s over each
    sequence's first lens[b] tokens, exact in float64 (integers), rounded once
    to the output dtype; outputs past the length keep the canary 7."""
    import torch
    P = PLAN
    out = torch.full((P['b'], P['padded'], P['h'], P['dv']), 7.0, dtype=torch.float64)
    for b in range(P['b']):
        n = P['lens'][b]
        for hh in range(P['h']):
            a = torch.tril(q[b, :n, hh] @ k[b, :n, hh].T)
            out[b, :n, hh] = a @ v[b, :n, hh]
    if P['out_dt'] != 'f32':
        out = out.to({'f16': torch.float16, 'bf16': torch.bfloat16}[P['out_dt']]).double()
    return out'''
