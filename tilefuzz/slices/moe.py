"""MoE top-k routing and weighted combine (TileLang, Triton, cuTile).

TileLang's examples/topk and examples/fusedmoe (and the gating kernels of
MoE models) select, for every token, the k largest of E expert logits by
repeated row maxima: take the maximum, find its column, store the pair,
mask that column, repeat. The combine step then gathers each selected
expert's output row for the token and sums them with the routing weights.
The slice fuses both: one program per block of bt tokens keeps the logits
tile in registers across the k selection rounds (a loop-carried tile that
every round rewrites), gathers expert outputs at runtime expert indices
(no other slice addresses a tile through indices computed in the same
kernel), and accumulates the weighted sum.

Knobs: the logit range (ties are the norm with 'ties': many experts share
the maximum), how the column of the maximum is found (the builtin argmax
of Triton/cuTile, whose ties go to the smallest index, or the example's
explicit form: the minimum, or with tie='right' the maximum, of the column
indices where the logit equals the row maximum), the weight (the selected
logit, or exp2 of its distance to the round-0 maximum: exact powers of
two), the expert-output layout (E, T, D) or (T, E, D), dtypes, tiles and
the loop statement of the rounds.

The oracle is exact: logits and expert outputs are small integers, weights
are integers or powers of two within a few binades, so every product and
sum is exact in float32 and the reference rounds once to the output dtype.
Indices, weights and outputs are compared bit for bit; arrays are padded to
whole token blocks and padding rows of every output must keep the canary 7.
"""
from .base import CUTILE_OPT_LEVELS, GUARD, HIP_TARGETS, IMPORTS, Slice, launch_options, legalize_cutile_configs, \
    pair_variants
from .dtypes import DTYPES

RANGES = {'ties': 2, 'mid': 8, 'wide': 50}
MASKED = -10000.0  # a selected column's logit after its round (the examples' sentinel)


def dims(params):
    """(tokens, padded tokens, token blocks)."""
    T, bt = params['tokens'], params['bt']
    blocks = -(-T // bt)
    return T, blocks * bt, blocks


class MoeSlice(Slice):
    name = 'moe'
    backends = ('tilelang', 'triton', 'cutile')
    SIMPLEST = {'vals': 'ties', 'wmode': 'raw', 'ylayout': 'etd', 'tie': 'left', 'sel': 'explicit', 'k': 1}

    def space(self, backend):
        space = {'ldt': ('f32', 'f16', 'bf16'), 'ydt': ('f16', 'bf16', 'f32'), 'out_dt': ('f32', 'f16', 'bf16'),
                 'experts': (16, 8, 32, 64), 'k': (2, 1, 4), 'tokens': (100, 64, 128, 200, 37),
                 'bt': (32, 16, 64), 'd': (32, 16, 64), 'vals': tuple(RANGES), 'wmode': ('raw', 'exp2'),
                 'ylayout': ('etd', 'ted'), 'tie': ('left', 'right'), 'pair': (0, 1)}
        if backend == 'tilelang':
            space.update(loop=('serial', 'unroll'), threads=(128, 32, 64, 256), threads2=(128, 32, 64, 256))
        elif backend == 'triton':
            space.update(sel=('explicit', 'builtin'), loop=('static', 'range'), warps=(4, 1, 2, 8),
                         warps2=(4, 1, 2, 8))
        else:
            space.update(sel=('explicit', 'builtin'), loop=('range', 'static'), opt=CUTILE_OPT_LEVELS,
                         opt2=CUTILE_OPT_LEVELS)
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
        params['k'] = min(params['k'], params['experts'])
        if params['wmode'] == 'exp2' and params['vals'] == 'wide':
            params['vals'] = 'mid'  # weights within 2**-32 of each other stay exact in float32 sums
        if params.get('sel') == 'builtin':
            params['tie'] = 'left'  # documented: ties of argmax go to the smallest index
        if backend == 'tilelang':
            width = 64 if params['cfg_target'] in HIP_TARGETS else 32
            for knob in ('threads', 'threads2'):
                params[knob] = max(params[knob], width)
        elif backend == 'cutile':
            legalize_cutile_configs(params)
        pair_variants(params, backend)
        T, padded, blocks = dims(params)
        return {'backend': backend, 'in_dt': params['ldt'], 'out_dt': params['out_dt'], 'tokens': T,
                'padded': padded, 'blocks': blocks, 'pre': [], 'post': [], 'semantics': 'floor'}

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
        return {'experts': params['experts'], 'k': params['k'], 'd': params['d'], 'tokens': plan['tokens'],
                'padded': plan['padded'], 'range': RANGES[params['vals']], 'wmode': params['wmode'],
                'tie': params['tie'], 'ylayout': params['ylayout'], 'out_dt': plan['out_dt']}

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
        ldt, ydt, out_t = DTYPES[params['ldt']].torch, DTYPES[params['ydt']].torch, DTYPES[plan['out_dt']].torch
        lines = [
            'import sys', 'import torch', IMPORTS[backend], '', SOURCES, '',
            f'PLAN = {self.plan_data(params, plan)!r}', '', self.kernel_source(params, plan, backend), '',
            INPUTS, '', REFERENCE, '',
            'def main():',
            f'    seed = {seed!r}',
            f"    compile_only = _slice_target({params.get('cfg_target', 'native')!r}, {backend!r}, "
            f"{params.get('cfg_amd', 'none')!r})",
            '    P = PLAN',
            '    logits, y = inputs(seed)',
            "    print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
            '    want_idx, want_w, want_out = reference(logits, y)',
            f'    L, Y = _slice_storage(logits, {ldt!r}), _slice_storage(y, {ydt!r})',
            f'    for label, options in {self.variants(params, backend)!r}:',
            '        previous = None',
            '        for run in range(2):',
            "            si, idx = _slice_output((P['padded'], P['k']), 'int32', " + f'{GUARD})',
            "            sw, w = _slice_output((P['padded'], P['k']), 'float32', " + f'{GUARD})',
            f"            so, out = _slice_output((P['padded'], P['d']), {out_t!r}, {GUARD})",
            "            print(f'TILESMITH_STAGE=execute:{label}:{run}', file=sys.stderr, flush=True)",
            '            try:',
            '                launch(L, Y, idx, w, out, options)',
            '                torch.cuda.synchronize()',
            '            except Exception as exc:',
            '                _slice_reject(exc)',
            '                raise',
            '            if compile_only:',
            '                break',
            '            for storage in (si, sw, so):',
            f'                guard = torch.cat([storage[:{GUARD}].float(), storage[-{GUARD}:].float()])',
            '                if not bool((guard == 7).all()):',
            "                    raise RuntimeError(f'WRONG RESULT: output canary modified by slice=moe variant={label}')",
            '            result = torch.cat([idx.double().flatten(), w.double().flatten(), out.double().flatten()])',
            '            if previous is not None and not torch.equal(previous, result):',
            "                raise RuntimeError(f'WRONG RESULT: repeat determinism of slice=moe variant={label}')",
            "            _slice_compare(idx, want_idx, f'slice=moe indices variant={label}')",
            "            _slice_compare(w, want_w, f'slice=moe weights variant={label}')",
            "            _slice_compare(out, want_out, f'slice=moe output variant={label}')",
            '            previous = result',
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

    def y_shape(self, params, plan):
        E, Tp, d = params['experts'], plan['padded'], params['d']
        return (E, Tp, d) if params['ylayout'] == 'etd' else (Tp, E, d)

    # ---- TileLang -------------------------------------------------------------
    def tilelang_kernel(self, params, plan):
        p = params
        E, K, D, bt = p['experts'], p['k'], p['d'], p['bt']
        Tp, T, blocks = plan['padded'], plan['tokens'], plan['blocks']
        ldt, ydt, out_t = DTYPES[p['ldt']].tilelang, DTYPES[p['ydt']].tilelang, DTYPES[plan['out_dt']].tilelang
        yshape = self.y_shape(p, plan)
        row = 'bx * %d + i' % bt
        yidx = f'Y[iv[i], {row}, e]' if p['ylayout'] == 'etd' else f'Y[{row}, iv[i], e]'
        if p['tie'] == 'left':
            pick = ['for i, j in T.Parallel(%d, %d):' % (bt, E),
                    f'    ci[i, j] = T.if_then_else(xf[i, j] == mv[i], j, {E})', 'T.reduce_min(ci, iv, dim=1, clear=True)']
        else:
            pick = ['for i, j in T.Parallel(%d, %d):' % (bt, E),
                    '    ci[i, j] = T.if_then_else(xf[i, j] == mv[i], j, -1)', 'T.reduce_max(ci, iv, dim=1, clear=True)']
        weight = 'mv[i]' if p['wmode'] == 'raw' else 'T.exp2(mv[i] - m0[i])'
        loop = f'T.serial({K})' if p['loop'] == 'serial' else f'T.unroll({K})'
        body = (['T.reduce_max(xf, mv, dim=1, clear=True)']
                + (['if r == 0:', f'    T.copy(mv, m0)'] if p['wmode'] == 'exp2' else [])
                + pick
                + [f'for i in T.Parallel({bt}):', f'    wv[i] = {weight}',
                   f'    if {row} < {T}:', f'        Idx[{row}, r] = iv[i]', f'        W[{row}, r] = wv[i]',
                   f'for i, j in T.Parallel({bt}, {E}):', f'    xf[i, j] = T.if_then_else(j == iv[i], {MASKED}, xf[i, j])',
                   f'for i, e in T.Parallel({bt}, {D}):', f'    acc[i, e] = acc[i, e] + wv[i] * T.cast({yidx}, "float32")'])
        lines = ([f'xf = T.alloc_fragment(({bt}, {E}), "float32")', f'ci = T.alloc_fragment(({bt}, {E}), "int32")',
                  f'mv = T.alloc_fragment(({bt},), "float32")', f'm0 = T.alloc_fragment(({bt},), "float32")',
                  f'wv = T.alloc_fragment(({bt},), "float32")', f'iv = T.alloc_fragment(({bt},), "int32")',
                  f'acc = T.alloc_fragment(({bt}, {D}), "float32")',
                  f'for i, j in T.Parallel({bt}, {E}):', f'    xf[i, j] = T.cast(L[{row}, j], "float32")',
                  'T.clear(acc)', f'for r in {loop}:'] + ['    ' + x for x in body]
                 + [f'for i, e in T.Parallel({bt}, {D}):', f'    if {row} < {T}:',
                    f'        O[{row}, e] = T.cast(acc[i, e], "{out_t}")'])
        kernel = '\n'.join('                ' + line for line in lines)
        return f'''def build(threads, configs):
    @tilelang.jit(pass_configs=configs)
    def kern():
        @T.prim_func
        def main(L: T.Tensor(({Tp}, {E}), "{ldt}"), Y: T.Tensor({yshape}, "{ydt}"), Idx: T.Tensor(({Tp}, {K}), "int32"),
                 W: T.Tensor(({Tp}, {K}), "float32"), O: T.Tensor(({Tp}, {D}), "{out_t}")):
            with T.Kernel({blocks}, threads=threads) as bx:
{kernel}
        return main
    return kern()


_KERNELS = {{}}


def launch(L, Y, idx, w, out, options):
    key = (options['threads'], repr(sorted(options.get('pass_configs', {{}}).items())))
    if key not in _KERNELS:
        _KERNELS[key] = build(options['threads'], options.get('pass_configs'))
    _KERNELS[key](L, Y, idx, w, out)'''

    # ---- Triton ---------------------------------------------------------------
    def triton_kernel(self, params, plan):
        p = params
        E, K, D, bt = p['experts'], p['k'], p['d'], p['bt']
        Tp, T, blocks = plan['padded'], plan['tokens'], plan['blocks']
        out_t = DTYPES[plan['out_dt']].triton
        if p['ylayout'] == 'etd':
            yoff = f'i[:, None] * {Tp * D} + rows[:, None] * {D} + re[None, :]'
        else:
            yoff = f'rows[:, None] * {E * D} + i[:, None] * {D} + re[None, :]'
        if p['sel'] == 'builtin':
            pick = ['i = tl.argmax(x, axis=1)']
        elif p['tie'] == 'left':
            pick = [f'i = tl.min(tl.where(x == m[:, None], rx[None, :], {E}), axis=1)']
        else:
            pick = ['i = tl.max(tl.where(x == m[:, None], rx[None, :], -1), axis=1)']
        weight = 'wv = m' if p['wmode'] == 'raw' else 'wv = tl.exp2(m - m0)'
        loop = f'tl.static_range({K})' if p['loop'] == 'static' else f'range({K})'
        live = f'rows < {T}'
        body = ['m = tl.max(x, axis=1)'] + pick + [
            weight,
            f'tl.store(IDX + rows * {K} + r, i, mask={live})',
            f'tl.store(W + rows * {K} + r, wv, mask={live})',
            f'x = tl.where(rx[None, :] == i[:, None], {MASKED}, x)',
            f'y = tl.load(Y + {yoff}).to(tl.float32)',
            'acc += wv[:, None] * y']
        head = ['pid = tl.program_id(0)', f'rows = pid * {bt} + tl.arange(0, {bt})', f'rx = tl.arange(0, {E})',
                f're = tl.arange(0, {D})', f'x = tl.load(L + rows[:, None] * {E} + rx[None, :]).to(tl.float32)',
                f'acc = tl.zeros([{bt}, {D}], dtype=tl.float32)']
        if p['wmode'] == 'exp2':
            head.append('m0 = tl.max(x, axis=1)')
        lines = head + [f'for r in {loop}:'] + ['    ' + x for x in body] + [
            f'tl.store(O + rows[:, None] * {D} + re[None, :], acc.to({out_t}), mask=({live})[:, None])']
        return '\n'.join(['@triton.jit', 'def moe_kernel(L, Y, IDX, W, O):'] + ['    ' + x for x in lines]
                         + ['', '', 'def launch(L, Y, idx, w, out, options):',
                            f'    moe_kernel[({blocks},)](L, Y, idx, w, out, **options)'])

    # ---- cuTile ---------------------------------------------------------------
    def cutile_kernel(self, params, plan):
        p = params
        E, K, D, bt = p['experts'], p['k'], p['d'], p['bt']
        Tp, T, blocks = plan['padded'], plan['tokens'], plan['blocks']
        out_t = DTYPES[plan['out_dt']].cutile
        if p['sel'] == 'builtin':
            pick = ['i = ct.argmax(x, axis=1, keepdims=True)']
        elif p['tie'] == 'left':
            pick = [f'i = ct.min(ct.where(x == m, rx, {E}), axis=1, keepdims=True)']
        else:
            pick = ['i = ct.max(ct.where(x == m, rx, -1), axis=1, keepdims=True)']
        weight = 'wv = m' if p['wmode'] == 'raw' else 'wv = ct.exp2(m - m0)'
        gather = ('y = ct.gather(Y, (i, rows, re))' if p['ylayout'] == 'etd' else 'y = ct.gather(Y, (rows, i, re))')
        loop = f'range({K})' if p['loop'] == 'range' else f'ct.static_iter(range({K}))'
        # rows past the token count go out of bounds: ct.scatter drops them
        body = ['m = ct.max(x, axis=1, keepdims=True)'] + pick + [
            weight,
            'rc = ct.full((1, 1), 0, ct.int32) + r',
            'ct.scatter(IDX, (orow, rc), i)',
            'ct.scatter(W, (orow, rc), wv)',
            f'x = ct.where(rx == i, {MASKED}, x)',
            gather,
            'acc = acc + wv * ct.astype(y, ct.float32)']
        head = ['bid = ct.bid(0)',
                f'rows = bid * {bt} + ct.reshape(ct.arange({bt}, dtype=ct.int32), ({bt}, 1))',
                f'orow = ct.where(rows < {T}, rows, {Tp})',
                f'rx = ct.reshape(ct.arange({E}, dtype=ct.int32), (1, {E}))',
                f're = ct.reshape(ct.arange({D}, dtype=ct.int32), (1, {D}))',
                f'x = ct.astype(ct.load(L, index=(bid, 0), shape=({bt}, {E})), ct.float32)',
                f'acc = ct.full(({bt}, {D}), 0, ct.float32)']
        if p['wmode'] == 'exp2':
            head.append('m0 = ct.max(x, axis=1, keepdims=True)')
        lines = head + [f'for r in {loop}:'] + ['    ' + x for x in body] + [
            f'ct.scatter(O, (orow, re), ct.astype(acc, {out_t}))']
        return '\n'.join(['@ct.kernel', 'def moe_kernel(L, Y, IDX, W, O):'] + ['    ' + x for x in lines]
                         + ['', '', 'def launch(L, Y, idx, w, out, options):',
                            f'    _slice_cutile_launch(moe_kernel, ({blocks}, 1, 1), (L, Y, idx, w, out), options)'])


INPUTS = '''def inputs(seed):
    """Integer logits in [-range, range] (padded rows too) and expert outputs
    in [-2, 2], as float64."""
    P = PLAN
    r = P['range']
    logits = _slice_values((P['padded'], P['experts']), -r, r, 0, seed, 1)
    shape = ((P['experts'], P['padded'], P['d']) if P['ylayout'] == 'etd' else (P['padded'], P['experts'], P['d']))
    return logits, _slice_values(shape, -2, 2, 0, seed, 2)'''


REFERENCE = '''def reference(logits, y):
    """Top-k by repeated row maxima (ties: the smallest column, or the largest
    with tie='right'), the weight (the logit, or exp2 of its distance to the
    first maximum), and the weighted sum of the selected experts' rows;
    padding rows keep the canary 7."""
    import torch
    P = PLAN
    T, Tp, K, D = P['tokens'], P['padded'], P['k'], P['d']
    idx = torch.full((Tp, K), 7.0, dtype=torch.float64)
    w = torch.full((Tp, K), 7.0, dtype=torch.float64)
    out = torch.full((Tp, D), 7.0, dtype=torch.float64)
    for t in range(T):
        x = logits[t].clone()
        first = float(x.max())
        acc = torch.zeros(D, dtype=torch.float64)
        for r in range(K):
            m = float(x.max())
            cols = (x == m).nonzero().flatten().tolist()
            i = cols[0] if P['tie'] == 'left' else cols[-1]
            weight = m if P['wmode'] == 'raw' else 2.0 ** (m - first)
            idx[t, r], w[t, r] = i, weight
            row = y[i, t] if P['ylayout'] == 'etd' else y[t, i]
            acc = acc + weight * row
            x[i] = ''' + repr(MASKED) + '''
        out[t] = acc
    if P['out_dt'] != 'f32':
        out = out.to({'f16': torch.float16, 'bf16': torch.bfloat16}[P['out_dt']]).double()
    return idx, w, out'''
