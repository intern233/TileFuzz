"""Explicit layouts in TileLang (TileLang only): the counterpart of gluon.

TileLang infers the layout of every fragment and shared buffer itself.
T.annotate_layout overrides it: a fragment can be given any thread mapping
(T.Fragment with a forward function from (i, j) to (thread, local index)),
a shared buffer any swizzle (make_swizzled_layout, the full/half/quarter
bank swizzles, the linear layout). Upstream tests and kernels use this
for vectorized row chunks, transposed mappings and bank-conflict-free
shared tiles; the layout inference, copy vectorization, reduction lowering
and shared-memory addressing then have to honour mappings they would never
pick. No other slice names a fragment's thread mapping, and only
make_swizzled_layout appears elsewhere.

A program loads a block of bm rows by bn columns into a first buffer and
runs a chain of one to three steps, each writing a new buffer in the scope
and layout it names: a copy (T.copy), an elementwise map, a rotation of
every row (read from a shared buffer: a fragment holds only its thread's
elements), or a row sum / row max / column sum (T.reduce_* into a buffer
of inferred layout) broadcast back. The last buffer is stored (T.copy or a
masked parallel loop).

2026-11-28: the global output buffer can carry a layout of its own
(T.Layout in T.annotate_layout, `glay`): the attention backward examples
store dQ through make_dq_layout, lambda (.., l, d): [.., l // 8, d // 8,
d % 2, 4 * (l % 8) + (d % 8) // 2], so that its atomic adds follow the 8x8
GEMM fragment, and their TMA-reduce variants through transposing
permutations. Every store to O then lands at the layout's physical place;
the reference permutes the expected rows the same way (row-major over the
layout's output shape), so a store that ignores or misplaces the layout
fails the comparison or the canaries.

The oracle is exact: inputs are small integers, the slice tracks a bound of
every intermediate and replaces a step that would leave the exact range of
the buffer type by a copy. Rows past the row count are computed like the
others (the input is padded to whole blocks); a masked store must leave
them at the canary 7.
"""
from .base import GUARD, IMPORTS, Slice, launch_options
from .dtypes import DTYPES

OPS = ('copy', 'ewise', 'shift', 'rowsum', 'rowmax', 'colsum')
REDUCTIONS = ('rowsum', 'rowmax', 'colsum')
FRAG = ('infer', 'row4', 'row1', 'row2', 'col1', 'col2', 'col4', 'block')
SHARED = ('none', 'swz', 'full', 'half', 'quarter', 'linear')
# custom layouts of the global output (rows, cols); rows and cols are multiples of 8 and 16
GLOBAL = {'ident': 'lambda i, j: [i, j]', 'trans': 'lambda i, j: [j, i]',
          'dq': 'lambda i, j: [i // 8, j // 8, j % 2, 4 * (i % 8) + (j % 8) // 2]',
          'tile': 'lambda i, j: [i // 8, j // 16, i % 8, j % 16]'}
BANK_BYTES = {'full': 128, 'half': 64, 'quarter': 32}
EXACT = {'f32': 2 ** 24, 'f16': 2048, 'bf16': 256, 'i32': 2 ** 31 - 1}
INPUT_BOUND = 3


def frag_vector(name):
    return {'row4': 4, 'row1': 1, 'row2': 2, 'col1': 1, 'col2': 2, 'col4': 4, 'block': 1}.get(name)


def frag_source(name, bm, bn, threads):
    """T.Fragment of a (bm, bn) buffer for `threads` threads, or None (inferred).

    rowV / colV: consecutive runs of V elements of the row-major / column-major
    order go to consecutive threads; block: every thread holds one
    contiguous run. A layout must be a fused iterator map of (i, j) with
    positive strides: TileLang rejects a XOR, a rotation modulo the thread
    count or a reversed thread order (probes 11-18)."""
    if name == 'infer':
        return None
    total = bm * bn
    per = total // threads
    lin = '(j * %d + i)' % bm if name.startswith('col') else '(i * %d + j)' % bn
    if name == 'block':
        return f'T.Fragment(({bm}, {bn}), forward_fn=lambda i, j: ({lin} // {per}, {lin} % {per}))'
    v = frag_vector(name)
    thread = f'{lin} // {v} % {threads}'
    local = f'{lin} // {threads * v} * {v} + {lin} % {v}'
    return f'T.Fragment(({bm}, {bn}), forward_fn=lambda i, j: ({thread}, {local}))'


def shared_source(name, buf):
    if name == 'none':
        return None
    if name == 'swz':
        return f'tilelang.layout.make_swizzled_layout({buf})'
    if name == 'linear':
        return f'tilelang.layout.make_linear_layout({buf})'
    return f'tilelang.layout.make_{name}_bank_swizzled_layout({buf})'


class TlayoutSlice(Slice):
    name = 'tlayout'
    backends = ('tilelang',)
    SIMPLEST = {'steps': 1, 'op1': 'copy', 's0': 'frag', 's1': 'frag', 'f0': 'infer', 'f1': 'infer',
                'h0': 'none', 'h1': 'none', 'load': 'copy', 'store': 'copy', 'glay': 'none'}

    def space(self, backend):
        space = {'dt': ('f32', 'f16', 'bf16', 'i32'), 'bm': (32, 16, 64, 8), 'bn': (64, 32, 128, 16),
                 'threads': (128, 64, 256, 32), 'rows': (100, 64, 37, 128, 200), 'load': ('copy', 'par'),
                 'store': ('copy', 'par'), 'steps': (2, 1, 3), 'glay': ('none',) + tuple(GLOBAL)}
        for i in (0, 1, 2, 3):
            space.update({f's{i}': ('frag', 'shared'), f'f{i}': FRAG, f'h{i}': SHARED})
        for i in (1, 2, 3):
            space[f'op{i}'] = OPS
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
        bm, bn, dt = params['bm'], params['bn'], params['dt']
        while params['threads'] > bm * bn:
            params['threads'] //= 2
        if params['threads'] not in space['threads']:
            params['threads'] = 32
        threads, steps = params['threads'], params['steps']
        for i in (1, 2, 3):
            if i > steps:  # unused steps keep their first values
                params[f'op{i}'], params[f's{i}'], params[f'f{i}'], params[f'h{i}'] = 'copy', 'frag', 'infer', 'none'
        bound = INPUT_BOUND
        for i in range(1, steps + 1):
            op = params[f'op{i}']
            if op == 'shift' and params[f's{i - 1}'] != 'shared':
                op = 'copy'  # a fragment holds only its own thread's elements
            if op in REDUCTIONS:
                params[f's{i}'] = 'frag'  # reduced in place: T.reduce_* reads a fragment
            new = {'ewise': 2 * bound + 1, 'rowsum': bound * (bn + 1), 'rowmax': 2 * bound,
                   'colsum': bound * (bm + 1)}.get(op, bound)
            if new > EXACT[dt]:
                op, new = 'copy', bound
            params[f'op{i}'], bound = op, new
        for i in range(0, 4):
            if i > steps:
                params[f's{i}'] = 'frag'
            if params[f's{i}'] == 'frag':
                params[f'h{i}'] = 'none'
                v = frag_vector(params[f'f{i}'])
                if v is not None and (bm * bn) % (threads * v):
                    params[f'f{i}'] = 'infer'
            else:
                params[f'f{i}'] = 'infer'
                h = params[f'h{i}']
                if h in BANK_BYTES and (bn * DTYPES[dt].bits // 8) % BANK_BYTES[h]:
                    params[f'h{i}'] = 'swz'
        # A fragment changes its layout only through shared memory: a copy or
        # parallel loop between two fragments is a per-thread operation and
        # TileLang rejects differing layouts ("Layout infer conflict"). A run
        # of fragments therefore shares one layout, the first one named.
        named = None
        for i in range(0, steps + 1):
            if params[f's{i}'] != 'frag':
                named = None
                continue
            if named is not None:
                params[f'f{i}'] = named
            elif params[f'f{i}'] != 'infer':
                named = params[f'f{i}']
                for k in range(i - 1, -1, -1):  # inferred fragments before it take it
                    if params[f's{k}'] != 'frag':
                        break
                    params[f'f{k}'] = named
        rows = params['rows']
        blocks = -(-rows // bm)
        return {'backend': backend, 'in_dt': dt, 'out_dt': dt, 'rows': rows, 'padded': blocks * bm,
                'blocks': blocks, 'bound': bound, 'pre': [], 'post': [], 'semantics': 'floor'}

    def variants(self, params, backend):
        return [(f't{params["threads"]}', launch_options(params, backend))]

    def plan_data(self, params, plan):
        return {'rows': plan['rows'], 'padded': plan['padded'], 'bm': params['bm'], 'bn': params['bn'],
                'ops': [params[f'op{i}'] for i in range(1, params['steps'] + 1)], 'store': params['store'],
                'glay': params['glay']}

    def input_shapes(self, plan):
        return None

    # ---- harness ------------------------------------------------------------
    def emit(self, program, config):
        params = dict(program.params)
        plan = self.legalize(params, program.backend)
        if params != program.params:
            raise ValueError('slice program parameters are not legalized')
        from .runtime import SOURCES
        seed = config.input_seed if config is not None else 0
        torch_dt = DTYPES[params['dt']].torch
        shape = (plan['padded'], params['bn'])
        lines = [
            'import sys', 'import torch', IMPORTS['tilelang'], '', SOURCES, '',
            f'PLAN = {self.plan_data(params, plan)!r}', '', self.tilelang_kernel(params, plan), '',
            REFERENCE, '',
            'def main():',
            f'    seed = {seed!r}',
            f"    compile_only = _slice_target({params.get('cfg_target', 'native')!r}, 'tilelang', 'none')",
            f'    x = _slice_values({shape!r}, -{INPUT_BOUND}, {INPUT_BOUND}, 0, seed, 1)',
            "    print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
            '    expected = reference(x)',
            f'    X = _slice_storage(x, {torch_dt!r})',
            f'    for label, options in {self.variants(params, "tilelang")!r}:',
            '        previous = None',
            '        for run in range(2):',
            f'            storage, out = _slice_output({shape!r}, {torch_dt!r}, {GUARD})',
            "            print(f'TILESMITH_STAGE=execute:{label}:{run}', file=sys.stderr, flush=True)",
            '            try:',
            '                launch(X, out, options)',
            '                torch.cuda.synchronize()',
            '            except Exception as exc:',
            '                _slice_reject(exc)',
            '                raise',
            '            if compile_only:',
            '                break',
            f'            guard = torch.cat([storage[:{GUARD}].double(), storage[-{GUARD}:].double()])',
            '            if not bool((guard == 7).all()):',
            "                raise RuntimeError(f'WRONG RESULT: output canary modified by slice=tlayout variant={label}')",
            '            if previous is not None and not torch.equal(_slice_bits(previous), _slice_bits(out)):',
            "                raise RuntimeError(f'WRONG RESULT: repeat determinism of slice=tlayout variant={label}')",
            "            _slice_compare(out, expected, f'slice=tlayout variant={label}')",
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
        return self.tilelang_kernel(params, plan)

    def tilelang_kernel(self, params, plan):
        p = params
        bm, bn, th, steps = p['bm'], p['bn'], p['threads'], p['steps']
        dt = DTYPES[p['dt']].tilelang
        rows, padded = plan['rows'], plan['padded']
        body, layouts = [], []
        for i in range(0, steps + 1):
            alloc = 'alloc_fragment' if p[f's{i}'] == 'frag' else 'alloc_shared'
            body.append(f'b{i} = T.{alloc}(({bm}, {bn}), "{dt}")')
            source = (frag_source(p[f'f{i}'], bm, bn, th) if p[f's{i}'] == 'frag'
                      else shared_source(p[f'h{i}'], f'b{i}'))
            if source is not None:
                layouts.append(f'b{i}: {source}')
        ops = [p[f'op{i}'] for i in range(1, steps + 1)]
        for i, op in enumerate(ops, 1):  # one reduction buffer per step: its layout follows the source
            if op in REDUCTIONS:
                body.append(f'r{i} = T.alloc_fragment(({bn if op == "colsum" else bm},), "{dt}")')
        if p['glay'] != 'none':
            layouts.append(f'O: T.Layout(({padded}, {bn}), {GLOBAL[p["glay"]]})')
        if layouts:
            body.append('T.annotate_layout({' + ', '.join(layouts) + '})')
        if p['load'] == 'copy':
            body.append(f'T.copy(X[by * {bm}, 0], b0)')
        else:
            body += [f'for i, j in T.Parallel({bm}, {bn}):', f'    b0[i, j] = X[by * {bm} + i, j]']
        for i in range(1, steps + 1):
            op, src, dst = p[f'op{i}'], f'b{i - 1}', f'b{i}'
            if op == 'ewise':
                body += [f'for i, j in T.Parallel({bm}, {bn}):',
                         f'    {dst}[i, j] = {src}[i, j] * T.cast(2, "{dt}") + T.cast(1, "{dt}")']
            elif op == 'shift':
                body += [f'for i, j in T.Parallel({bm}, {bn}):', f'    {dst}[i, j] = {src}[i, (j + 1) % {bn}]']
            else:
                body.append(f'T.copy({src}, {dst})')
            if op == 'rowsum':
                body += [f'T.reduce_sum({dst}, r{i}, dim=1)', f'for i, j in T.Parallel({bm}, {bn}):',
                         f'    {dst}[i, j] = {dst}[i, j] + r{i}[i]']
            elif op == 'rowmax':
                body += [f'T.reduce_max({dst}, r{i}, dim=1)', f'for i, j in T.Parallel({bm}, {bn}):',
                         f'    {dst}[i, j] = {dst}[i, j] - r{i}[i]']
            elif op == 'colsum':
                body += [f'T.reduce_sum({dst}, r{i}, dim=0)', f'for i, j in T.Parallel({bm}, {bn}):',
                         f'    {dst}[i, j] = {dst}[i, j] + r{i}[j]']
        last = f'b{steps}'
        if p['store'] == 'copy':
            body.append(f'T.copy({last}, O[by * {bm}, 0])')
        else:
            body += [f'for i, j in T.Parallel({bm}, {bn}):', f'    if by * {bm} + i < {rows}:',
                     f'        O[by * {bm} + i, j] = {last}[i, j]']
        signature = f'X: T.Tensor(({padded}, {bn}), "{dt}"), O: T.Tensor(({padded}, {bn}), "{dt}")'
        inner = '\n'.join('                ' + line for line in body)
        return f'''def build(configs):
    @tilelang.jit(pass_configs=configs)
    def kern():
        @T.prim_func
        def main({signature}):
            with T.Kernel({plan['blocks']}, threads={th}) as by:
{inner}
        return main
    return kern()


_KERNELS = {{}}


def launch(X, out, options):
    key = repr(sorted(options.get('pass_configs', {{}}).items()))
    if key not in _KERNELS:
        _KERNELS[key] = build(options.get('pass_configs'))
    _KERNELS[key](X, out)'''


REFERENCE = '''def reference(x):
    """Every block of bm rows (the padding rows too) through the steps in
    float64; a masked store leaves the rows past the row count at 7."""
    import torch
    P = PLAN
    bm, bn = P['bm'], P['bn']
    out = torch.empty_like(x)
    for start in range(0, P['padded'], bm):
        t = x[start:start + bm].clone()
        for op in P['ops']:
            if op == 'ewise':
                t = t * 2 + 1
            elif op == 'shift':
                t = torch.roll(t, -1, 1)
            elif op == 'rowsum':
                t = t + t.sum(1, keepdim=True)
            elif op == 'rowmax':
                t = t - t.max(1, keepdim=True).values
            elif op == 'colsum':
                t = t + t.sum(0, keepdim=True)
        out[start:start + bm] = t
    if P['store'] == 'par':
        out[P['rows']:] = 7.0
    g = P.get('glay', 'none')
    if g != 'none':   # where the layout of O puts element (i, j): row-major over its output shape
        R, C = out.shape
        i = torch.arange(R)[:, None].expand(R, C)
        j = torch.arange(C)[None, :].expand(R, C)
        if g == 'ident':
            phys = i * C + j
        elif g == 'trans':
            phys = j * R + i
        elif g == 'dq':
            phys = (((i // 8) * (C // 8) + j // 8) * 2 + j % 2) * 32 + 4 * (i % 8) + (j % 8) // 2
        else:
            phys = (((i // 8) * (C // 16) + j // 16) * 8 + i % 8) * 16 + j % 16
        flat = torch.full((R * C,), float('nan'), dtype=out.dtype)
        flat[phys.reshape(-1)] = out.reshape(-1)
        out = flat.reshape(R, C)
    return out'''
