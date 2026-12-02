"""Dynamic shapes: one compiled kernel run at several runtime shapes.

TileLang's examples/dynamic_shape (and kpool, blocksparse_attention,
deepseek_v32, dsa_sparse_finetune, gemm_sp) declare tensor extents with
T.dynamic: the kernel is compiled once, its grid, trip counts and tile
boundary checks are symbolic, and the same kernel object is then called on
tensors of different shapes. Every other slice spells extents as literals,
so the symbolic paths -- index simplification under unknown extents, the
predication T.copy inserts for partial tiles, a T.Pipelined loop with a
symbolic trip count, the bound checks the host wrapper derives from the
symbolic signature -- are reached only here.

A program fixes which extents are dynamic and the runtime shapes it is run
at (aligned and ragged multiples of the tile, sizes below one tile). The
computation is one of three tile programs taken from the examples: a tiled
GEMM (examples/dynamic_shape), an elementwise kernel (examples/elementwise)
and a row sum over a symbolic number of column tiles (examples/norm). The
`front` knob writes the GEMM either as a prim_func with an output argument
or in the eager-JIT style of the dynamic-shape example (annotated arguments
and a T.empty result), which goes through a different front end.

Inputs are small integers and every partial sum is an integer the
accumulator and the output dtype hold exactly, so the reference is exact
and the comparison is bit for bit.
"""
from .base import GUARD, HIP_TARGETS, IMPORTS, Slice, pair_variants
from .dtypes import DTYPES
from .gemm import mma_k_min, warp_partition

KINDS = ('gemm', 'ewise', 'rowsum')
DTS = ('f16', 'bf16', 'i8', 'f32')
VALUES = {'small': (-2, 2), 'unit': (-1, 1), 'nonneg': (0, 3)}
# Runtime extents of a dynamic dimension with base size s, one per run.
RUNTIME = {'aligned': lambda s, b: [s, 2 * s],
           'ragged': lambda s, b: [s + b // 2 + 1, max(1, 2 * s - 3)],
           'tiny': lambda s, b: [1, 3, b - 1],
           'mixed': lambda s, b: [s, 1, s + 17]}
DYNAMIC = {'gemm': ('m', 'n', 'k', 'mn', 'mk', 'nk', 'mnk'), 'ewise': ('m', 'n', 'mn'),
           'rowsum': ('m', 'n', 'mn')}
LIMIT = 256  # largest runtime extent


def runtime_shapes(params):
    """The (m, n, k) of every run: dynamic extents follow the runtime
    pattern, static ones keep their base size."""
    dyn = params['dyn']
    sizes = {}
    for dim, block in (('m', params['bm']), ('n', params['bn']), ('k', params['bk'])):
        base = params[dim]
        values = RUNTIME[params['rt']](base, block) if dim in dyn else [base]
        sizes[dim] = [min(LIMIT, max(1, v)) for v in values]
    runs = max(len(v) for v in sizes.values())
    return [tuple(sizes[d][i % len(sizes[d])] for d in 'mnk') for i in range(runs)]


class DynShapeSlice(Slice):
    name = 'dynshape'
    backends = ('tilelang',)
    SIMPLEST = {'kind': 'ewise', 'dyn': 'm', 'rt': 'aligned', 'm': 32, 'n': 32, 'k': 32,
                'bm': 32, 'bn': 32, 'bk': 32}

    def space(self, backend):
        space = {'kind': KINDS, 'dyn': DYNAMIC['gemm'], 'rt': tuple(RUNTIME), 'dt': DTS,
                 'out_dt': ('f32', 'f16', 'bf16', 'i32'), 'values': tuple(VALUES),
                 'm': (64, 32, 128, 16), 'n': (64, 32, 128, 16), 'k': (64, 32, 128, 16),
                 'bm': (64, 32, 16, 128), 'bn': (64, 32, 16, 128), 'bk': (32, 16, 64),
                 'trans_b': (0, 1), 'loop': ('pipelined', 'serial'), 'stages': (2, 0, 1, 3),
                 'policy': ('Square', 'FullRow', 'FullCol'), 'path': ('copy', 'direct'),
                 'epi': ('copy', 'par'), 'front': ('prim', 'eager'), 'alpha': (1, 2, -1),
                 'threads': (128, 64, 256), 'threads2': (128, 64, 256), 'pair': (0, 1)}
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
        kind, target = params['kind'], params['cfg_target']
        hip = target in HIP_TARGETS
        if params['dyn'] not in DYNAMIC[kind]:
            params['dyn'] = DYNAMIC[kind][0]
        if kind != 'gemm':
            # ewise and rowsum read A only; k, the B layout, the MMA warp
            # policy and the eager front end belong to the GEMM
            params.update(k=64, bk=32, trans_b=0, policy='Square', front='prim')
            if params['dt'] == 'i8':
                params['dt'] = 'f16'
        else:
            params['path'] = 'copy'
            if params['dt'] == 'f32' and target == 'sm75':
                params['dt'] = 'f16'  # tf32 MMA needs sm_80
            if params['dt'] == 'bf16' and target == 'sm75':
                params['dt'] = 'f16'
            params['bk'] = max(params['bk'], mma_k_min(params['dt']))
        if kind == 'ewise':
            params['loop'], params['stages'] = 'serial', 0
        if params['loop'] == 'serial':
            params['stages'] = 0
        if params['front'] == 'eager' and (target != 'native' or params['epi'] != 'copy'):
            params['front'] = 'prim'
        if kind == 'rowsum':
            params['epi'] = 'copy' if params['epi'] == 'copy' else 'par'
        # output dtype: every run's largest magnitude must be exact in it
        lo, hi = VALUES[params['values']]
        mag = max(abs(lo), abs(hi))
        shapes = runtime_shapes(params)
        if kind == 'gemm':
            bound = max(k for _, _, k in shapes) * mag * mag
            acc = 'i32' if params['dt'] == 'i8' else 'f32'
        elif kind == 'rowsum':
            bound = max(n for _, n, _ in shapes) * mag
            acc = 'f32'
        else:
            bound = mag * (abs(params['alpha']) + 1)
            acc = 'f32'
        exact = {'f32': 2 ** 24, 'f16': 2048, 'bf16': 256, 'i32': 2 ** 31 - 1}
        if params['out_dt'] == 'i32' and acc != 'i32':
            params['out_dt'] = 'f32'
        if acc == 'i32' and params['out_dt'] != 'i32':
            params['out_dt'] = 'i32'
        if bound > exact[params['out_dt']]:
            params['out_dt'] = 'f32' if acc == 'f32' else 'i32'
        # tiles and threads: a fragment tile spans all threads of the block;
        # T.gemm needs a warp partition of (bm, bn)
        width = 64 if hip else 32

        def partitioned(threads):
            # CDNA MFMA tiles are 16 wide: on HIP each wavefront's share of N
            # must be a multiple of 16, not of 8 as with NVIDIA mma (TileLang
            # divides by zero in its HIP partition otherwise)
            if threads < width:
                return False
            bn = params['bn'] // 2 if hip else params['bn']
            return warp_partition(params['bm'], bn, threads // width, params['policy']) and (
                not hip or params['bn'] % 16 == 0)
        if kind == 'gemm':
            if not any(partitioned(t) for t in (128, 64, 256)):
                params['policy'] = 'Square'
            for knob in ('threads', 'threads2'):
                if not partitioned(params[knob]):
                    params[knob] = next(t for t in (128, 64, 256) if partitioned(t))
        else:
            for knob in ('threads', 'threads2'):
                if (params['bm'] * params['bn']) % params[knob]:
                    params[knob] = next(t for t in (128, 64, 256, 32) if (params['bm'] * params['bn']) % t == 0)
        if kind == 'gemm':
            size = DTYPES[params['dt']].bits // 8
            per_stage = (params['bm'] + params['bn']) * params['bk'] * size
            while params['stages'] > 1 and per_stage * params['stages'] > 96 * 1024:
                params['stages'] -= 1
        pair_variants(params, backend)
        return {'backend': backend, 'kind': kind, 'acc': acc, 'shapes': runtime_shapes(params),
                'in_dt': params['dt'], 'out_dt': params['out_dt'], 'pre': [], 'post': [],
                'semantics': 'floor'}

    def variants(self, params, backend):
        from .base import launch_options
        config = launch_options(params, backend)
        first = (f"t{params['threads']}", {'threads': params['threads'], **config})
        second = (f"t{params['threads2']}", {'threads': params['threads2'], **config})
        return [first] if not params['pair'] or first[0] == second[0] else [first, second]

    def plan_data(self, params, plan):
        return {'kind': plan['kind'], 'alpha': params['alpha'], 'trans_b': params['trans_b'],
                'out_dt': plan['out_dt'], 'shapes': plan['shapes']}

    # ---- harness ------------------------------------------------------------
    def emit(self, program, config):
        params = dict(program.params)
        plan = self.legalize(params, program.backend)
        if params != program.params:
            raise ValueError('slice program parameters are not legalized')
        from .runtime import SOURCES
        seed = config.input_seed if config is not None else 0
        lo, hi = VALUES[params['values']]
        in_torch, out_torch = DTYPES[params['dt']].torch, DTYPES[plan['out_dt']].torch
        kind = plan['kind']
        b_shape = '(n, k)' if params['trans_b'] else '(k, n)'
        lines = [
            'import sys', 'import torch', IMPORTS['tilelang'], '', SOURCES, '',
            f'PLAN = {self.plan_data(params, plan)!r}', '', self.tilelang_kernel(params, plan), '',
            REFERENCE, '',
            'def main():',
            f'    seed = {seed!r}',
            f"    compile_only = _slice_target({params.get('cfg_target', 'native')!r}, 'tilelang', 'none')",
            f'    for label, options in {self.variants(params, "tilelang")!r}:',
            '        for run, (m, n, k) in enumerate(PLAN["shapes"]):',
            f'            a = _slice_values((m, k) if PLAN["kind"] == "gemm" else (m, n), {lo}, {hi}, 0, seed, 1 + 10 * run)',
            f'            b = _slice_values({b_shape} if PLAN["kind"] == "gemm" else (m, n), {lo}, {hi}, 0, seed, 2 + 10 * run)',
            "            print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
            '            expected = reference(a, b)',
            f'            A, B = _slice_storage(a, {in_torch!r}), _slice_storage(b, {in_torch!r})',
            f'            storage, out = _slice_output(tuple(expected.shape), {out_torch!r}, {GUARD})',
            "            print(f'TILESMITH_STAGE=execute:{label}:{run}', file=sys.stderr, flush=True)",
            '            try:',
            '                result = launch(A, B, out, options)',
            '                torch.cuda.synchronize()',
            '            except Exception as exc:',
            '                _slice_reject(exc)',
            '                raise',
            '            if compile_only:',
            '                break',
            '            if result is not None:',
            '                out = result',
            f'            guard = torch.cat([storage[:{GUARD}].float(), storage[-{GUARD}:].float()])',
            '            if not bool((guard == 7).all()):',
            "                raise RuntimeError(f'WRONG RESULT: output canary modified by slice=dynshape variant={label}')",
            "            _slice_compare(out, expected, f'slice=dynshape variant={label} run={run}')",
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
        kind, dyn = plan['kind'], params['dyn']
        bm, bn, bk = params['bm'], params['bn'], params['bk']
        dt, out_t = DTYPES[params['dt']].tilelang, DTYPES[plan['out_dt']].tilelang
        acc_t = DTYPES[plan['acc']].tilelang
        dims = [f'{d.upper()} = T.dynamic("{d}")' if d in dyn else f'{d.upper()} = {params[d]}' for d in 'mnk']
        if kind == 'gemm':
            a_shape, b_shape = '(M, K)', '(N, K)' if params['trans_b'] else '(K, N)'
            bs_shape = f'({bn}, {bk})' if params['trans_b'] else f'({bk}, {bn})'
            b_copy = f'B[bx * {bn}, k * {bk}]' if params['trans_b'] else f'B[k * {bk}, bx * {bn}]'
            loop = (f'T.Pipelined(T.ceildiv(K, {bk}), num_stages={params["stages"]})'
                    if params['loop'] == 'pipelined' else f'T.serial(T.ceildiv(K, {bk}))')
            body = [f'As = T.alloc_shared(({bm}, {bk}), "{dt}")', f'Bs = T.alloc_shared({bs_shape}, "{dt}")',
                    f'Cl = T.alloc_fragment(({bm}, {bn}), "{acc_t}")', 'T.clear(Cl)',
                    f'for k in {loop}:',
                    f'    T.copy(A[by * {bm}, k * {bk}], As)',
                    f'    T.copy({b_copy}, Bs)',
                    f'    T.gemm(As, Bs, Cl, transpose_B={bool(params["trans_b"])}, '
                    f'policy=T.GemmWarpPolicy.{params["policy"]})']
            grid = f'T.ceildiv(N, {bn}), T.ceildiv(M, {bm})'
            tile = 'Cl'
        elif kind == 'ewise':
            a_shape, b_shape = '(M, N)', '(M, N)'
            alpha = params['alpha']
            if params['path'] == 'copy':
                body = [f'Af = T.alloc_fragment(({bm}, {bn}), "{dt}")', f'Bf = T.alloc_fragment(({bm}, {bn}), "{dt}")',
                        f'Cl = T.alloc_fragment(({bm}, {bn}), "float32")',
                        f'T.copy(A[by * {bm}, bx * {bn}], Af)', f'T.copy(B[by * {bm}, bx * {bn}], Bf)',
                        f'for i, j in T.Parallel({bm}, {bn}):',
                        f'    Cl[i, j] = T.cast(Af[i, j], "float32") * {alpha} + T.cast(Bf[i, j], "float32")']
            else:
                body = [f'Cl = T.alloc_fragment(({bm}, {bn}), "float32")',
                        f'for i, j in T.Parallel({bm}, {bn}):',
                        f'    Cl[i, j] = T.if_then_else(by * {bm} + i < M and bx * {bn} + j < N, '
                        f'T.cast(A[by * {bm} + i, bx * {bn} + j], "float32") * {alpha} '
                        f'+ T.cast(B[by * {bm} + i, bx * {bn} + j], "float32"), 0)']
            grid = f'T.ceildiv(N, {bn}), T.ceildiv(M, {bm})'
            tile = 'Cl'
        else:  # rowsum over a symbolic number of column tiles
            a_shape, b_shape = '(M, N)', '(M, N)'
            loop = (f'T.Pipelined(T.ceildiv(N, {bn}), num_stages={params["stages"]})'
                    if params['loop'] == 'pipelined' else f'T.serial(T.ceildiv(N, {bn}))')
            stage = (f'T.copy(A[by * {bm}, j * {bn}], As)' if params['path'] == 'copy' else
                     f'for i, c in T.Parallel({bm}, {bn}):\n'
                     f'        As[i, c] = T.if_then_else(by * {bm} + i < M and j * {bn} + c < N, '
                     f'A[by * {bm} + i, j * {bn} + c], 0)')
            body = [f'As = T.alloc_shared(({bm}, {bn}), "{dt}")', f'Af = T.alloc_fragment(({bm}, {bn}), "float32")',
                    f'part = T.alloc_fragment(({bm},), "float32")', f'Cl = T.alloc_fragment(({bm},), "float32")',
                    'T.clear(Cl)',
                    f'for j in {loop}:',
                    f'    {stage}',
                    '    T.copy(As, Af)',
                    '    T.reduce_sum(Af, part, dim=1)',
                    f'    for i in T.Parallel({bm}):',
                    '        Cl[i] += part[i]']
            grid = f'1, T.ceildiv(M, {bm})'
            tile = 'Cl'
        if kind == 'rowsum':
            o_shape = '(M,)'
            store = ([f'T.copy({tile}, O[by * {bm}])'] if params['epi'] == 'copy' else
                     [f'for i in T.Parallel({bm}):', f'    if by * {bm} + i < M:',
                      f'        O[by * {bm} + i] = T.cast({tile}[i], "{out_t}")'])
            if params['epi'] == 'copy' and out_t != 'float32':
                store = [f'Co = T.alloc_fragment(({bm},), "{out_t}")', f'T.copy({tile}, Co)',
                         f'T.copy(Co, O[by * {bm}])']
        else:
            o_shape = '(M, N)'
            if params['epi'] == 'copy':
                store = [f'T.copy({tile}, O[by * {bm}, bx * {bn}])']
                if out_t != acc_t:
                    store = [f'Co = T.alloc_fragment(({bm}, {bn}), "{out_t}")', f'T.copy({tile}, Co)',
                             f'T.copy(Co, O[by * {bm}, bx * {bn}])']
            else:
                store = [f'for i, j in T.Parallel({bm}, {bn}):',
                         f'    if by * {bm} + i < M and bx * {bn} + j < N:',
                         f'        O[by * {bm} + i, bx * {bn} + j] = T.cast({tile}[i, j], "{out_t}")']
        body = body + store
        if params['front'] == 'eager':  # gemm with epi='copy' (legalize): O is the T.empty result
            inner = '\n'.join('            ' + line for line in '\n'.join(body).split('\n'))
            head = '\n'.join('        ' + d for d in dims)
            return f'''def build(threads, configs):
    @tilelang.jit(pass_configs=configs)
    def kern(A, B):
{head}
        A: T.Tensor({a_shape}, "{dt}")
        B: T.Tensor({b_shape}, "{dt}")
        O = T.empty({o_shape}, "{out_t}")
        with T.Kernel({grid}, threads=threads) as (bx, by):
{inner}
        return O
    return kern


_KERNELS = {{}}


def launch(A, B, out, options):
    key = (options['threads'], repr(sorted(options.get('pass_configs', {{}}).items())))
    if key not in _KERNELS:
        _KERNELS[key] = build(options['threads'], options.get('pass_configs'))
    return _KERNELS[key](A, B)'''
        inner = '\n'.join('                ' + line for line in '\n'.join(body).split('\n'))
        head = '\n'.join('        ' + d for d in dims)
        return f'''def build(threads, configs):
    @tilelang.jit(pass_configs=configs)
    def kern():
{head}

        @T.prim_func
        def main(A: T.Tensor({a_shape}, "{dt}"), B: T.Tensor({b_shape}, "{dt}"), O: T.Tensor({o_shape}, "{out_t}")):
            with T.Kernel({grid}, threads=threads) as (bx, by):
{inner}
        return main
    return kern()


_KERNELS = {{}}


def launch(A, B, out, options):
    key = (options['threads'], repr(sorted(options.get('pass_configs', {{}}).items())))
    if key not in _KERNELS:
        _KERNELS[key] = build(options['threads'], options.get('pass_configs'))
    _KERNELS[key](A, B, out)
    return None'''


REFERENCE = '''def reference(a, b):
    """Exact result in float64 (every value is a small integer)."""
    import torch
    kind = PLAN['kind']
    if kind == 'gemm':
        return a @ (b.T if PLAN['trans_b'] else b)
    if kind == 'ewise':
        return a * PLAN['alpha'] + b
    return a.sum(1)'''
