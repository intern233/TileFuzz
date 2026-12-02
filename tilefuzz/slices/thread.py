"""Explicit thread programming: GEMV kernels written per thread.

TileLang's examples/gemv (and dequantize_gemm, bitnet-1.58b,
hadamard_transform, deep_select) drop below the tile abstraction: threads
are named with T.get_thread_binding, operands are staged in per-thread
T.alloc_local buffers with T.vectorized (or serial, unrolled) loops, and the
partial sums of the threads that share an output are combined explicitly.
The tile slices never write per-thread code, so the vectorizer on local
buffers, the lowering of 2-D thread blocks (threads=(X, Y)), thread-index
arithmetic and the reduction primitives below are reached only here.

C[n] = sum_k B[n, k] * A[k] for a block of `bn` outputs; `rt` threads share
each output and reduce their partial sums by
  atomic     T.atomic_add into a shared accumulator (examples/gemv), with
             barriers around it;
  allreduce  T.comm_reducer + T.tvm_thread_allreduce over threadIdx.y
             (gemv's *_tvm variant; needs a 2-D thread block);
  tree       a hand-written tree reduction in shared memory;
  reducer    no per-thread code: T.alloc_reducer + T.finalize_reducer over a
             (bm, bn) T.Parallel tile and a K loop (gemv_alloc_reducer).
Inputs are small integers and every partial sum is exact in the
accumulator, so the reference is exact and the comparison bit for bit.
"""
from .base import GUARD, IMPORTS, Slice, launch_options
from .dtypes import DTYPES

DTS = ('f16', 'bf16', 'f32')
VALUES = {'small': (-2, 2), 'unit': (-1, 1), 'nonneg': (0, 3)}
REDUCTIONS = ('atomic', 'allreduce', 'tree', 'reducer')


class ThreadSlice(Slice):
    name = 'thread'
    backends = ('tilelang',)
    SIMPLEST = {'red': 'atomic', 'tdim': '2d', 'load': 'serial', 'n': 64, 'k': 64, 'bn': 8, 'rt': 8,
                'tk': 1, 'ntail': 0, 'ktail': 0}

    def space(self, backend):
        space = {'red': REDUCTIONS, 'dt': DTS, 'out_dt': ('f32', 'f16'), 'values': tuple(VALUES),
                 'n': (64, 128, 256, 32), 'k': (128, 64, 256, 512), 'ntail': (0, 1), 'ktail': (0, 1),
                 'bn': (8, 4, 16, 32, 2, 64), 'rt': (8, 4, 16, 32), 'tk': (8, 1, 2, 4),
                 'tdim': ('2d', '1d'), 'load': ('vectorized', 'serial', 'unroll'),
                 'acc': ('local', 'var'), 'cast': ('astype', 'cast'),
                 # reducer: tile sizes, loop and replication of gemv_alloc_reducer
                 'rbm': (64, 32, 128), 'rbn': (64, 32, 128), 'rloop': ('pipelined', 'serial'),
                 'stages': (2, 0, 1, 3), 'repl': ('all', 'none'), 'threads': (128, 256, 64)}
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
        red = params['red']
        size = DTYPES[params['dt']].bits // 8
        # a vector of tk elements is at most one 16-byte transaction
        while params['tk'] * size > 16:
            params['tk'] //= 2
        if red == 'reducer':
            params.update(bn=8, rt=8, tk=1, tdim='2d', load='serial', acc='local', cast='astype')
            if params['rloop'] == 'serial':
                params['stages'] = 0
            if (params['rbm'] * params['rbn']) % params['threads']:
                params['threads'] = 128
        else:
            params.update(rbm=64, rbn=64, rloop='pipelined', stages=2, repl='all', threads=128)
            if red == 'allreduce':
                params['tdim'] = '2d'  # the allreduce names threadIdx.y
            # a block of bn * rt threads, at most 1024 and at least one warp
            while params['bn'] * params['rt'] > 1024:
                params['bn'] //= 2
            while params['bn'] * params['rt'] < 32:
                params['bn'] *= 2
            if red == 'tree' and params['rt'] & (params['rt'] - 1):
                params['rt'] = 8
        if params['ktail'] and params['load'] == 'vectorized' and red != 'reducer':
            # a guarded element load does not vectorize; keep the knob honest
            params['load'] = 'serial'
        lo, hi = VALUES[params['values']]
        mag = max(abs(lo), abs(hi))
        k = self.extent_k(params)
        if params['out_dt'] == 'f16' and k * mag * mag > 2048:
            params['out_dt'] = 'f32'
        n = self.extent_n(params)
        return {'backend': backend, 'n': n, 'k': k, 'in_dt': params['dt'], 'out_dt': params['out_dt'],
                'pre': [], 'post': [], 'semantics': 'floor'}

    @staticmethod
    def extent_n(params):
        return params['n'] - params['n'] // 4 - 1 if params['ntail'] else params['n']

    @staticmethod
    def extent_k(params):
        return params['k'] - params['k'] // 4 - 3 if params['ktail'] else params['k']

    def variants(self, params, backend):
        threads = params['threads'] if params['red'] == 'reducer' else params['bn'] * params['rt']
        return [(f't{threads}', launch_options(params, backend))]

    def plan_data(self, params, plan):
        return {'n': plan['n'], 'k': plan['k'], 'out_dt': plan['out_dt']}

    def emit(self, program, config):
        params = dict(program.params)
        plan = self.legalize(params, program.backend)
        if params != program.params:
            raise ValueError('slice program parameters are not legalized')
        from .runtime import SOURCES
        seed = config.input_seed if config is not None else 0
        lo, hi = VALUES[params['values']]
        in_torch, out_torch = DTYPES[params['dt']].torch, DTYPES[plan['out_dt']].torch
        n, k = plan['n'], plan['k']
        lines = [
            'import sys', 'import torch', IMPORTS['tilelang'], '', SOURCES, '',
            f'PLAN = {self.plan_data(params, plan)!r}', '', self.tilelang_kernel(params, plan), '',
            'def main():',
            f'    seed = {seed!r}',
            f"    compile_only = _slice_target({params.get('cfg_target', 'native')!r}, 'tilelang', 'none')",
            f'    a = _slice_values(({k},), {lo}, {hi}, 0, seed, 1)',
            f'    b = _slice_values(({n}, {k}), {lo}, {hi}, 0, seed, 2)',
            "    print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
            '    expected = b @ a',
            f'    A, B = _slice_storage(a, {in_torch!r}), _slice_storage(b, {in_torch!r})',
            f'    for label, options in {self.variants(params, "tilelang")!r}:',
            '        previous = None',
            '        for run in range(2):',
            f'            storage, out = _slice_output(({n},), {out_torch!r}, {GUARD})',
            "            print(f'TILESMITH_STAGE=execute:{label}:{run}', file=sys.stderr, flush=True)",
            '            try:',
            '                launch(A, B, out, options)',
            '                torch.cuda.synchronize()',
            '            except Exception as exc:',
            '                _slice_reject(exc)',
            '                raise',
            '            if compile_only:',
            '                break',
            f'            guard = torch.cat([storage[:{GUARD}].float(), storage[-{GUARD}:].float()])',
            '            if not bool((guard == 7).all()):',
            "                raise RuntimeError(f'WRONG RESULT: output canary modified by slice=thread variant={label}')",
            '            if previous is not None and not torch.equal(_slice_bits(previous), _slice_bits(out)):',
            "                raise RuntimeError(f'WRONG RESULT: repeat determinism of slice=thread variant={label}')",
            "            _slice_compare(out, expected, f'slice=thread variant={label}')",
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
        n, k = plan['n'], plan['k']
        dt, out_t = DTYPES[params['dt']].tilelang, DTYPES[plan['out_dt']].tilelang
        red = params['red']
        signature = f'A: T.Tensor(({k},), "{dt}"), B: T.Tensor(({n}, {k}), "{dt}"), C: T.Tensor(({n},), "{out_t}")'
        if red == 'reducer':
            bm, bk = params['rbm'], params['rbn']
            loop = (f'T.Pipelined(T.ceildiv({k}, {bk}), num_stages={params["stages"]})'
                    if params['rloop'] == 'pipelined' else f'T.serial(T.ceildiv({k}, {bk}))')
            body = [f'acc = T.alloc_reducer({bm}, "float32", replication="{params["repl"]}")',
                    'T.clear(acc)',
                    f'for kb in {loop}:',
                    f'    Bs = T.alloc_shared(({bm}, {bk}), "{dt}")',
                    f'    T.copy(B[bx * {bm}, kb * {bk}], Bs)',
                    f'    Bf = T.alloc_fragment(({bm}, {bk}), "{dt}")',
                    '    T.copy(Bs, Bf)',
                    f'    Af = T.alloc_fragment(({bk},), "{dt}")',
                    f'    T.copy(A[kb * {bk}], Af)',
                    f'    for i, j in T.Parallel({bm}, {bk}):',
                    '        acc[i] += T.cast(Bf[i, j], "float32") * T.cast(Af[j], "float32")',
                    'T.finalize_reducer(acc)',
                    f'Co = T.alloc_fragment(({bm},), "{out_t}")',
                    'T.copy(acc, Co)',
                    f'T.copy(Co, C[bx * {bm}])']
            kernel = f'T.Kernel(T.ceildiv({n}, {bm}), threads=threads) as bx'
            return self._wrap(signature, kernel, body, params['threads'])
        bn, rt, tk = params['bn'], params['rt'], params['tk']
        block_k = rt * tk
        if params['tdim'] == '2d':
            kernel = f'T.Kernel(T.ceildiv({n}, {bn}), threads=({bn}, {rt})) as bx'
            ids = ['tn = T.get_thread_binding(0)', 'tk = T.get_thread_binding(1)']
        else:
            kernel = f'T.Kernel(T.ceildiv({n}, {bn}), threads={bn * rt}) as bx'
            ids = ['tx = T.get_thread_binding(0)', f'tn = tx % {bn}', f'tk = tx // {bn}']
        conv = ((lambda e: f'{e}.astype("float32")') if params['cast'] == 'astype'
                else (lambda e: f'T.cast({e}, "float32")'))
        row = f'bx * {bn} + tn'
        index = f'kb * {block_k} + tk * {tk} + e'
        loop = {'vectorized': f'T.vectorized({tk})', 'serial': f'T.serial({tk})', 'unroll': f'T.unroll({tk})'}
        if params['ktail'] or plan['n'] % bn:
            a_load = f'T.if_then_else({index} < {k}, A[{index}], T.cast(0, "{dt}"))'
            b_load = f'T.if_then_else({index} < {k} and {row} < {n}, B[{row}, {index}], T.cast(0, "{dt}"))'
        else:
            a_load, b_load = f'A[{index}]', f'B[{row}, {index}]'
        if params['acc'] == 'var':
            acc_decl, acc_ref = ['acc = T.alloc_var("float32")', 'acc = 0'], 'acc'
        else:
            acc_decl, acc_ref = ['acc = T.alloc_local((1,), "float32")', 'T.clear(acc)'], 'acc[0]'
        body = ids + [f'Al = T.alloc_local(({tk},), "{dt}")', f'Bl = T.alloc_local(({tk},), "{dt}")'] + acc_decl + [
            f'for kb in T.serial(T.ceildiv({k}, {block_k})):',
            f'    for e in {loop[params["load"]]}:',
            f'        Al[e] = {a_load}',
            f'        Bl[e] = {b_load}',
            f'    for e in T.serial({tk}):',
            f'        {acc_ref} += {conv("Al[e]")} * {conv("Bl[e]")}']
        guard = f'if {row} < {n}:'
        if params['red'] == 'atomic':
            body += [f'Cs = T.alloc_shared(({bn},), "float32")',
                     'if tk == 0:', '    Cs[tn] = 0', 'T.sync_threads()',
                     f'T.atomic_add(Cs[tn], {acc_ref})', 'T.sync_threads()',
                     'if tk == 0:', f'    {guard}', f'        C[{row}] = T.cast(Cs[tn], "{out_t}")']
        elif params['red'] == 'tree':
            body += [f'Ps = T.alloc_shared(({rt}, {bn}), "float32")', f'Ps[tk, tn] = {acc_ref}', 'T.sync_threads()']
            step = rt // 2
            while step >= 1:
                body += [f'if tk < {step}:', f'    Ps[tk, tn] = Ps[tk, tn] + Ps[tk + {step}, tn]', 'T.sync_threads()']
                step //= 2
            body += ['if tk == 0:', f'    {guard}', f'        C[{row}] = T.cast(Ps[0, tn], "{out_t}")']
        else:  # allreduce over threadIdx.y
            body += ['red = T.alloc_local((1,), "float32")',
                     'with T.attr(T.comm_reducer(lambda x, y: x + y, [T.cast(0, "float32")]), "reduce_scope", '
                     'T.reinterpret(T.uint64(0), dtype="handle")):',
                     f'    T.evaluate(T.tvm_thread_allreduce(T.uint32(1), {acc_ref}, True, red[0], tk, dtype="handle"))',
                     'if tk == 0:', f'    {guard}', f'        C[{row}] = T.cast(red[0], "{out_t}")']
        return self._wrap(signature, kernel, body, None)

    @staticmethod
    def _wrap(signature, kernel, body, threads):
        inner = '\n'.join('                ' + line for line in body)
        return f'''def build(threads, configs):
    @tilelang.jit(pass_configs=configs)
    def kern():
        @T.prim_func
        def main({signature}):
            with {kernel}:
{inner}
        return main
    return kern()


_KERNELS = {{}}


def launch(A, B, out, options):
    key = repr(sorted(options.get('pass_configs', {{}}).items()))
    if key not in _KERNELS:
        _KERNELS[key] = build({threads if threads is not None else None!r}, options.get('pass_configs'))
    _KERNELS[key](A, B, out)'''
