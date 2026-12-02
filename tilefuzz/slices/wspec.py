"""Hand-written warp specialization with mbarriers (TileLang).

TileLang's examples/warp_specialize (and the flashmla kernel there) split a
block's threads into warp groups by hand: `with T.ws(i):` scopes code to
warp group i, `T.alloc_barrier` allocates mbarriers with an arrive count,
and the groups hand shared-memory tiles to each other with
`T.barrier_arrive` / `T.barrier_wait(bar, parity)` (or the
`T.mbarrier_arrive` / `T.mbarrier_wait_parity` spelling over a barrier
list), the producer filling them with `T.copy` or with `T.tma_copy(...,
barrier=...)`. The automatic warp-specialization pass (cfg_pass auto_ws)
derives such code; no other slice writes it, so the user-facing ws/mbarrier
lowering (barrier allocation and init, parity phases, TMA expect-tx,
fence/proxy insertion, the pipeline planner seeing ws scopes) is untested.

A program is one GEMM C = A @ B in one of the example forms:
- handoff: one shared buffer pair; the producer group waits for
  `done`, fills the buffers and arrives on `ready`; the consumer waits for
  `ready`, runs T.gemm and arrives on `done` (copy_0_gemm_1, copy_1_gemm_0,
  softpipe_stage2 with T.Pipelined num_stages);
- ring: `stages` buffer slots with full/empty mbarriers in one
  T.alloc_barrier list and explicit parities (barrierpipe_stage2);
- split: no barriers; A is copied by the whole block and each group copies
  its half of B and multiplies it into its half of C (copy_gemm_0_1).
Knobs vary which group produces, the copy (T.copy / T.tma_copy), the loop
(T.Pipelined / T.serial / range), the dtype, tiles, B's orientation, the
epilogue and where the accumulator is cleared.

mbarriers need sm_90, so programs target sm90 (compiled by nvcc to a cubin)
or sm100/sm120 (lowered): legalization moves every other target to sm90.
The oracle is the compiler not failing on a valid
program. Inputs are small integers and the reference is exact, so the
comparison is bit for bit wherever the kernel does execute.
"""
from .base import GUARD, IMPORTS, Slice, launch_options
from .dtypes import DTYPES

WS_TARGETS = ('sm90', 'sm100', 'sm120')
EXACT = {'f32': 2 ** 24, 'f16': 2048, 'bf16': 256}


class WspecSlice(Slice):
    name = 'wspec'
    backends = ('tilelang',)
    SIMPLEST = {'form': 'handoff', 'copy': 'tma', 'loop': 'pipelined', 'stages': 0, 'dt': 'f16', 'prod': 1,
                'trans_b': 0, 'epi': 'copy', 'clear': 'ws', 'bm': 128, 'bn': 128, 'bk': 64}

    def space(self, backend):
        space = {'form': ('handoff', 'ring', 'split'), 'copy': ('tma', 'copy'),
                 'loop': ('pipelined', 'serial', 'range'), 'stages': (0, 2, 3, 1),
                 'dt': ('f16', 'bf16', 'f32', 'f8e4'), 'out_dt': ('f32', 'f16', 'bf16'),
                 'prod': (1, 0), 'trans_b': (0, 1), 'epi': ('copy', 'shared', 'par'),
                 'clear': ('ws', 'all'), 'spell': ('barrier', 'mbarrier'),
                 'bm': (128, 64), 'bn': (128, 64, 256), 'bk': (64, 32, 128),
                 'mt': (2, 1, 3), 'nt': (1, 2), 'kt': (4, 1, 2, 7)}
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
        if params['cfg_target'] not in WS_TARGETS:
            params['cfg_target'] = 'sm90'  # mbarriers and T.ws need sm_90 or newer
        dt = params['dt']
        if dt == 'f8e4':
            # fp8 wgmma takes a K-major B only: B is spelled (N, K)
            params['trans_b'] = 1
            params['bk'] = max(params['bk'], 64)
        if dt == 'f32':
            params['bk'] = min(max(params['bk'], 32), 64)
        if params['form'] == 'split':
            params['bn'] = max(params['bn'], 128)  # each group's half is at least 64 wide
            params['spell'] = 'barrier'
            params['prod'] = 1
            params['copy'] = 'copy'  # no barrier to complete a TMA copy on
        else:
            params['bn'] = min(params['bn'], 128)
        if params['form'] == 'ring':
            params['loop'] = 'range' if params['loop'] == 'pipelined' else params['loop']
            params['stages'] = max(params['stages'], 2)
        else:
            params['spell'] = 'barrier'
        if params['loop'] != 'pipelined' and params['form'] != 'ring':
            params['stages'] = 0
        size = DTYPES[dt].bits // 8
        slots = params['stages'] if params['form'] == 'ring' else 1
        while True:
            smem = slots * (params['bm'] + params['bn']) * params['bk'] * size
            if params['epi'] == 'shared':
                smem += params['bm'] * params['bn'] * 4
            if smem <= 160 * 1024:
                break
            if params['form'] == 'ring' and slots > 2:
                slots -= 1
                params['stages'] = slots
            elif params['bk'] > 32 and not (dt == 'f8e4' and params['bk'] <= 64):
                params['bk'] //= 2
            elif params['epi'] == 'shared':
                params['epi'] = 'copy'
            else:
                params['bn'] = 64 if params['form'] != 'split' else 128
                params['bm'] = 64
                break
        k = params['kt'] * params['bk']
        out = params['out_dt']
        acc = 'f32'
        if k * 4 > EXACT[out]:  # values in [-2, 2]: |partial sums| <= 4k
            params['out_dt'] = out = 'f32'
        m, n = params['mt'] * params['bm'], params['nt'] * params['bn']
        return {'backend': backend, 'acc': acc, 'out_dt': out, 'in_dt': dt, 'm': m, 'n': n, 'k': k,
                'pre': [], 'post': [], 'semantics': 'floor'}

    def variants(self, params, backend):
        return [('t256', {'threads': 256, **launch_options(params, backend)})]

    def plan_data(self, params, plan):
        return {key: plan[key] for key in ('m', 'n', 'k', 'out_dt')} | {'trans_b': params['trans_b']}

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
        in_dt = params['dt']
        in_torch, out_torch = DTYPES[in_dt].torch, DTYPES[plan['out_dt']].torch
        b_shape = "(P['n'], P['k'])" if params['trans_b'] else "(P['k'], P['n'])"
        lines = [
            'import sys', 'import torch', IMPORTS[backend], '', SOURCES, '',
            f'PLAN = {self.plan_data(params, plan)!r}', '', self.tilelang_kernel(params, plan), '',
            REFERENCE, '',
            'def main():',
            f'    seed = {seed!r}',
            f"    compile_only = _slice_target({params['cfg_target']!r}, {backend!r}, 'none')",
            '    P = PLAN',
            "    a = _slice_values((P['m'], P['k']), -2, 2, 0, seed, 1)",
            f'    b = _slice_values({b_shape}, -2, 2, 0, seed, 2)',
            "    print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
            '    expected = reference(a, b)',
            f'    A, B = _slice_storage(a, {in_torch!r}), _slice_storage(b, {in_torch!r})',
            f'    for label, options in {self.variants(params, backend)!r}:',
            '        previous = None',
            '        for run in range(2):',
            f"            storage, out = _slice_output((P['m'], P['n']), {out_torch!r}, {GUARD})",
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
            "                raise RuntimeError(f'WRONG RESULT: output canary modified by slice=wspec variant={label}')",
            '            if previous is not None and not torch.equal(_slice_bits(previous), _slice_bits(out)):',
            "                raise RuntimeError(f'WRONG RESULT: repeat determinism of slice=wspec variant={label}')",
            "            _slice_compare(out, expected, f'slice=wspec variant={label}')",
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

    # ---- TileLang -------------------------------------------------------------
    def tilelang_kernel(self, params, plan):
        p = params
        m, n, k = plan['m'], plan['n'], plan['k']
        bm, bn, bk = p['bm'], p['bn'], p['bk']
        dt, out_t = DTYPES[p['dt']].tilelang, DTYPES[plan['out_dt']].tilelang
        trans = p['trans_b']
        prod, cons = p['prod'], 1 - p['prod']
        steps = f'T.ceildiv({k}, {bk})'
        b_shape = (n, k) if trans else (k, n)

        def b_tile(col, width):
            if trans:
                return f'B[{col}:{col} + {width}, ko * {bk}:(ko + 1) * {bk}]'
            return f'B[ko * {bk}:(ko + 1) * {bk}, {col}:{col} + {width}]'

        def copy(src, dst, bar):
            if p['copy'] == 'tma' and bar:
                return f'T.tma_copy({src}, {dst}, barrier={bar})'
            return f'T.copy({src}, {dst})'

        def gemm(a, b, c):
            return f'T.gemm({a}, {b}, {c}, transpose_B={bool(trans)})'

        def loop(stages):
            if p['loop'] == 'pipelined':
                return f'for ko in T.Pipelined({steps}, num_stages={stages}):'
            if p['loop'] == 'serial':
                return f'for ko in T.serial({steps}):'
            return f'for ko in range({steps}):'

        a_src = f'A[by * {bm}:(by + 1) * {bm}, ko * {bk}:(ko + 1) * {bk}]'
        body = []

        def scoped(group, lines):
            body.append(f'with T.ws({group}):')
            body.extend('    ' + line for line in lines)

        def clear(group, frag):
            if p['clear'] == 'ws':
                scoped(group, [f'T.clear({frag})'])
            else:
                body.append(f'T.clear({frag})')

        def store(group, frag, col, width):
            lines = []
            if p['epi'] == 'copy':
                lines.append(f'T.copy({frag}, C[by * {bm}:(by + 1) * {bm}, {col}:{col} + {width}])')
            elif p['epi'] == 'shared':
                lines += [f'T.copy({frag}, {frag}_s)', f'T.copy({frag}_s, C[by * {bm}:(by + 1) * {bm}, {col}:{col} + {width}])']
            else:
                lines += [f'for i, j in T.Parallel({bm}, {width}):',
                          f'    C[by * {bm} + i, {col} + j] = T.cast({frag}[i, j], "{out_t}")']
            scoped(group, lines)

        bs = lambda width: (width, bk) if trans else (bk, width)  # noqa: E731
        col0 = f'bx * {bn}'
        if p['form'] == 'split':
            half = bn // 2
            body += [f'As = T.alloc_shared(({bm}, {bk}), "{dt}")',
                     f'B0 = T.alloc_shared({bs(half)}, "{dt}")', f'B1 = T.alloc_shared({bs(half)}, "{dt}")',
                     f'C0 = T.alloc_fragment(({bm}, {half}), "float32")',
                     f'C1 = T.alloc_fragment(({bm}, {half}), "float32")']
            if p['epi'] == 'shared':
                body += [f'C0_s = T.alloc_shared(({bm}, {half}), "{out_t}")',
                         f'C1_s = T.alloc_shared(({bm}, {half}), "{out_t}")']
            clear(1, 'C1')
            clear(0, 'C0')
            body.append(loop(p['stages']))
            inner = [f'T.copy({a_src}, As)', f'with T.ws(1):',
                     f'    T.copy({b_tile(col0, half)}, B1)', '    ' + gemm('As', 'B1', 'C1'),
                     'with T.ws(0):', f'    T.copy({b_tile(f"{col0} + {half}", half)}, B0)',
                     '    ' + gemm('As', 'B0', 'C0')]
            body += ['    ' + line for line in inner]
            store(1, 'C1', col0, half)
            store(0, 'C0', f'{col0} + {half}', half)
        elif p['form'] == 'handoff':
            body += [f'As = T.alloc_shared(({bm}, {bk}), "{dt}")', f'Bs = T.alloc_shared({bs(bn)}, "{dt}")',
                     f'Cl = T.alloc_fragment(({bm}, {bn}), "float32")',
                     'ready = T.alloc_barrier(arrive_count=128)', 'done = T.alloc_barrier(arrive_count=128)']
            if p['epi'] == 'shared':
                body.append(f'Cl_s = T.alloc_shared(({bm}, {bn}), "{out_t}")')
            clear(cons, 'Cl')
            body.append(loop(p['stages']))
            inner = [f'with T.ws({prod}):', '    T.barrier_wait(done, (ko + 1) % 2)',
                     '    ' + copy(a_src, 'As', 'ready'), '    ' + copy(b_tile(col0, bn), 'Bs', 'ready'),
                     '    T.barrier_arrive(ready)',
                     f'with T.ws({cons}):', '    T.barrier_wait(ready, ko % 2)',
                     '    ' + gemm('As', 'Bs', 'Cl'), '    T.barrier_arrive(done)']
            body += ['    ' + line for line in inner]
            store(cons, 'Cl', col0, bn)
        else:
            ns = p['stages']
            body += [f'As = T.alloc_shared(({ns}, {bm}, {bk}), "{dt}")',
                     f'Bs = T.alloc_shared(({ns},) + {bs(bn)}, "{dt}")',
                     f'Cl = T.alloc_fragment(({bm}, {bn}), "float32")',
                     f'mb = T.alloc_barrier([128, 128] * {ns})']
            if p['epi'] == 'shared':
                body.append(f'Cl_s = T.alloc_shared(({bm}, {bn}), "{out_t}")')
            clear(cons, 'Cl')
            slot = f'ko % {ns}'
            if p['spell'] == 'mbarrier':
                wait = lambda bar, parity: f'T.mbarrier_wait_parity(mbarrier={bar}, parity={parity})'  # noqa: E731
                arrive = lambda bar: f'T.mbarrier_arrive(mbarrier={bar})'  # noqa: E731
            else:
                wait = lambda bar, parity: f'T.barrier_wait({bar}, {parity})'  # noqa: E731
                arrive = lambda bar: f'T.barrier_arrive({bar})'  # noqa: E731
            full, empty = f'mb[{slot}]', f'mb[{slot} + {ns}]'
            b_src = (f'B[bx * {bn}:(bx + 1) * {bn}, ko * {bk}:(ko + 1) * {bk}]' if trans
                     else f'B[ko * {bk}:(ko + 1) * {bk}, bx * {bn}:(bx + 1) * {bn}]')
            body.append(loop(0))
            inner = [f'with T.ws({prod}):', '    ' + wait(empty, f'((ko // {ns}) % 2) ^ 1'),
                     '    ' + copy(a_src, f'As[{slot}, :, :]', full),
                     '    ' + copy(b_src, f'Bs[{slot}, :, :]', full), '    ' + arrive(full),
                     f'with T.ws({cons}):', '    ' + wait(full, f'(ko // {ns}) % 2'),
                     '    ' + gemm(f'As[{slot}, :, :]', f'Bs[{slot}, :, :]', 'Cl'), '    ' + arrive(empty)]
            body += ['    ' + line for line in inner]
            store(cons, 'Cl', col0, bn)
        inner = '\n'.join('                ' + line for line in body)
        return f'''def build(threads, configs):
    @tilelang.jit(pass_configs=configs)
    def kern():
        @T.prim_func
        def main(A: T.Tensor(({m}, {k}), "{dt}"), B: T.Tensor({b_shape}, "{dt}"),
                 C: T.Tensor(({m}, {n}), "{out_t}")):
            with T.Kernel(T.ceildiv({n}, {bn}), T.ceildiv({m}, {bm}), threads=threads) as (bx, by):
{inner}
        return main
    return kern()


_KERNELS = {{}}


def launch(A, B, out, options):
    key = (options['threads'], repr(sorted(options.get('pass_configs', {{}}).items())))
    if key not in _KERNELS:
        _KERNELS[key] = build(options['threads'], options.get('pass_configs'))
    _KERNELS[key](A, B, out)'''


REFERENCE = '''def reference(a, b):
    """Exact product in float64 (small integers)."""
    bb = b.T if PLAN['trans_b'] else b
    return a.double() @ bb.double()'''
