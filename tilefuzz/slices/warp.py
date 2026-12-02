"""Warp-level programming: shuffles, warp reductions and votes per lane.

TileLang's examples (deep_select, kpool, hadamard_transform, the topk and
norm kernels) and testing/python/language/test_tilelang_language_warp_*
move values between the lanes of a warp with T.shfl_xor / shfl_down /
shfl_up / shfl_sync (optionally over sub-warp segments of `width` lanes),
reduce them with T.warp_reduce_* and vote with T.any_sync / all_sync /
ballot_sync, or T.ballot (the full warp, no mask). 2026-11-28: deep_select
also votes over the whole block, T.syncthreads_or / syncthreads_and /
syncthreads_count (a barrier that returns the vote; ops bor / band /
bcount, over the `threads` threads of one iteration). No tile slice names
a lane, so the lowering of these intrinsics, of their dtype overloads
(16-bit floats, 8/16/64-bit integers) and of the shuffle-based patterns
written by hand (butterfly reduction, Kogge-Stone inclusive scan) is
reached only here.

Every thread handles `per` elements, one per iteration, at index
((bx * per + it) * threads + tx): consecutive groups of 32 elements are the
lanes of one warp, so the reference applies the same lane permutations and
reductions to the flat input viewed as (-1, 32). All lanes take part in
every shuffle (a tail element loads 0 instead of skipping the shuffle), as
the full-warp mask requires. Inputs are small integers and the bound of
every intermediate is tracked, so the reference is exact.
"""
import math

from .base import GUARD, HIP_TARGETS, IMPORTS, Slice, launch_options
from .dtypes import DTYPES

DTS = ('f32', 'i32', 'f16', 'bf16', 'f64', 'i64', 'i16', 'i8')
VALUES = {'small': (-2, 2), 'unit': (-1, 1), 'nonneg': (0, 3)}
SHUFFLES = ('xor', 'down', 'up', 'idx', 'rot')
REDUCTIONS = ('wsum', 'wmax', 'wmin', 'wand', 'wor')
PATTERNS = ('bfly', 'scan')
VOTES = ('any', 'all', 'ballot', 'ballot0')
BLOCK_VOTES = ('bor', 'band', 'bcount')   # __syncthreads_or / _and / _count
OPS = SHUFFLES + REDUCTIONS + PATTERNS + VOTES + BLOCK_VOTES
# largest integer magnitude every value up to which is exact in the type
EXACT = {'f16': 2048, 'bf16': 256, 'f32': 2 ** 24, 'f64': 2 ** 53, 'i8': 127, 'i16': 32767,
         'i32': 2 ** 31 - 1, 'i64': 2 ** 63 - 1}
PROMOTE = {'i8': 'i16', 'i16': 'i32', 'i32': 'i64', 'f16': 'f32', 'bf16': 'f32', 'f32': 'f64'}
BALLOT_MASK = 127  # a 7-bit field of the ballot word: exact in every dtype


def bound(params):
    """Largest magnitude of any intermediate value of the op chain."""
    lo, hi = VALUES[params['values']]
    mag = worst = max(abs(lo), abs(hi))
    for i in (1, 2, 3):
        op, w = params[f'op{i}'], params[f'w{i}']
        if op == 'wsum':
            mag *= 32
        elif op in PATTERNS:
            mag *= w
        elif op in ('wand', 'wor'):
            mag = 1 << max(1, math.ceil(math.log2(mag + 1)))
        elif op in ('any', 'all', 'bor', 'band'):
            mag = 1
        elif op in ('ballot', 'ballot0'):
            mag = BALLOT_MASK
        elif op == 'bcount':
            mag = params['threads']
        worst = max(worst, mag)
    return worst


class WarpSlice(Slice):
    name = 'warp'
    backends = ('tilelang',)
    SIMPLEST = {'op1': 'xor', 'op2': 'none', 'op3': 'none', 'dt': 'f32', 'threads': 32, 'per': 1,
                'blocks': 1, 'tail': 0, 'hold': 'var', 'syncw': 0, 'lane': 'mod'}

    def space(self, backend):
        space = {'op1': OPS, 'op2': ('none',) + OPS, 'op3': ('none',) + OPS, 'dt': DTS,
                 'values': tuple(VALUES), 'threads': (128, 64, 256, 32, 96),
                 'per': (1, 2, 4), 'loop': ('serial', 'unroll'), 'blocks': (4, 1, 7), 'tail': (0, 1),
                 'hold': ('var', 'local', 'expr'), 'syncw': (0, 1), 'lane': ('mod', 'lane_idx'),
                 'thr': (0, 1, -1)}
        for i in (1, 2, 3):
            space[f'd{i}'] = (1, 2, 4, 8, 16, 0, 3, 5, 31)
            space[f'w{i}'] = (32, 16, 8, 4, 2)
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
        if params['op2'] == 'none':
            params['op3'] = 'none'
        integer = DTYPES[params['dt']].kind == 'int'
        for i in (1, 2, 3):
            op = params[f'op{i}']
            if op in ('wand', 'wor') and not integer:
                params[f'op{i}'] = op = {'wand': 'wmin', 'wor': 'wmax'}[op]
            w = params[f'w{i}']
            if op in SHUFFLES or op in PATTERNS:
                if op in ('xor', 'down', 'up', 'idx') and params[f'd{i}'] >= w:
                    params[f'd{i}'] = 1 if w > 1 else 0
            else:
                params[f'w{i}'] = 32
            if op in ('ballot', 'ballot0'):
                if params[f'd{i}'] not in (0, 8, 16, 24):
                    params[f'd{i}'] = 0
            elif op not in SHUFFLES:
                params[f'd{i}'] = 1
            if op == 'none':
                params[f'w{i}'] = 32
        if not any(params[f'op{i}'] in VOTES + BLOCK_VOTES for i in (1, 2, 3)):
            params['thr'] = 0
        if params['per'] == 1:
            params['loop'] = 'serial'
        if params.get('cfg_target') in HIP_TARGETS:
            # the HIP code generator has no rule for tl.get_lane_idx (an
            # "Unresolved call", known as tl_unresolved_intrinsic)
            params['lane'] = 'mod'
        while bound(params) > EXACT[params['dt']]:
            params['dt'] = PROMOTE[params['dt']]
        n = self.extent(params)
        return {'backend': backend, 'n': n, 'in_dt': params['dt'], 'out_dt': params['dt'],
                'slots': params['blocks'] * params['per'] * params['threads'],
                'pre': [], 'post': [], 'semantics': 'floor'}

    @staticmethod
    def extent(params):
        slots = params['blocks'] * params['per'] * params['threads']
        return slots - params['threads'] // 2 - 3 if params['tail'] else slots

    def variants(self, params, backend):
        return [(f't{params["threads"]}', launch_options(params, backend))]

    def chain(self, params):
        # a block vote spans the `threads` consecutive elements of one iteration: its group width
        return [(params[f'op{i}'], params[f'd{i}'], params['threads'] if params[f'op{i}'] in BLOCK_VOTES
                 else params[f'w{i}']) for i in (1, 2, 3) if params[f'op{i}'] != 'none']

    def plan_data(self, params, plan):
        return {'n': plan['n'], 'slots': plan['slots'], 'dt': params['dt'], 'thr': params['thr'],
                'chain': self.chain(params)}

    def emit(self, program, config):
        params = dict(program.params)
        plan = self.legalize(params, program.backend)
        if params != program.params:
            raise ValueError('slice program parameters are not legalized')
        from .runtime import SOURCES
        seed = config.input_seed if config is not None else 0
        lo, hi = VALUES[params['values']]
        torch_dt = DTYPES[params['dt']].torch
        n = plan['n']
        lines = [
            'import sys', 'import torch', IMPORTS['tilelang'], '', SOURCES, '', REFERENCE, '',
            f'PLAN = {self.plan_data(params, plan)!r}', '', self.tilelang_kernel(params, plan), '',
            'def reference(x):',
            "    return _warp_reference(x, PLAN['slots'], PLAN['chain'], PLAN['thr'])",
            '',
            'def main():',
            f'    seed = {seed!r}',
            f"    compile_only = _slice_target({params.get('cfg_target', 'native')!r}, 'tilelang', 'none')",
            f'    x = _slice_values(({n},), {lo}, {hi}, 0, seed, 1)',
            "    print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
            '    expected = reference(x)',
            f'    X = _slice_storage(x, {torch_dt!r})',
            f'    for label, options in {self.variants(params, "tilelang")!r}:',
            '        previous = None',
            '        for run in range(2):',
            f'            storage, out = _slice_output(({n},), {torch_dt!r}, {GUARD})',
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
            "                raise RuntimeError(f'WRONG RESULT: output canary modified by slice=warp variant={label}')",
            '            if previous is not None and not torch.equal(_slice_bits(previous), _slice_bits(out)):',
            "                raise RuntimeError(f'WRONG RESULT: repeat determinism of slice=warp variant={label}')",
            "            _slice_compare(out, expected, f'slice=warp variant={label}')",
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
        n, dt = plan['n'], DTYPES[params['dt']].tilelang
        th, per, blocks = params['threads'], params['per'], params['blocks']
        hold = params['hold']
        zero = f'T.cast(0, "{dt}")'
        one = f'T.cast(1, "{dt}")'
        body = ['tx = T.get_thread_binding(0)',
                'lane = tx % 32' if params['lane'] == 'mod' else 'lane = T.get_lane_idx(32)']
        if hold == 'var':
            body += [f'v = T.alloc_var("{dt}")']
        elif hold == 'local':
            body += [f'vl = T.alloc_local((1,), "{dt}")']
        loop = f'T.unroll({per})' if params['loop'] == 'unroll' else f'T.serial({per})'
        body += [f'for it in {loop}:', f'    idx = (bx * {per} + it) * {th} + tx']
        load = f'T.if_then_else(idx < {n}, X[idx], {zero})' if plan['n'] < plan['slots'] else 'X[idx]'
        steps = []
        counter = [0]

        def name():
            counter[0] += 1
            return f't{counter[0]}'

        # `cur` is the expression of the current value; `assign(expr)` makes
        # it the new current value in the chosen storage.
        state = {'cur': None}

        def assign(expr):
            if hold == 'var':
                steps.append(f'v = {expr}')
                state['cur'] = 'v'
            elif hold == 'local':
                steps.append(f'vl[0] = {expr}')
                state['cur'] = 'vl[0]'
            else:
                fresh = name()
                steps.append(f'{fresh} = {expr}')
                state['cur'] = fresh

        assign(load)
        thr = params['thr']
        for index, (op, d, w) in enumerate(self.chain(params)):
            if index and params['syncw']:
                steps.append('T.sync_warp()')
            cur = state['cur']
            if op == 'xor':
                assign(f'T.shfl_xor({cur}, {d}, {w})')
            elif op == 'down':
                assign(f'T.shfl_down({cur}, {d}, {w})')
            elif op == 'up':
                assign(f'T.shfl_up({cur}, {d}, {w})')
            elif op == 'idx':
                assign(f'T.shfl_sync({cur}, {d}, {w})')
            elif op == 'rot':
                assign(f'T.shfl_sync({cur}, (lane + {d}) % {w}, {w})')
            elif op in REDUCTIONS:
                kind = {'wsum': 'sum', 'wmax': 'max', 'wmin': 'min', 'wand': 'bitand', 'wor': 'bitor'}[op]
                assign(f'T.warp_reduce_{kind}({cur})')
            elif op == 'bfly':
                offset = w // 2
                while offset >= 1:
                    assign(f'{state["cur"]} + T.shfl_xor({state["cur"]}, {offset}, {w})')
                    offset //= 2
            elif op == 'scan':
                offset = 1
                while offset < w:
                    t = name()
                    steps.append(f'{t} = T.shfl_up({state["cur"]}, {offset}, {w})')
                    assign(f'T.if_then_else(lane % {w} >= {offset}, {state["cur"]} + {t}, {state["cur"]})')
                    offset *= 2
            elif op in ('any', 'all'):
                assign(f'T.if_then_else(T.{op}_sync({cur} > T.cast({thr}, "{dt}")) != 0, {one}, {zero})')
            elif op in ('bor', 'band'):
                fn = 'syncthreads_or' if op == 'bor' else 'syncthreads_and'
                assign(f'T.if_then_else(T.{fn}({cur} > T.cast({thr}, "{dt}")) != 0, {one}, {zero})')
            elif op == 'bcount':
                assign(f'T.cast(T.syncthreads_count({cur} > T.cast({thr}, "{dt}")), "{dt}")')
            else:  # ballot / ballot0: a 7-bit field of the warp's predicate word
                # through int32: a direct uint64 -> half/bfloat16 cast is the
                # known nvcc rejection tl_int64_to_half_nvcc (#9)
                vote = 'ballot_sync' if op == 'ballot' else 'ballot'
                assign(f'T.cast(T.cast((T.{vote}({cur} > T.cast({thr}, "{dt}")) >> T.uint64({d})) '
                       f'& T.uint64({BALLOT_MASK}), "int32"), "{dt}")')
        body += ['    ' + s for s in steps]
        body += [f'    if idx < {n}:', f'        Y[idx] = {state["cur"]}']
        signature = f'X: T.Tensor(({n},), "{dt}"), Y: T.Tensor(({n},), "{dt}")'
        kernel = f'T.Kernel({blocks}, threads={th}) as bx'
        inner = '\n'.join('                ' + line for line in body)
        return f'''def build(configs):
    @tilelang.jit(pass_configs=configs)
    def kern():
        @T.prim_func
        def main({signature}):
            with {kernel}:
{inner}
        return main
    return kern()


_KERNELS = {{}}


def launch(X, out, options):
    key = repr(sorted(options.get('pass_configs', {{}}).items()))
    if key not in _KERNELS:
        _KERNELS[key] = build(options.get('pass_configs'))
    _KERNELS[key](X, out)'''


# Lane semantics of the CUDA intrinsics (__shfl_*_sync with a segment width,
# __reduce/butterfly, __any/__all/__ballot_sync) over warps of 32 lanes.
REFERENCE = r'''
def _warp_step(g, op, d, w, thr):
    import torch
    l = torch.arange(32)
    if op in ('xor', 'down', 'up', 'idx', 'rot'):
        if op == 'xor':
            src = l ^ d
        elif op == 'down':
            src = torch.where(l % w + d < w, l + d, l)
        elif op == 'up':
            src = torch.where(l % w >= d, l - d, l)
        elif op == 'idx':
            src = (l // w) * w + d % w
        else:
            src = (l // w) * w + (l % w + d) % w
        return g[:, src]
    if op == 'wsum':
        return g.sum(1, keepdim=True).expand(-1, 32)
    if op == 'wmax':
        return g.max(1, keepdim=True).values.expand(-1, 32)
    if op == 'wmin':
        return g.min(1, keepdim=True).values.expand(-1, 32)
    if op in ('wand', 'wor'):
        ints = g.to(torch.int64)
        acc = ints[:, :1]
        for i in range(1, 32):
            acc = (acc & ints[:, i:i + 1]) if op == 'wand' else (acc | ints[:, i:i + 1])
        return acc.double().expand(-1, 32)
    if op == 'bfly':
        return g.reshape(-1, 32 // w, w).sum(2, keepdim=True).expand(-1, 32 // w, w).reshape(-1, 32)
    if op == 'scan':
        return g.reshape(-1, 32 // w, w).cumsum(2).reshape(-1, 32)
    pred = g > thr
    if op in ('bor', 'band', 'bcount'):   # w: the threads of the block
        b = pred.reshape(-1, w)
        if op == 'bor':
            r = b.any(1, keepdim=True)
        else:
            r = b.all(1, keepdim=True) if op == 'band' else b.sum(1, keepdim=True)
        return r.double().expand(-1, w).reshape(-1, 32)
    if op == 'any':
        return pred.any(1, keepdim=True).double().expand(-1, 32)
    if op == 'all':
        return pred.all(1, keepdim=True).double().expand(-1, 32)
    bits = (pred.long() << l).sum(1, keepdim=True)
    return ((bits >> d) & 127).double().expand(-1, 32)


def _warp_reference(x, slots, chain, thr):
    """Apply the op chain to x padded with zeros to whole warps."""
    import torch
    g = torch.zeros(slots, dtype=torch.float64)
    g[:x.numel()] = x
    g = g.reshape(-1, 32)
    for op, d, w in chain:
        g = _warp_step(g, op, d, w, thr).contiguous()
    return g.reshape(-1)[:x.numel()]
'''
