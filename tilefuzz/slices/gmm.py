"""Grouped matrix multiplication with runtime group offsets (TileLang, Triton).

TileLang's examples/grouped_gemm (the MoE pattern; also fusedmoe and
deepseek_v4) multiplies G row groups of A, of different sizes, each by its
own B[g]. The group sizes live in device tensors: every program finds its
group at run time (a scan of the padded group offsets into a T.alloc_var,
or a per-block table), derives an unaligned row start from the offsets,
copies A tiles from that dynamic start (T.copy of a slice whose origin is a
runtime value), indexes B by the runtime group, and stores only the rows
that belong to its group. No other slice reads indices from memory to
address tiles: their offsets are compile-time or grid-derived.

A program fixes the group sizes (aligned, ragged, tiny, with empty groups),
K, N and the tiling. The group lookup is the example's scan over padded
offsets (Python range, T.serial or T.unroll; tl.static_range in Triton) or
a table indexed by the block; B is (G, K, N) or transposed (G, N, K); the
tile is stored by a guarded element loop, directly or through shared
memory. Triton writes the same kernel with scalar loads, masked tile loads
and tl.dot.

Inputs are small integers and every partial sum is an integer the
accumulator and the output dtype hold exactly, so the float64 reference is
exact and the comparison is bit for bit; rows of A outside every group do
not exist, so a store outside its group overwrites another group's rows
and is caught.
"""
from .base import (CUTILE_OPT_LEVELS, GUARD, HIP_TARGETS, IMPORTS, Slice, launch_options, legalize_cutile_configs,
                   pair_variants)
from .dtypes import DTYPES
from .gemm import mma_k_min, warp_partition

VALUES = {'small': (-2, 2), 'unit': (-1, 1), 'nonneg': (0, 3)}
EXACT = {'f32': 2 ** 24, 'f16': 2048, 'bf16': 256, 'i32': 2 ** 31 - 1}
# Group sizes of a program for row tile bm: aligned, ragged, tiny, with
# empty groups (also first and last), a single group.
SIZES = {'ragged': lambda b: [b + 3, 1, 2 * b - 5], 'aligned': lambda b: [b, 2 * b],
         'empty': lambda b: [5, 0, b + 7], 'tiny': lambda b: [1, 2, 3, 1],
         'edges': lambda b: [0, b - 1, 0], 'one': lambda b: [2 * b + 1]}


def groups(params):
    """(sizes, offsets, padded offsets, block -> group table, row blocks)."""
    bm = params['bm']
    sizes = SIZES[params['sizes']](bm)
    offsets, padded, table = [], [], []
    row = pad = 0
    for g, size in enumerate(sizes):
        offsets.append(row)
        padded.append(pad)
        blocks = -(-size // bm)
        table += [g] * blocks
        row += size
        pad += blocks * bm
    return sizes, offsets, padded, table, len(table)


class GmmSlice(Slice):
    name = 'gmm'
    backends = ('tilelang', 'triton', 'cutile')
    SIMPLEST = {'sizes': 'aligned', 'lookup': 'scan', 'trans_b': 0, 'epi': 'par', 'k': 64, 'n': 64,
                'loop': 'pipelined', 'dt': 'f16', 'values': 'small'}

    def space(self, backend):
        space = {'dt': ('f16', 'bf16', 'f32', 'i8'), 'out_dt': ('f32', 'f16', 'bf16', 'i32'),
                 'values': tuple(VALUES), 'sizes': tuple(SIZES), 'lookup': ('scan', 'table'),
                 'k': (64, 32, 48, 128), 'n': (64, 32, 48, 96),
                 'bm': (64, 32, 16, 128), 'bn': (64, 32, 16), 'bk': (32, 16, 64),
                 'trans_b': (0, 1), 'loop': ('pipelined', 'serial'), 'stages': (2, 0, 1, 3)}
        if backend == 'tilelang':
            space.update({'scan': ('range', 'serial', 'unroll'), 'epi': ('par', 'shared'),
                          'policy': ('Square', 'FullRow', 'FullCol'),
                          'threads': (128, 64, 256), 'threads2': (128, 64, 256), 'pair': (0, 1)})
        elif backend == 'cutile':
            # A rows at a runtime offset come through ct.gather (ct.load
            # addresses whole tiles), B through ct.load at the runtime group;
            # rows outside the group are masked on load and sent out of
            # bounds on ct.scatter. dt has no i8 (no integer ct.mma here).
            space.update({'dt': ('f16', 'bf16', 'f32'), 'out_dt': ('f32', 'f16', 'bf16'),
                          'scan': ('range', 'static'), 'amask': ('mask', 'where'), 'acc': ('arg', 'plus'),
                          'opt': CUTILE_OPT_LEVELS, 'opt2': CUTILE_OPT_LEVELS, 'pair': (0, 1)})
            space.pop('loop'), space.pop('stages')
        else:
            space.update({'acc': ('arg', 'plus'), 'warps': (4, 1, 2, 8), 'warps2': (4, 1, 2, 8), 'pair': (0, 1)})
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
        target = params['cfg_target']
        hip = target in HIP_TARGETS
        dt = params['dt']
        if backend == 'tilelang':
            if dt in ('f32', 'bf16') and target == 'sm75':
                params['dt'] = dt = 'f16'  # tf32 and bf16 MMA need sm_80
            params['bk'] = max(params['bk'], mma_k_min(dt))
            if params['lookup'] == 'table':
                params['scan'] = 'range'  # no scan loop to spell
        elif backend == 'cutile':
            legalize_cutile_configs(params)
            if params['lookup'] == 'table':
                params['scan'] = 'range'
        else:
            params['bk'] = max(params['bk'], 32 if dt == 'i8' else 16)
        if params.get('loop') == 'serial':
            params['stages'] = 0
        acc = 'i32' if dt == 'i8' else 'f32'
        lo, hi = VALUES[params['values']]
        bound = params['k'] * max(abs(lo), abs(hi)) ** 2
        if params['out_dt'] == 'i32' and acc != 'i32':
            params['out_dt'] = 'f32'
        if acc == 'i32':
            params['out_dt'] = 'i32'
        if bound > EXACT[params['out_dt']]:
            params['out_dt'] = acc
        if backend == 'tilelang':
            width = 64 if hip else 32

            def partitioned(threads):
                # CDNA MFMA tiles are 16 wide (see dynshape)
                if threads < width:
                    return False
                bn = params['bn'] // 2 if hip else params['bn']
                return warp_partition(params['bm'], bn, threads // width, params['policy']) and (
                    not hip or params['bn'] % 16 == 0)
            if not any(partitioned(t) for t in (128, 64, 256)):
                params['policy'] = 'Square'
            if not any(partitioned(t) for t in (128, 64, 256)):
                params['bm'], params['bn'] = 64, 64
            for knob in ('threads', 'threads2'):
                if not partitioned(params[knob]):
                    params[knob] = next(t for t in (128, 64, 256) if partitioned(t))
        size = DTYPES[dt].bits // 8
        per_stage = (params['bm'] + params['bn']) * params['bk'] * size
        while params.get('stages', 0) > 1 and per_stage * params['stages'] > 96 * 1024:
            params['stages'] -= 1
        pair_variants(params, backend)
        sizes, offsets, padded, table, blocks = groups(params)
        return {'backend': backend, 'acc': acc, 'out_dt': params['out_dt'], 'in_dt': dt, 'sizes': sizes,
                'offsets': offsets, 'padded': padded, 'table': table, 'blocks': blocks, 'rows': sum(sizes),
                'pre': [], 'post': [], 'semantics': 'floor'}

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
        return {'k': params['k'], 'n': params['n'], 'trans_b': params['trans_b'], 'out_dt': plan['out_dt'],
                **{key: plan[key] for key in ('sizes', 'offsets', 'padded', 'table', 'blocks', 'rows')}}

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
        lo, hi = VALUES[params['values']]
        in_torch, out_torch = DTYPES[params['dt']].torch, DTYPES[plan['out_dt']].torch
        b_shape = "(len(P['sizes']), P['n'], P['k'])" if params['trans_b'] else "(len(P['sizes']), P['k'], P['n'])"
        lines = [
            'import sys', 'import torch', IMPORTS[backend], '', SOURCES, '',
            f'PLAN = {self.plan_data(params, plan)!r}', '', self.kernel_source(params, plan, backend), '',
            REFERENCE, '',
            'def main():',
            f'    seed = {seed!r}',
            f"    compile_only = _slice_target({params.get('cfg_target', 'native')!r}, {backend!r}, "
            f"{params.get('cfg_amd', 'none')!r})",
            '    P = PLAN',
            f"    a = _slice_values((P['rows'], P['k']), {lo}, {hi}, 0, seed, 1)",
            f'    b = _slice_values({b_shape}, {lo}, {hi}, 0, seed, 2)',
            "    print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
            '    expected = reference(a, b)',
            f'    A, B = _slice_storage(a, {in_torch!r}), _slice_storage(b, {in_torch!r})',
            "    index = [torch.tensor(P[key] or [0], dtype=torch.int32, device='cuda')"
            " for key in ('sizes', 'offsets', 'padded', 'table')]",
            f'    for label, options in {self.variants(params, backend)!r}:',
            '        previous = None',
            '        for run in range(2):',
            f"            storage, out = _slice_output((P['rows'], P['n']), {out_torch!r}, {GUARD})",
            "            print(f'TILESMITH_STAGE=execute:{label}:{run}', file=sys.stderr, flush=True)",
            '            try:',
            '                launch(A, B, out, *index, options)',
            '                torch.cuda.synchronize()',
            '            except Exception as exc:',
            '                _slice_reject(exc)',
            '                raise',
            '            if compile_only:',
            '                break',
            f'            guard = torch.cat([storage[:{GUARD}].float(), storage[-{GUARD}:].float()])',
            '            if not bool((guard == 7).all()):',
            "                raise RuntimeError(f'WRONG RESULT: output canary modified by slice=gmm variant={label}')",
            '            if previous is not None and not torch.equal(_slice_bits(previous), _slice_bits(out)):',
            "                raise RuntimeError(f'WRONG RESULT: repeat determinism of slice=gmm variant={label}')",
            "            _slice_compare(out, expected, f'slice=gmm variant={label}')",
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

    # ---- cuTile ---------------------------------------------------------------
    def cutile_kernel(self, params, plan):
        k, n, bm, bn, bk = params['k'], params['n'], params['bm'], params['bn'], params['bk']
        g, rows, blocks = len(plan['sizes']), plan['rows'], plan['blocks']
        out_t = DTYPES[plan['out_dt']].cutile
        steps = -(-k // bk)
        if params['lookup'] == 'table':
            find = ['cur = ct.load(TG, index=bx, shape=())']
        else:
            loop = f'range({g})' if params['scan'] == 'range' else f'ct.static_iter(range({g}))'
            find = ['cur = ct.full((), 0, ct.int32)', f'for i in {loop}:',
                    f'    cur = ct.where(bx * {bm} >= ct.gather(PAD, i), i, cur)']
        if params['trans_b']:
            b_load = [f'    b = ct.load(B, index=(cur, by, kk), shape=(1, {bn}, {bk}), padding_mode=ct.PaddingMode.ZERO)',
                      f'    b = ct.permute(ct.reshape(b, ({bn}, {bk})), (1, 0))']
        else:
            b_load = [f'    b = ct.load(B, index=(cur, kk, by), shape=(1, {bk}, {bn}), padding_mode=ct.PaddingMode.ZERO)',
                      f'    b = ct.reshape(b, ({bk}, {bn}))']
        if params['amask'] == 'mask':
            a_load = ['    a = ct.gather(A, (ar[:, None], cols[None, :]), mask=keep, padding_value=0)']
        else:
            a_load = ['    a = ct.gather(A, (ar[:, None], cols[None, :]), padding_value=0)',
                      f'    a = ct.where(keep, a, ct.full(({bm}, {bk}), 0, a.dtype))']
        dot = ('    acc = ct.mma(a, b, acc)' if params['acc'] == 'arg'
               else f'    acc = acc + ct.mma(a, b, ct.full(({bm}, {bn}), 0, ct.float32))')
        body = ['bx = ct.bid(0)', 'by = ct.bid(1)'] + find + [
                'start = bx * ' + str(bm) + ' - ct.gather(PAD, cur) + ct.gather(OFF, cur)',
                f'live = ct.gather(SZ, cur) + ct.gather(PAD, cur) - bx * {bm}',
                f'r = ct.arange({bm}, dtype=ct.int32)', 'ar = start + r',
                f'acc = ct.full(({bm}, {bn}), 0, ct.float32)',
                f'for kk in range({steps}):',
                f'    cols = kk * {bk} + ct.arange({bk}, dtype=ct.int32)',
                f'    keep = (r[:, None] < live) & (cols[None, :] < {k})'] + a_load + b_load + [dot,
                # rows outside the group go out of bounds: ct.scatter drops them
                f'orow = ct.where(r < live, ar, {rows})',
                f'ocol = by * {bn} + ct.arange({bn}, dtype=ct.int32)',
                f'ct.scatter(O, (orow[:, None], ocol[None, :]), ct.astype(acc, {out_t}))']
        return '\n'.join(['@ct.kernel', 'def kernel(A, B, O, SZ, OFF, PAD, TG):'] + ['    ' + line for line in body] + [
            '', '', 'def launch(A, B, out, sizes, offsets, padded, table, options):',
            f'    _slice_cutile_launch(kernel, ({blocks}, -(-{n} // {bn}), 1), (A, B, out, sizes, offsets, padded, table), options)'])

    # ---- TileLang -------------------------------------------------------------
    def tilelang_kernel(self, params, plan):
        k, n, bm, bn, bk = params['k'], params['n'], params['bm'], params['bn'], params['bk']
        g, rows, blocks = len(plan['sizes']), plan['rows'], plan['blocks']
        dt, out_t = DTYPES[params['dt']].tilelang, DTYPES[plan['out_dt']].tilelang
        acc_t = DTYPES[plan['acc']].tilelang
        trans = params['trans_b']
        b_shape = (g, n, k) if trans else (g, k, n)
        bs_shape = (bn, bk) if trans else (bk, bn)
        b_copy = (f'B[cur, by * {bn}:(by + 1) * {bn}, kk * {bk}:(kk + 1) * {bk}]' if trans
                  else f'B[cur, kk * {bk}:(kk + 1) * {bk}, by * {bn}:(by + 1) * {bn}]')
        if params['lookup'] == 'table':
            find = ['cur = Tg[bx]']
        else:
            loop = {'range': f'range({g})', 'serial': f'T.serial({g})', 'unroll': f'T.unroll({g})'}[params['scan']]
            find = ['cur = 0', f'for i in {loop}:', f'    cur = T.if_then_else(bx * {bm} >= Pad[i], i, cur)']
        loop = (f'T.Pipelined(T.ceildiv({k}, {bk}), num_stages={params["stages"]})'
                if params['loop'] == 'pipelined' else f'T.serial(T.ceildiv({k}, {bk}))')
        body = [f'As = T.alloc_shared(({bm}, {bk}), "{dt}")', f'Bs = T.alloc_shared({bs_shape}, "{dt}")',
                f'Cl = T.alloc_fragment(({bm}, {bn}), "{acc_t}")',
                'cur = T.alloc_var(dtype="int32")', 'start = T.alloc_var(dtype="int32")',
                'live = T.alloc_var(dtype="int32")'] + find + [
                f'start = bx * {bm} - Pad[cur] + Off[cur]',
                f'live = T.max(0, T.min({bm}, Sz[cur] + Pad[cur] - bx * {bm}))',
                'T.clear(Cl)',
                f'for kk in {loop}:',
                f'    T.copy(A[start:start + {bm}, kk * {bk}:(kk + 1) * {bk}], As)',
                f'    T.copy({b_copy}, Bs)',
                f'    T.gemm(As, Bs, Cl, transpose_B={bool(trans)}, policy=T.GemmWarpPolicy.{params["policy"]})']
        if params['epi'] == 'shared':
            body += [f'Cs = T.alloc_shared(({bm}, {bn}), "{out_t}")', 'T.copy(Cl, Cs)',
                     f'for i, j in T.Parallel({bm}, {bn}):',
                     f'    if i < live and by * {bn} + j < {n}:',
                     f'        O[start + i, by * {bn} + j] = Cs[i, j]']
        else:
            body += [f'for i, j in T.Parallel({bm}, {bn}):',
                     f'    if i < live and by * {bn} + j < {n}:',
                     f'        O[start + i, by * {bn} + j] = T.cast(Cl[i, j], "{out_t}")']
        inner = '\n'.join('                ' + line for line in '\n'.join(body).split('\n'))
        nt = max(1, len(plan['table']))
        return f'''def build(threads, configs):
    @tilelang.jit(pass_configs=configs)
    def kern():
        @T.prim_func
        def main(A: T.Tensor(({rows}, {k}), "{dt}"), B: T.Tensor({b_shape}, "{dt}"),
                 O: T.Tensor(({rows}, {n}), "{out_t}"), Sz: T.Tensor(({g},), "int32"),
                 Off: T.Tensor(({g},), "int32"), Pad: T.Tensor(({g},), "int32"), Tg: T.Tensor(({nt},), "int32")):
            with T.Kernel({blocks}, T.ceildiv({n}, {bn}), threads=threads) as (bx, by):
{inner}
        return main
    return kern()


_KERNELS = {{}}


def launch(A, B, out, sizes, offsets, padded, table, options):
    key = (options['threads'], repr(sorted(options.get('pass_configs', {{}}).items())))
    if key not in _KERNELS:
        _KERNELS[key] = build(options['threads'], options.get('pass_configs'))
    _KERNELS[key](A, B, out, sizes, offsets, padded, table)'''

    # ---- Triton ---------------------------------------------------------------
    def triton_kernel(self, params, plan):
        k, n, bm, bn, bk = params['k'], params['n'], params['bm'], params['bn'], params['bk']
        g, blocks = len(plan['sizes']), plan['blocks']
        acc_t = DTYPES[plan['acc']].triton
        out_t = DTYPES[plan['out_dt']].triton
        steps = -(-k // bk)
        loop = (f'tl.range(0, {steps}, num_stages={params["stages"]})' if params['loop'] == 'pipelined'
                else f'tl.static_range(0, {steps})')
        if params['lookup'] == 'table':
            find = ['cur = tl.load(TG + pid)']
        else:
            find = ['cur = 0', f'for i in tl.static_range({g}):',
                    f'    cur = tl.where(pid * {bm} >= tl.load(PAD + i), i, cur)']
        if params['trans_b']:
            b_load = f'    b = tl.load(B + cur * {n * k} + rn[None, :] * {k} + rk[:, None], mask=(rk[:, None] < {k}) & (rn[None, :] < {n}), other=0)'
        else:
            b_load = f'    b = tl.load(B + cur * {k * n} + rk[:, None] * {n} + rn[None, :], mask=(rk[:, None] < {k}) & (rn[None, :] < {n}), other=0)'
        dot = (f'    acc = tl.dot(a, b, acc, out_dtype={acc_t})' if params['acc'] == 'arg'
               else f'    acc += tl.dot(a, b, out_dtype={acc_t})')
        body = ['pid = tl.program_id(0)'] + find + [
                f'start = pid * {bm} - tl.load(PAD + cur) + tl.load(OFF + cur)',
                f'live = tl.load(SZ + cur) + tl.load(PAD + cur) - pid * {bm}',
                f'rows = tl.arange(0, {bm})', 'rm = start + rows',
                f'rn = tl.program_id(1) * {bn} + tl.arange(0, {bn})',
                f'acc = tl.zeros(({bm}, {bn}), dtype={acc_t})',
                f'for kt in {loop}:',
                f'    rk = kt * {bk} + tl.arange(0, {bk})',
                f'    a = tl.load(A + rm[:, None] * {k} + rk[None, :], mask=(rows[:, None] < live) & (rk[None, :] < {k}), other=0)',
                b_load, dot,
                f'tl.store(O + rm[:, None] * {n} + rn[None, :], acc.to({out_t}), mask=(rows[:, None] < live) & (rn[None, :] < {n}))']
        return '\n'.join(['@triton.jit', 'def kernel(A, B, O, SZ, OFF, PAD, TG):'] + ['    ' + line for line in body] + [
            '', '', 'def launch(A, B, out, sizes, offsets, padded, table, options):',
            f'    kernel[({blocks}, -(-{n} // {bn}))](A, B, out, sizes, offsets, padded, table, **options)'])


REFERENCE = '''def reference(a, b):
    """Exact grouped product in float64 (small integers): rows of group g times B[g]."""
    import torch
    P = PLAN
    out = torch.zeros(P['rows'], P['n'], dtype=torch.float64)
    for g, (size, start) in enumerate(zip(P['sizes'], P['offsets'])):
        bg = b[g].T if P['trans_b'] else b[g]
        out[start:start + size] = a[start:start + size] @ bg
    return out'''
