"""Composition: random chains of tile operations, valid by construction.

Csmith-style generators build programs from random sequences of constructs
whose legality is enforced while generating. The other TileLang slices each
isolate one feature; compiler defects in layout inference, buffer planning
and synchronization, however, often need two operations whose layouts or
scopes meet (a GEMM accumulator consumed by a reduction, a reduction result
broadcast back, a scan over a buffer another operation wrote). This slice
chains 2-4 operations taken from TileLang's examples on one (bm, bn) tile
per block:

  gemm     the tile (cast to f16/bf16) times an (bn, bn) weight with T.gemm
           (examples/gemm), accumulating into a fresh fragment;
  affine   x * a + b in a T.Parallel loop (examples/elementwise);
  rowsub   x - reduce(x, dim=1) broadcast over the row, reduce = sum or max
           (examples/norm, online_softmax);
  colsub   the same over dim=0 (deepseek_mhc, dsa_hisa);
  cumsum   T.cumsum along either axis (examples/linear_attention, gdn);
  mask     keep the causal lower triangle (examples/flash_attention);
  round    a round trip through f16/bf16 (examples/cast).

Every step names the scope its result lives in (fragment or shared; the
harness copies between scopes as needed), and the result is stored with a
tile copy, a guarded element loop, or a tile T.atomic_add into a zeroed
output (examples/gemm_splitk). Inputs are small integers; legalization
tracks a bound on every intermediate value and drops a step that could
leave the range the dtypes hold exactly, so the float64 reference is exact
and outputs are compared bit for bit.

Triton and cuTile (2026-11-14): the same chain on one (bm, bn) tile per
program, written with each DSL's tile operations (tl.dot / ct.mma,
tl.sum / ct.sum with keepdims, tl.cumsum / ct.cumsum, a tile atomic_add).
After two days of the main campaign, every new TileLang defect kind came
from slices that mix operations, while the single-feature slices of Triton
and cuTile had stopped reaching new lowering features. These two backends
add one step kind:
  relayout a value-preserving round trip through another tile layout
           (Triton: tl.trans twice, a reshape to 1-D and back, tl.join +
           tl.split, tl.permute twice; cuTile: ct.permute twice, a reshape
           to 1-D and back, ct.expand_dims + ct.reshape, ct.transpose
           twice), which makes the compiler convert layouts between steps.
The reference treats it as the identity. There is no scope knob: Triton
and cuTile choose where a tile lives.
"""
from .base import CUTILE_OPT_LEVELS, GUARD, HIP_TARGETS, IMPORTS, Slice, launch_options, legalize_cutile_configs
from .dtypes import DTYPES
from .gemm import warp_partition

OPS = ('gemm', 'affine', 'rowsub', 'colsub', 'cumsum', 'mask', 'round', 'none')
TILE_OPS = OPS[:-1] + ('relayout', 'none')  # Triton and cuTile
SCOPES = ('fragment', 'shared')
AFFINE = ((2, 1), (-1, 3), (1, -2), (3, 0))
EXACT = {'f16': 2048, 'bf16': 256, 'f32': 2 ** 24}
STEPS = 4


class ComposeSlice(Slice):
    name = 'compose'
    backends = ('tilelang', 'triton', 'cutile')
    SIMPLEST = {f'op{i}': 'none' for i in range(1, STEPS + 1)}

    def space(self, backend):
        if backend != 'tilelang':
            return self.tile_space(backend)
        space = {'bm': (32, 64, 16), 'bn': (32, 64, 16), 'blocks': (1, 2, 3), 'in_dt': ('f16', 'bf16', 'f32'),
                 'mma_dt': ('f16', 'bf16'), 'out_dt': ('f32', 'f16', 'bf16'), 'values': ('small', 'unit'),
                 'store': ('copy', 'par', 'atomic'), 'load': ('copy', 'par'), 'threads': (128, 64, 256)}
        for i in range(1, STEPS + 1):
            space[f'op{i}'] = OPS
            space[f'scope{i}'] = SCOPES
            space[f'arg{i}'] = (0, 1, 2, 3)
        space.update(self.config_space(backend))
        return space

    def tile_space(self, backend):
        """Triton and cuTile: no scopes; launch width (warps) or optimization
        level (opt) instead of a thread count; load and store spellings of
        each DSL ('mask': a masked load or store that keeps every element;
        'pad': a padded cuTile load; 'atomic': a tile atomic_add into a
        zeroed output)."""
        space = {'bm': (32, 64, 16), 'bn': (32, 64, 16), 'blocks': (1, 2, 3), 'in_dt': ('f16', 'bf16', 'f32'),
                 'mma_dt': ('f16', 'bf16'), 'out_dt': ('f32', 'f16', 'bf16'), 'values': ('small', 'unit')}
        if backend == 'triton':
            space.update({'store': ('copy', 'mask', 'atomic'), 'load': ('copy', 'mask'), 'warps': (4, 1, 2, 8)})
        else:
            space.update({'store': ('copy', 'atomic'), 'load': ('copy', 'pad'), 'opt': CUTILE_OPT_LEVELS})
        for i in range(1, STEPS + 1):
            space[f'op{i}'] = TILE_OPS
            space[f'arg{i}'] = (0, 1, 2, 3)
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
        if backend != 'tilelang':
            return self.legalize_tile(params, backend)
        target = params['cfg_target']
        hip = target in HIP_TARGETS
        bm, bn = params['bm'], params['bn']
        if params['mma_dt'] == 'bf16' and target == 'sm75':
            params['mma_dt'] = 'f16'
        width = 64 if hip else 32
        threads = params['threads']
        # a fragment tile spans the whole block; a gemm needs a warp partition
        # (16-wide N shares per CDNA wavefront)
        def partitioned(t):
            return warp_partition(bm, bn // 2 if hip else bn, t // width, 'Square') and (not hip or bn % 16 == 0)

        def fits(t):
            return (bm * bn) % t == 0 and t >= width
        wants_gemm = any(params[f'op{i}'] == 'gemm' for i in range(1, STEPS + 1))
        order = [threads] + [t for t in (128, 64, 256) if t != threads]
        if wants_gemm and any(fits(t) and partitioned(t) for t in order):
            threads = next(t for t in order if fits(t) and partitioned(t))
        elif not fits(threads):
            threads = next(t for t in order if fits(t))
        gemm_ok = partitioned(threads)
        params['threads'] = threads
        mag = 1 if params['values'] == 'unit' else 2
        bound = mag
        steps = []
        for i in range(1, STEPS + 1):
            op, scope, arg = params[f'op{i}'], params[f'scope{i}'], params[f'arg{i}']
            # canonical argument first: the bound depends on it (sum or max)
            if op == 'mask':
                arg = 0
            elif op in ('cumsum', 'rowsub', 'colsub'):
                arg %= 2
            params[f'arg{i}'] = arg
            after = self.bound_after(op, arg, bound, bn, bm)
            ok = op != 'none' and after <= EXACT['f32'] // 4
            if op == 'gemm':
                ok = ok and gemm_ok and bound <= EXACT[params['mma_dt']]
            if op == 'round':
                ok = ok and bound <= EXACT['bf16' if arg % 2 else 'f16']
            if not ok:
                params[f'op{i}'], params[f'scope{i}'], params[f'arg{i}'] = 'none', 'fragment', 0
                continue
            steps.append((op, scope, arg))
            bound = after
        if not steps:
            params['op1'], params['scope1'], params['arg1'] = 'affine', 'fragment', 0
            steps = [('affine', 'fragment', 0)]
            bound = self.bound_after('affine', 0, mag, bn, bm)
        out = params['out_dt']
        if params['store'] == 'atomic':
            out = 'f32'  # a tile atomic_add of a float32 fragment
        if bound > EXACT[out]:
            out = 'f32'
        params['out_dt'] = out
        if params['in_dt'] == 'bf16' and mag > EXACT['bf16']:
            params['in_dt'] = 'f32'
        return {'backend': backend, 'steps': steps, 'bound': bound, 'in_dt': params['in_dt'], 'out_dt': out,
                'pre': [], 'post': [], 'semantics': 'floor', 'm': bm * params['blocks'], 'n': bn}

    def legalize_tile(self, params, backend):
        """The TileLang legalization without thread counts, warp partitions
        or scopes: the same exact-value bound on every step and on the
        output. Layout round trips keep the bound."""
        bm, bn = params['bm'], params['bn']
        if backend == 'cutile':
            legalize_cutile_configs(params)
        mag = 1 if params['values'] == 'unit' else 2
        bound = mag
        steps = []
        for i in range(1, STEPS + 1):
            op, arg = params[f'op{i}'], params[f'arg{i}']
            if op == 'mask':
                arg = 0
            elif op in ('cumsum', 'rowsub', 'colsub'):
                arg %= 2
            params[f'arg{i}'] = arg
            after = self.bound_after(op, arg, bound, bn, bm)
            ok = op != 'none' and after <= EXACT['f32'] // 4
            if op == 'gemm':
                ok = ok and bound <= EXACT[params['mma_dt']]
            if op == 'round':
                ok = ok and bound <= EXACT['bf16' if arg % 2 else 'f16']
            if not ok:
                params[f'op{i}'], params[f'arg{i}'] = 'none', 0
                continue
            steps.append((op, 'tile', arg))
            bound = after
        if not steps:
            params['op1'], params['arg1'] = 'affine', 0
            steps = [('affine', 'tile', 0)]
            bound = self.bound_after('affine', 0, mag, bn, bm)
        out = params['out_dt']
        if params['store'] == 'atomic' or bound > EXACT[out]:
            out = 'f32'  # a tile atomic_add of float32 values
        params['out_dt'] = out
        return {'backend': backend, 'steps': steps, 'bound': bound, 'in_dt': params['in_dt'], 'out_dt': out,
                'pre': [], 'post': [], 'semantics': 'floor', 'm': bm * params['blocks'], 'n': bn}

    @staticmethod
    def bound_after(op, arg, bound, bn, bm):
        if op == 'gemm':
            return bound * bn  # weights are -1, 0 or 1
        if op == 'affine':
            a, b = AFFINE[arg]
            return bound * abs(a) + abs(b)
        if op == 'rowsub':
            return bound * (bn + 1) if arg == 0 else 2 * bound
        if op == 'colsub':
            return bound * (bm + 1) if arg == 0 else 2 * bound
        if op == 'cumsum':
            return bound * (bn if arg == 0 else bm)
        return bound

    def variants(self, params, backend):
        if backend == 'triton':
            return [(f"w{params['warps']}", {'num_warps': params['warps'], **launch_options(params, backend)})]
        if backend == 'cutile':
            return [(f"o{params['opt']}", {'opt_level': params['opt'], **launch_options(params, backend)})]
        return [(f"t{params['threads']}", {'threads': params['threads'], **launch_options(params, backend)})]

    def plan_data(self, params, plan):
        return {'steps': plan['steps'], 'bm': params['bm'], 'bn': params['bn'], 'mma_dt': params['mma_dt'],
                'out_dt': plan['out_dt'], 'affine': AFFINE}

    # ---- harness ------------------------------------------------------------
    def emit(self, program, config):
        params = dict(program.params)
        plan = self.legalize(params, program.backend)
        if params != program.params:
            raise ValueError('slice program parameters are not legalized')
        from .runtime import SOURCES
        seed = config.input_seed if config is not None else 0
        mag = 1 if params['values'] == 'unit' else 2
        m, n = plan['m'], plan['n']
        in_torch, out_torch = DTYPES[params['in_dt']].torch, DTYPES[plan['out_dt']].torch
        mma_torch = DTYPES[params['mma_dt']].torch
        zero_out = params['store'] == 'atomic'
        backend = program.backend
        lines = [
            'import sys', 'import torch', IMPORTS[backend], '', SOURCES, '',
            f'PLAN = {self.plan_data(params, plan)!r}', '', self.kernel_source(params, plan, backend), '',
            REFERENCE, '',
            'def main():',
            f'    seed = {seed!r}',
            f"    compile_only = _slice_target({params.get('cfg_target', 'native')!r}, {backend!r}, "
            f"{params.get('cfg_amd', 'none')!r})",
            f'    x = _slice_values(({m}, {n}), {-mag}, {mag}, 0, seed, 1)',
            f'    w = _slice_values(({n}, {n}), -1, 1, 0, seed, 2)',
            "    print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
            '    expected = reference(x, w)',
            f'    X, W = _slice_storage(x, {in_torch!r}), _slice_storage(w, {mma_torch!r})',
            f'    for label, options in {self.variants(params, backend)!r}:',
            '        previous = None',
            '        for run in range(2):',
            f'            storage, out = _slice_output(({m}, {n}), {out_torch!r}, {GUARD})',
        ]
        if zero_out:
            lines.append('            out.zero_()')
        lines += [
            "            print(f'TILESMITH_STAGE=execute:{label}:{run}', file=sys.stderr, flush=True)",
            '            try:',
            '                launch(X, W, out, options)',
            '                torch.cuda.synchronize()',
            '            except Exception as exc:',
            '                _slice_reject(exc)',
            '                raise',
            '            if compile_only:',
            '                break',
            f'            guard = torch.cat([storage[:{GUARD}].float(), storage[-{GUARD}:].float()])',
            '            if not bool((guard == 7).all()):',
            "                raise RuntimeError(f'WRONG RESULT: output canary modified by slice=compose variant={label}')",
            '            if previous is not None and not torch.equal(_slice_bits(previous), _slice_bits(out)):',
            "                raise RuntimeError(f'WRONG RESULT: repeat determinism of slice=compose variant={label}')",
            "            _slice_compare(out, expected, f'slice=compose variant={label}')",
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

    def triton_kernel(self, params, plan):
        bm, bn, m = params['bm'], params['bn'], plan['m']
        mma_t, out_t = DTYPES[params['mma_dt']].triton, DTYPES[plan['out_dt']].triton
        body = [f'rows = tl.program_id(0) * {bm} + tl.arange(0, {bm})', f'rn = tl.arange(0, {bn})',
                f'offs = rows[:, None] * {bn} + rn[None, :]']
        if params['load'] == 'mask':
            body.append(f'cur = tl.load(X + offs, mask=rows[:, None] < {m}, other=0).to(tl.float32)')
        else:
            body.append('cur = tl.load(X + offs).to(tl.float32)')
        relayouts = (f'cur = tl.trans(tl.trans(cur))',
                     f'cur = tl.reshape(tl.reshape(cur, ({bm * bn},)), ({bm}, {bn}))',
                     'cur, _ = tl.split(tl.join(cur, cur * 2.0))',
                     'cur = tl.permute(tl.permute(cur, (1, 0)), (1, 0))')
        for op, _, arg in plan['steps']:
            if op == 'gemm':
                body += [f'w = tl.load(W + rn[:, None] * {bn} + rn[None, :])',
                         f'cur = tl.dot(cur.to({mma_t}), w, out_dtype=tl.float32)']
            elif op == 'affine':
                a, b = AFFINE[arg]
                body.append(f'cur = cur * {a} + {b}')
            elif op in ('rowsub', 'colsub'):
                axis, view = (1, '[:, None]') if op == 'rowsub' else (0, '[None, :]')
                body.append(f'cur = cur - tl.{"sum" if arg == 0 else "max"}(cur, axis={axis}){view}')
            elif op == 'cumsum':
                body.append(f'cur = tl.cumsum(cur, axis={1 if arg == 0 else 0})')
            elif op == 'mask':
                body.append('cur = tl.where(rows[:, None] >= rn[None, :], cur, 0.0)')
            elif op == 'round':
                body.append(f'cur = cur.to({"tl.bfloat16" if arg % 2 else "tl.float16"}).to(tl.float32)')
            elif op == 'relayout':
                body.append(relayouts[arg])
        if params['store'] == 'atomic':
            body.append("tl.atomic_add(O + offs, cur, sem='relaxed')")
        elif params['store'] == 'mask':
            body.append(f'tl.store(O + offs, cur.to({out_t}), mask=rows[:, None] < {m})')
        else:
            body.append(f'tl.store(O + offs, cur.to({out_t}))')
        return '\n'.join(['@triton.jit', 'def kernel(X, W, O):'] + ['    ' + line for line in body] + [
            '', '', 'def launch(X, W, out, options):', f"    kernel[({params['blocks']},)](X, W, out, **options)"])

    def cutile_kernel(self, params, plan):
        bm, bn = params['bm'], params['bn']
        mma_t, out_t = DTYPES[params['mma_dt']].cutile, DTYPES[plan['out_dt']].cutile
        tile = (bm, bn)
        pad = ', padding_mode=ct.PaddingMode.ZERO' if params['load'] == 'pad' else ''
        rows = f'ct.broadcast_to(ct.reshape(ct.arange({bm}, dtype=ct.int32) + bx * {bm}, ({bm}, 1)), {tile!r})'
        cols = f'ct.broadcast_to(ct.reshape(ct.arange({bn}, dtype=ct.int32), (1, {bn})), {tile!r})'
        body = ['bx = ct.bid(0)', f'cur = ct.astype(ct.load(X, index=(bx, 0), shape={tile!r}{pad}), ct.float32)']
        relayouts = ('cur = ct.permute(ct.permute(cur, (1, 0)), (1, 0))',
                     f'cur = ct.reshape(ct.reshape(cur, ({bm * bn},)), {tile!r})',
                     f'cur = ct.reshape(ct.expand_dims(cur, 0), {tile!r})',
                     'cur = ct.transpose(ct.transpose(cur))')
        for op, _, arg in plan['steps']:
            if op == 'gemm':
                body += [f'w = ct.load(W, index=(0, 0), shape=({bn}, {bn}))',
                         f'cur = ct.mma(ct.astype(cur, {mma_t}), w, ct.full({tile!r}, 0, ct.float32))']
            elif op == 'affine':
                a, b = AFFINE[arg]
                body.append(f'cur = cur * {a} + {b}')
            elif op in ('rowsub', 'colsub'):
                axis = 1 if op == 'rowsub' else 0
                body.append(f'cur = cur - ct.{"sum" if arg == 0 else "max"}(cur, axis={axis}, keepdims=True)')
            elif op == 'cumsum':
                body.append(f'cur = ct.cumsum(cur, axis={1 if arg == 0 else 0})')
            elif op == 'mask':
                body.append(f'cur = ct.where({rows} >= {cols}, cur, ct.full({tile!r}, 0, ct.float32))')
            elif op == 'round':
                body.append(f'cur = ct.astype(ct.astype(cur, {"ct.bfloat16" if arg % 2 else "ct.float16"}), '
                            'ct.float32)')
            elif op == 'relayout':
                body.append(relayouts[arg])
        if params['store'] == 'atomic':
            body.append(f'ct.atomic_add(O, ({rows}, {cols}), cur)')
        else:
            body.append(f'ct.store(O, index=(bx, 0), tile=ct.astype(cur, {out_t}))')
        return '\n'.join(['@ct.kernel', 'def kernel(X, W, O):'] + ['    ' + line for line in body] + [
            '', '', 'def launch(X, W, out, options):',
            f"    _slice_cutile_launch(kernel, ({params['blocks']}, 1, 1), (X, W, out), options)"])

    def tilelang_kernel(self, params, plan):
        bm, bn = params['bm'], params['bn']
        in_t, out_t = DTYPES[params['in_dt']].tilelang, DTYPES[plan['out_dt']].tilelang
        mma_t = DTYPES[params['mma_dt']].tilelang
        m, n = plan['m'], plan['n']
        body = []
        counter = [0]

        def fresh(scope, shape=(bm, bn), dtype='float32'):
            counter[0] += 1
            name = f'{"s" if scope == "shared" else "f"}{counter[0]}'
            alloc = 'T.alloc_shared' if scope == 'shared' else 'T.alloc_fragment'
            body.append(f'{name} = {alloc}({shape!r}, "{dtype}")')
            return name

        # load the input tile (float32 working tile)
        cur = fresh('fragment')
        cur_scope = 'fragment'
        if params['load'] == 'copy':
            staged = fresh('shared', dtype=in_t)
            body += [f'T.copy(X[bx * {bm}, 0], {staged})',
                     f'for i, j in T.Parallel({bm}, {bn}):', f'    {cur}[i, j] = T.cast({staged}[i, j], "float32")']
        else:
            body += [f'for i, j in T.Parallel({bm}, {bn}):', f'    {cur}[i, j] = T.cast(X[bx * {bm} + i, j], "float32")']

        def move(to):
            nonlocal cur, cur_scope
            if cur_scope != to:
                nxt = fresh(to)
                body.append(f'T.copy({cur}, {nxt})')
                cur, cur_scope = nxt, to

        for op, scope, arg in plan['steps']:
            if op == 'gemm':
                a = fresh('shared', dtype=mma_t)
                body += [f'for i, j in T.Parallel({bm}, {bn}):', f'    {a}[i, j] = T.cast({cur}[i, j], "{mma_t}")']
                ws = fresh('shared', shape=(bn, bn), dtype=mma_t)
                acc = fresh('fragment')
                body += [f'T.copy(W[0, 0], {ws})', f'T.clear({acc})', f'T.gemm({a}, {ws}, {acc})']
                cur, cur_scope = acc, 'fragment'
                move(scope)
            elif op == 'affine':
                move(scope)
                a, b = AFFINE[arg]
                body += [f'for i, j in T.Parallel({bm}, {bn}):', f'    {cur}[i, j] = {cur}[i, j] * {a} + {b}']
            elif op in ('rowsub', 'colsub'):
                move(scope if scope == 'fragment' else 'fragment')  # T.reduce reads a fragment
                dim = 1 if op == 'rowsub' else 0
                length = bm if op == 'rowsub' else bn
                vec = fresh('fragment', shape=(length,))
                kind = 'T.reduce_sum' if arg == 0 else 'T.reduce_max'
                body.append(f'{kind}({cur}, {vec}, dim={dim})')
                index = 'i' if op == 'rowsub' else 'j'
                body += [f'for i, j in T.Parallel({bm}, {bn}):', f'    {cur}[i, j] = {cur}[i, j] - {vec}[{index}]']
                move(scope)
            elif op == 'cumsum':
                move(scope)
                body.append(f'T.cumsum({cur}, dim={1 if arg == 0 else 0})')
            elif op == 'mask':
                move(scope)
                body += [f'for i, j in T.Parallel({bm}, {bn}):',
                         f'    {cur}[i, j] = T.if_then_else(bx * {bm} + i >= j, {cur}[i, j], 0)']
            elif op == 'round':
                move(scope)
                narrow = 'bfloat16' if arg % 2 else 'float16'
                body += [f'for i, j in T.Parallel({bm}, {bn}):',
                         f'    {cur}[i, j] = T.cast(T.cast({cur}[i, j], "{narrow}"), "float32")']
        store = params['store']
        if store == 'atomic':
            move('fragment')
            body.append(f'T.atomic_add(O[bx * {bm}, 0], {cur})')
        elif store == 'copy':
            if out_t != 'float32':
                nxt = fresh(cur_scope, dtype=out_t)
                body += [f'for i, j in T.Parallel({bm}, {bn}):', f'    {nxt}[i, j] = T.cast({cur}[i, j], "{out_t}")']
                cur = nxt
            body.append(f'T.copy({cur}, O[bx * {bm}, 0])')
        else:
            body += [f'for i, j in T.Parallel({bm}, {bn}):', f'    O[bx * {bm} + i, j] = T.cast({cur}[i, j], "{out_t}")']
        signature = (f'X: T.Tensor(({m}, {n}), "{in_t}"), W: T.Tensor(({n}, {n}), "{mma_t}"), '
                     f'O: T.Tensor(({m}, {n}), "{out_t}")')
        inner = '\n'.join('                ' + line for line in body)
        return f'''def build(threads, configs):
    @tilelang.jit(pass_configs=configs)
    def kern():
        @T.prim_func
        def main({signature}):
            with T.Kernel({params['blocks']}, threads=threads) as bx:
{inner}
        return main
    return kern()


_KERNELS = {{}}


def launch(X, W, out, options):
    key = (options['threads'], repr(sorted(options.get('pass_configs', {{}}).items())))
    if key not in _KERNELS:
        _KERNELS[key] = build(options['threads'], options.get('pass_configs'))
    _KERNELS[key](X, W, out)'''


REFERENCE = '''def reference(x, w):
    """The chain on every (bm, bn) block tile in float64 (all values exact)."""
    import torch
    bm = PLAN['bm']
    out = torch.empty_like(x)
    for b in range(x.shape[0] // bm):
        t = x[b * bm:(b + 1) * bm].clone()
        for op, scope, arg in PLAN['steps']:
            if op == 'gemm':
                t = t @ w
            elif op == 'affine':
                a, c = PLAN['affine'][arg]
                t = t * a + c
            elif op == 'rowsub':
                t = t - (t.sum(1, keepdim=True) if arg == 0 else t.max(1, keepdim=True).values)
            elif op == 'colsub':
                t = t - (t.sum(0, keepdim=True) if arg == 0 else t.max(0, keepdim=True).values)
            elif op == 'cumsum':
                t = t.cumsum(1 if arg == 0 else 0)
            elif op == 'mask':
                rows = torch.arange(bm)[:, None] + b * bm
                cols = torch.arange(t.shape[1])[None, :]
                t = torch.where(rows >= cols, t, torch.zeros_like(t))
        out[b * bm:(b + 1) * bm] = t
    return out'''
