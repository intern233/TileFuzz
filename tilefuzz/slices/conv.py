"""2-D convolution as an implicit GEMM (TileLang and Triton).

TileLang's examples/convolution computes an NHWC convolution as a tiled GEMM
over (N*OH*OW) x (KH*KW*C) x F: T.im2col gathers one (block_M, block_K)
tile of the unfolded input into shared memory (a dedicated tile operator
with its own SIMT and Hopper TMA lowerings), the weights are read through a
2-D alias of the 4-D kernel tensor (T.Tensor(shape, dtype, kernel.data)),
and the output is written through a 2-D alias of the NHWC result. No other
slice reaches T.im2col, aliased tensor views or the index arithmetic of an
implicit GEMM (division and modulo by output extents, stride, dilation and
padding, masked gathers at the image border).

A program fixes the convolution (batch, image size, channels, filters,
square kernel size, stride, dilation, padding) and the tiling. TileLang
gathers the input tile with T.im2col or with an explicit T.Parallel gather
(the same index map, guarded with T.if_then_else), reads weights from a flat
argument or an alias of the 4-D tensor, in (KH*KW*C, F) or transposed
(F, KH*KW*C) layout, and stores through shared memory, a direct copy or a
guarded element loop. Triton writes the same implicit GEMM with masked
pointer gathers and tl.dot. Tiles need not divide N*OH*OW, KH*KW*C or F, so
the ragged tails of every GEMM axis are reached.

Inputs are small integers and every partial sum is an integer the
accumulator and the output dtype hold exactly, so the float64 conv2d
reference is exact and the comparison is bit for bit.
"""
from .base import (CUTILE_OPT_LEVELS, GUARD, HIP_TARGETS, IMPORTS, Slice, launch_options, legalize_cutile_configs,
                   pair_variants)
from .dtypes import DTYPES
from .gemm import mma_k_min, warp_partition

VALUES = {'small': (-2, 2), 'unit': (-1, 1), 'nonneg': (0, 3)}
EXACT = {'f32': 2 ** 24, 'f16': 2048, 'bf16': 256, 'i32': 2 ** 31 - 1}


def conv_dims(params):
    """(OH, OW, M, KD) of a program: output extents, GEMM rows and depth."""
    ks, s, d, p = params['ks'], params['stride'], params['dil'], params['pad']
    oh = (params['h'] + 2 * p - d * (ks - 1) - 1) // s + 1
    ow = (params['w'] + 2 * p - d * (ks - 1) - 1) // s + 1
    return oh, ow, params['batch'] * oh * ow, ks * ks * params['c']


class ConvSlice(Slice):
    name = 'conv'
    backends = ('tilelang', 'triton', 'cutile')
    SIMPLEST = {'batch': 1, 'h': 8, 'w': 8, 'c': 16, 'f': 32, 'ks': 3, 'stride': 1, 'dil': 1, 'pad': 1,
                'gather': 'im2col', 'wview': 'flat', 'oview': 'flat', 'trans_w': 0, 'epi': 'shared',
                'loop': 'pipelined', 'dt': 'f16', 'values': 'small'}

    def space(self, backend):
        space = {'dt': ('f16', 'bf16', 'f32', 'i8'), 'out_dt': ('f32', 'f16', 'bf16', 'i32'),
                 'values': tuple(VALUES),
                 'batch': (1, 2), 'h': (8, 7, 5, 12), 'w': (8, 7, 5, 12), 'c': (16, 8, 32, 3),
                 'f': (32, 16, 64, 24), 'ks': (3, 1, 2), 'stride': (1, 2), 'dil': (1, 2), 'pad': (1, 0, 2),
                 'bm': (64, 32, 16, 128), 'bn': (32, 64, 16), 'bk': (32, 16, 64),
                 'trans_w': (0, 1), 'loop': ('pipelined', 'serial'), 'stages': (2, 0, 1, 3)}
        if backend == 'tilelang':
            space.update({'gather': ('im2col', 'manual'), 'wview': ('flat', 'alias'), 'oview': ('flat', 'alias'),
                          'epi': ('shared', 'copy', 'par'), 'policy': ('Square', 'FullRow', 'FullCol'),
                          'threads': (128, 64, 256), 'threads2': (128, 64, 256), 'pair': (0, 1)})
        elif backend == 'cutile':
            # cuTile (cuda-tile samples' style): the input tile is a masked
            # ct.gather of the 4-D NHWC tensor or of a flat 1-D view, the
            # weight tile a zero-padded ct.load, the output a ct.store (ragged
            # tails clipped) or a ct.scatter. No i8 (no integer ct.mma here).
            space.update({'dt': ('f16', 'bf16', 'f32'), 'out_dt': ('f32', 'f16', 'bf16'),
                          'gather': ('nd', 'flat'), 'amask': ('mask', 'where'), 'store': ('tile', 'scatter'),
                          'acc': ('arg', 'plus'), 'opt': CUTILE_OPT_LEVELS, 'opt2': CUTILE_OPT_LEVELS, 'pair': (0, 1)})
            space.pop('loop'), space.pop('stages')
        else:
            space.update({'acc': ('arg', 'plus'), 'prec': ('tf32', 'ieee'), 'warps': (4, 1, 2, 8),
                          'warps2': (4, 1, 2, 8), 'pair': (0, 1)})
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
        # every output extent at least one pixel: shrink dilation, then the kernel
        while conv_dims(params)[0] < 1 or conv_dims(params)[1] < 1:
            if params['dil'] > 1:
                params['dil'] = 1
            elif params['ks'] > 1:
                params['ks'] -= 1
            else:
                break  # a 1x1 kernel always has an output pixel
        if params['ks'] == 1:
            params['dil'] = 1  # no taps to space out
        if backend == 'tilelang':
            if dt in ('f32', 'bf16') and target == 'sm75':
                params['dt'] = dt = 'f16'  # tf32 and bf16 MMA need sm_80
            params['bk'] = max(params['bk'], mma_k_min(dt))
            if target == 'sm90' and params['gather'] == 'im2col' and params['c'] % params['bk']:
                # the Hopper TMA im2col lowering accepts only a channel count the
                # K tile divides ("Currently can only support divisible channel
                # case"); the SIMT lowering of every other target has no such limit
                fits = [b for b in (16, 32, 64) if b >= mma_k_min(dt) and params['c'] % b == 0]
                if fits:
                    params['bk'] = max(fits)
                else:
                    params['gather'] = 'manual'
        elif backend == 'cutile':
            legalize_cutile_configs(params)
        else:
            # Triton: tl.dot needs every tile dimension >= 16 (int8: K >= 32)
            params['bk'] = max(params['bk'], 32 if dt == 'i8' else 16)
            if dt != 'f32':
                params['prec'] = 'tf32'  # input_precision applies to fp32 operands only
            elif hip:
                params['prec'] = 'ieee'  # AMD has no TF32 dot (as in the gemm slice)
        if params.get('loop') == 'serial':
            params['stages'] = 0
        acc = 'i32' if dt == 'i8' else 'f32'
        lo, hi = VALUES[params['values']]
        mag = max(abs(lo), abs(hi))
        oh, ow, m, kd = conv_dims(params)
        bound = kd * mag * mag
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
                params['bm'], params['bn'] = 64, 32 if not hip else 64
            for knob in ('threads', 'threads2'):
                if not partitioned(params[knob]):
                    params[knob] = next(t for t in (128, 64, 256) if partitioned(t))
        size = DTYPES[dt].bits // 8
        per_stage = (params['bm'] + params['bn']) * params['bk'] * size
        while params.get('stages', 0) > 1 and per_stage * params['stages'] > 96 * 1024:
            params['stages'] -= 1
        pair_variants(params, backend)
        return {'backend': backend, 'acc': acc, 'out_dt': params['out_dt'], 'in_dt': dt, 'oh': oh, 'ow': ow,
                'm': m, 'kd': kd, 'bound': bound, 'pre': [], 'post': [], 'semantics': 'floor'}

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
        return {k: params[k] for k in ('batch', 'h', 'w', 'c', 'f', 'ks', 'stride', 'dil', 'pad', 'trans_w')} | {
            'oh': plan['oh'], 'ow': plan['ow'], 'm': plan['m'], 'kd': plan['kd'], 'out_dt': plan['out_dt']}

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
        lines = [
            'import sys', 'import torch', IMPORTS[backend], '', SOURCES, '',
            f'PLAN = {self.plan_data(params, plan)!r}', '', self.kernel_source(params, plan, backend), '',
            REFERENCE, '',
            'def main():',
            f'    seed = {seed!r}',
            f"    compile_only = _slice_target({params.get('cfg_target', 'native')!r}, {backend!r}, "
            f"{params.get('cfg_amd', 'none')!r})",
            "    P = PLAN",
            f"    x = _slice_values((P['batch'], P['h'], P['w'], P['c']), {lo}, {hi}, 0, seed, 1)",
            f"    w = _slice_values((P['ks'], P['ks'], P['c'], P['f']), {lo}, {hi}, 0, seed, 2)",
            "    print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
            '    expected = reference(x, w)',
            f'    X = _slice_storage(x, {in_torch!r})',
            "    wflat = w.reshape(P['kd'], P['f'])",
            f"    Wt = _slice_storage(wflat.T.contiguous() if P['trans_w'] else wflat, {in_torch!r})",
            f'    for label, options in {self.variants(params, backend)!r}:',
            '        previous = None',
            '        for run in range(2):',
            f"            storage, out = _slice_output((P['m'], P['f']), {out_torch!r}, {GUARD})",
            "            print(f'TILESMITH_STAGE=execute:{label}:{run}', file=sys.stderr, flush=True)",
            '            try:',
            '                launch(X, Wt, out, options)',
            '                torch.cuda.synchronize()',
            '            except Exception as exc:',
            '                _slice_reject(exc)',
            '                raise',
            '            if compile_only:',
            '                break',
            f'            guard = torch.cat([storage[:{GUARD}].float(), storage[-{GUARD}:].float()])',
            '            if not bool((guard == 7).all()):',
            "                raise RuntimeError(f'WRONG RESULT: output canary modified by slice=conv variant={label}')",
            '            if previous is not None and not torch.equal(_slice_bits(previous), _slice_bits(out)):',
            "                raise RuntimeError(f'WRONG RESULT: repeat determinism of slice=conv variant={label}')",
            "            _slice_compare(out, expected, f'slice=conv variant={label}')",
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
        n, h, w, c, f = params['batch'], params['h'], params['w'], params['c'], params['f']
        ks, s, d, p = params['ks'], params['stride'], params['dil'], params['pad']
        oh, ow, m, kd = plan['oh'], plan['ow'], plan['m'], plan['kd']
        bm, bn, bk = params['bm'], params['bn'], params['bk']
        out_t = DTYPES[plan['out_dt']].cutile
        steps = -(-kd // bk)
        if params['gather'] == 'nd':
            index = '(nb[:, None], ih, iw, (rk % ' + str(c) + ')[None, :])'
        else:
            index = f'((nb[:, None] * {h} + ih) * {w} + iw) * {c} + (rk % {c})[None, :]'
        if params['amask'] == 'mask':
            a_load = [f'    a = ct.gather(X, {index}, mask=inside, padding_value=0)']
        else:
            # out-of-image taps are clamped into the tensor, then zeroed
            safe = index.replace('ih', 'ct.maximum(ct.minimum(ih, ' + str(h - 1) + '), 0)').replace(
                'iw', 'ct.maximum(ct.minimum(iw, ' + str(w - 1) + '), 0)').replace(
                'nb[:, None]', 'ct.minimum(nb, ' + str(n - 1) + ')[:, None]')
            a_load = [f'    a = ct.gather(X, {safe}, padding_value=0)',
                      f'    a = ct.where(inside, a, ct.full(({bm}, {bk}), 0, a.dtype))']
        if params['trans_w']:
            b_load = [f'    b = ct.permute(ct.load(Wt, index=(bx, kt), shape=({bn}, {bk}), '
                      'padding_mode=ct.PaddingMode.ZERO), (1, 0))']
        else:
            b_load = [f'    b = ct.load(Wt, index=(kt, bx), shape=({bk}, {bn}), padding_mode=ct.PaddingMode.ZERO)']
        dot = ('    acc = ct.mma(a, b, acc)' if params['acc'] == 'arg'
               else f'    acc = acc + ct.mma(a, b, ct.full(({bm}, {bn}), 0, ct.float32))')
        if params['store'] == 'tile':
            store = [f'ct.store(O, index=(by, bx), tile=ct.astype(acc, {out_t}))']
        else:
            store = [f'rn = bx * {bn} + ct.arange({bn}, dtype=ct.int32)',
                     f'ct.scatter(O, (rm[:, None], rn[None, :]), ct.astype(acc, {out_t}))']
        body = ['bx = ct.bid(0)', 'by = ct.bid(1)',
                f'rm = by * {bm} + ct.arange({bm}, dtype=ct.int32)',
                f'nb = rm // {oh * ow}', f'oy = rm % {oh * ow} // {ow}', f'ox = rm % {ow}',
                f'acc = ct.full(({bm}, {bn}), 0, ct.float32)',
                f'for kt in range({steps}):',
                f'    rk = kt * {bk} + ct.arange({bk}, dtype=ct.int32)',
                f'    ih = oy[:, None] * {s} + (rk // {ks * c})[None, :] * {d} - {p}',
                f'    iw = ox[:, None] * {s} + (rk // {c} % {ks})[None, :] * {d} - {p}',
                f'    inside = (rm[:, None] < {m}) & (rk[None, :] < {kd}) & (ih >= 0) & (ih < {h}) & (iw >= 0) & (iw < {w})'
                ] + a_load + b_load + [dot] + store
        x_arg = 'X' if params['gather'] == 'nd' else 'X.view(-1)'
        return '\n'.join(['@ct.kernel', 'def kernel(X, Wt, O):'] + ['    ' + line for line in body] + [
            '', '', 'def launch(X, Wt, out, options):',
            f'    _slice_cutile_launch(kernel, (-(-{f} // {bn}), -(-{m} // {bm}), 1), ({x_arg}, Wt, out), options)'])

    # ---- TileLang -------------------------------------------------------------
    def tilelang_kernel(self, params, plan):
        n, h, w, c, f = params['batch'], params['h'], params['w'], params['c'], params['f']
        ks, s, d, p = params['ks'], params['stride'], params['dil'], params['pad']
        oh, ow, m, kd = plan['oh'], plan['ow'], plan['m'], plan['kd']
        bm, bn, bk = params['bm'], params['bn'], params['bk']
        dt, out_t = DTYPES[params['dt']].tilelang, DTYPES[plan['out_dt']].tilelang
        acc_t = DTYPES[plan['acc']].tilelang
        trans = params['trans_w']
        wshape2 = (f, kd) if trans else (kd, f)
        wshape4 = (f, ks, ks, c) if trans else (ks, ks, c, f)
        if params['wview'] == 'alias':
            w_arg = f'Wt: T.Tensor({wshape4}, "{dt}")'
            w_alias = [f'Wf = T.Tensor({wshape2}, "{dt}", Wt.data)']
            wname = 'Wf'
        else:
            w_arg = f'Wt: T.Tensor({wshape2}, "{dt}")'
            w_alias, wname = [], 'Wt'
        if params['oview'] == 'alias':
            o_arg = f'O: T.Tensor(({n}, {oh}, {ow}, {f}), "{out_t}")'
            o_alias = [f'Of = T.Tensor(({m}, {f}), "{out_t}", O.data)']
            oname = 'Of'
        else:
            o_arg = f'O: T.Tensor(({m}, {f}), "{out_t}")'
            o_alias, oname = [], 'O'
        bs_shape = (bn, bk) if trans else (bk, bn)
        b_copy = f'{wname}[bx * {bn}, k * {bk}]' if trans else f'{wname}[k * {bk}, bx * {bn}]'
        loop = (f'T.Pipelined(T.ceildiv({kd}, {bk}), num_stages={params["stages"]})'
                if params['loop'] == 'pipelined' else f'T.serial(T.ceildiv({kd}, {bk}))')
        if params['gather'] == 'im2col':
            gather = [f'    T.im2col(X, As, by, k, {ks}, {s}, {d}, {p})']
        else:
            row, col = f'(by * {bm} + i)', f'(k * {bk} + j)'
            ih = f'({row} % {oh * ow} // {ow} * {s} + {col} // {ks * c} * {d} - {p})'
            iw = f'({row} % {ow} * {s} + {col} // {c} % {ks} * {d} - {p})'
            inside = f'{row} < {m} and {col} < {kd} and {ih} >= 0 and {ih} < {h} and {iw} >= 0 and {iw} < {w}'
            gather = [f'    for i, j in T.Parallel({bm}, {bk}):',
                      f'        As[i, j] = T.if_then_else({inside}, X[{row} // {oh * ow}, {ih}, {iw}, {col} % {c}], '
                      f'T.cast(0, "{dt}"))']
        body = (w_alias + o_alias + [
            f'As = T.alloc_shared(({bm}, {bk}), "{dt}")', f'Bs = T.alloc_shared({bs_shape}, "{dt}")',
            f'Cl = T.alloc_fragment(({bm}, {bn}), "{acc_t}")', 'T.clear(Cl)',
            f'for k in {loop}:'] + gather + [
            f'    T.copy({b_copy}, Bs)',
            f'    T.gemm(As, Bs, Cl, transpose_B={bool(trans)}, policy=T.GemmWarpPolicy.{params["policy"]})'])
        target = f'{oname}[by * {bm}, bx * {bn}]'
        if params['epi'] == 'shared':
            body += [f'Cs = T.alloc_shared(({bm}, {bn}), "{out_t}")', 'T.copy(Cl, Cs)', f'T.copy(Cs, {target})']
        elif params['epi'] == 'copy':
            if out_t != acc_t:
                body += [f'Co = T.alloc_fragment(({bm}, {bn}), "{out_t}")', 'T.copy(Cl, Co)', f'T.copy(Co, {target})']
            else:
                body += [f'T.copy(Cl, {target})']
        else:
            body += [f'for i, j in T.Parallel({bm}, {bn}):',
                     f'    if by * {bm} + i < {m} and bx * {bn} + j < {f}:',
                     f'        {oname}[by * {bm} + i, bx * {bn} + j] = T.cast(Cl[i, j], "{out_t}")']
        inner = '\n'.join('                ' + line for line in '\n'.join(body).split('\n'))
        o_view = (f'out.view({n}, {oh}, {ow}, {f})' if params['oview'] == 'alias' else 'out')
        w_view = (f'Wt.view({wshape4})' if params['wview'] == 'alias' else 'Wt')
        return f'''def build(threads, configs):
    @tilelang.jit(pass_configs=configs)
    def kern():
        @T.prim_func
        def main(X: T.Tensor(({n}, {h}, {w}, {c}), "{dt}"), {w_arg}, {o_arg}):
            with T.Kernel(T.ceildiv({f}, {bn}), T.ceildiv({m}, {bm}), threads=threads) as (bx, by):
{inner}
        return main
    return kern()


_KERNELS = {{}}


def launch(X, Wt, out, options):
    key = (options['threads'], repr(sorted(options.get('pass_configs', {{}}).items())))
    if key not in _KERNELS:
        _KERNELS[key] = build(options['threads'], options.get('pass_configs'))
    _KERNELS[key](X, {w_view}, {o_view})'''

    # ---- Triton ---------------------------------------------------------------
    def triton_kernel(self, params, plan):
        h, w, c, f = params['h'], params['w'], params['c'], params['f']
        ks, s, d, p = params['ks'], params['stride'], params['dil'], params['pad']
        oh, ow, m, kd = plan['oh'], plan['ow'], plan['m'], plan['kd']
        bm, bn, bk = params['bm'], params['bn'], params['bk']
        acc_t = DTYPES[plan['acc']].triton
        out_t = DTYPES[plan['out_dt']].triton
        steps = -(-kd // bk)
        loop = (f'tl.range(0, {steps}, num_stages={params["stages"]})' if params['loop'] == 'pipelined'
                else f'tl.static_range(0, {steps})')
        if params['trans_w']:
            b_load = [f'    b = tl.load(Wt + rn[None, :] * {kd} + rk[:, None], mask=(rk[:, None] < {kd}) & (rn[None, :] < {f}), other=0)']
        else:
            b_load = [f'    b = tl.load(Wt + rk[:, None] * {f} + rn[None, :], mask=(rk[:, None] < {kd}) & (rn[None, :] < {f}), other=0)']
        prec = '' if params['dt'] != 'f32' else f', input_precision="{params["prec"]}"'
        if params['acc'] == 'arg':
            dot = f'    acc = tl.dot(a, b, acc{prec}, out_dtype={acc_t})'
        else:
            dot = f'    acc += tl.dot(a, b{prec}, out_dtype={acc_t})'
        body = [f'rm = tl.program_id(1) * {bm} + tl.arange(0, {bm})',
                f'rn = tl.program_id(0) * {bn} + tl.arange(0, {bn})',
                f'nb = rm // {oh * ow}', f'oh = rm % {oh * ow} // {ow}', f'ow = rm % {ow}',
                f'acc = tl.zeros(({bm}, {bn}), dtype={acc_t})',
                f'for kt in {loop}:',
                f'    rk = kt * {bk} + tl.arange(0, {bk})',
                f'    ih = oh[:, None] * {s} + (rk // {ks * c})[None, :] * {d} - {p}',
                f'    iw = ow[:, None] * {s} + (rk // {c} % {ks})[None, :] * {d} - {p}',
                f'    inside = (rm[:, None] < {m}) & (rk[None, :] < {kd}) & (ih >= 0) & (ih < {h}) & (iw >= 0) & (iw < {w})',
                f'    a = tl.load(X + ((nb[:, None] * {h} + ih) * {w} + iw) * {c} + (rk % {c})[None, :], mask=inside, other=0)'
                ] + b_load + [dot,
                f'tl.store(O + rm[:, None] * {f} + rn[None, :], acc.to({out_t}), mask=(rm[:, None] < {m}) & (rn[None, :] < {f}))']
        return '\n'.join(['@triton.jit', 'def kernel(X, Wt, O):'] + ['    ' + line for line in body] + [
            '', '', 'def launch(X, Wt, out, options):',
            f'    kernel[(-(-{f} // {bn}), -(-{m} // {bm}))](X, Wt, out, **options)'])


REFERENCE = '''def reference(x, w):
    """Exact NHWC convolution in float64 as a (N*OH*OW, F) matrix (small integers)."""
    import torch
    P = PLAN
    y = torch.nn.functional.conv2d(x.permute(0, 3, 1, 2), w.permute(3, 2, 0, 1), stride=P['stride'],
                                   padding=P['pad'], dilation=P['dil'])
    return y.permute(0, 2, 3, 1).reshape(P['m'], P['f'])'''
