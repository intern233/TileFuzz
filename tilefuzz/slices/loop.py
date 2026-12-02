"""Loops that carry tile state across iterations.

Software pipelining, unrolling, flattening, warp specialization and load
scheduling rewrite loops whose tensor state is carried across iterations;
their bugs show as a wrong accumulator, a race on a multi-buffered operand
or a stale value after the loop. Triton loops here are Python range,
tl.range (num_stages, loop_unroll_factor, flatten,
disallow_acc_multi_buffer, warp_specialize), tl.static_range and while
loops, iterating forward, backward or by two, addressing their tiles by
index, by a carried pointer or by an advanced block pointer, with nested
inner loops, conditionals, scans, two carried values and dot accumulation.
TileLang loops are T.Pipelined (num_stages, order, stage, sync, group),
T.serial, T.unroll, T.Unroll(explicit), while loops over T.alloc_var and
early exits with T.loop_break, with copies into shared memory or fragments
and fragment updates, reductions or T.gemm in the body. Values are small
integers whose growth legalization bounds; the reference runs the loop in
torch.

cuTile loops are Python for loops over range (a constant trip count, or
ct.num_tiles of the input), ct.static_iter (unrolled at compile time) and
while loops over a scalar counter, forward, backward (a constant negative
range step is not supported: the index is n - 1 - t, or the counter counts
down), by two, or strided over the grid (a persistent kernel: block b takes
tiles b, b + num_blocks, ...). The state they carry is a tile, two tiles
(a running argmax), a scalar count of processed tiles through break, continue
and an early return; loads in the body address the input by a leading axis,
by stacked rows or through ct.load's order, with latency and TMA hints and
padded partial tiles; the grid has one to four blocks along either axis.
"""
import math

from .base import CUTILE_OPT_LEVELS, Slice, legalize_cutile_configs, pair_variants, parse_shape
from .cast import cutile_launch
from .dtypes import DTYPES, Domain, bit_bound
from .gemm import warp_partition
from .layout import cutile_hint, nd_offsets, static_check
from tilefuzz.backends.inspect_dsl import declared_parameters, triton_block_pointers_available

LOOP_DT = ('f32', 'f16', 'bf16', 'f64', 'i8', 'i16', 'i32', 'i64', 'u8')
TRITON_LOOP_SHAPES = ('64', '128', '256', '1024', '16x16', '32x32', '16x64', '64x16')
TILELANG_LOOP_SHAPES = ('16x32', '32x32', '32x64', '64x32', '64x64', '16x128')
TRITON_BODIES = ('axpy', 'max', 'xor', 'dot', 'cond', 'ifelse', 'cumsum', 'count')
TILELANG_BODIES = ('axpy', 'max', 'gemm', 'cond', 'rsum')
# cuTile: split is a branch on the induction variable (cuTile splits such a
# loop in two), argmax carries a value tile and an index tile, rsum a row sum.
CUTILE_BODIES = ('axpy', 'max', 'min', 'xor', 'dot', 'cond', 'ifelse', 'split', 'cumsum', 'count', 'rsum', 'argmax',
                 'total')
CUTILE_LOOP_SHAPES = ('64', '128', '256', '1024', '16x16', '32x32', '16x64', '64x16', '8x32', '4x8x8', '2x16x8')
CUTILE_COMPARES = {'lt': '<', 'ge': '>=', 'le': '<=', 'gt': '>'}
# blocks along the first tile axis (x2, x4) or both (xy), or persistent:
# stride blocks share the whole tile space and take every num_blocks-th tile.
CUTILE_GRIDS = {'1': (1, 1, 'tiles'), 'x2': (2, 1, 'tiles'), 'x4': (4, 1, 'tiles'), 'xy': (2, 2, 'tiles'),
                'stride2': (2, 1, 'stride'), 'stride4': (4, 1, 'stride')}
CUTILE_EXITS = ('none', 'break', 'breakend', 'continue', 'return')


def exact_range(dt):
    d = DTYPES[dt]
    if d.is_float:
        return -2 ** d.mantissa, 2 ** d.mantissa
    return d.minval, d.maxval


def fits(lo, hi, dt):
    a, b = exact_range(dt)
    return a <= lo and hi <= b


def envelope(body, coef, trips, value, k, size, init):
    """Interval of every value the accumulator (and its scaled form) takes."""
    lo = hi = init
    worst_lo, worst_hi = lo, hi
    vlo, vhi = value
    for _ in range(trips):
        if body == 'axpy':
            scaled = sorted((coef * lo, coef * hi))
            worst_lo, worst_hi = min(worst_lo, scaled[0]), max(worst_hi, scaled[1])
            lo, hi = scaled[0] + vlo, scaled[1] + vhi
        elif body in ('max', 'argmax'):
            lo, hi = max(lo, vlo), max(hi, vhi)
        elif body == 'min':
            lo, hi = min(lo, vlo), min(hi, vhi)
        elif body == 'xor':
            b = bit_bound(Domain(min(lo, vlo), max(hi, vhi)))
            lo, hi = b.lo, b.hi
        elif body in ('dot', 'gemm'):
            lo, hi = lo - 4 * k, hi + 4 * k
        elif body in ('cond', 'ifelse', 'split'):
            lo, hi = min(lo + vlo, lo - vhi), max(hi + vhi, hi - vlo)
        elif body == 'cumsum':
            lo, hi = lo + size * min(vlo, 0), hi + size * max(vhi, 0)
        elif body in ('count', 'rsum', 'total'):
            factor = size if body in ('rsum', 'total') else 1
            lo, hi = lo + factor * min(vlo, 0), hi + factor * max(vhi, 0)
        worst_lo, worst_hi = min(worst_lo, lo), max(worst_hi, hi)
    return worst_lo, worst_hi


# Manual T.Pipelined schedules. TileLang 0.1.15 dropped the sync and group
# metadata (only order and stage remain), so they are offered only where the
# installed release still declares them.
PIPELINE_SCHEDULES = ('none', 'order', 'reorder') + tuple(
    sched for sched in ('sync', 'group') if sched in (declared_parameters('language.loop', 'Pipelined') or ()))


class LoopSlice(Slice):
    name = 'loop'
    backends = ('triton', 'tilelang', 'cutile')
    CONFIGS = ('cfg_stages',)
    SIMPLEST = {'coef': 1, 'in_dt': 'f32', 'acc_dt': 'f32', 'k': 16,
                'loop': {'triton': 'range', 'tilelang': 'serial', 'cutile': 'range'}, 'dyn': 0, 'order': 'fwd',
                'accform': 'arg', 'stages': 0, 'unroll': 0, 'flatten': 0, 'disallow': 0, 'ws': 0,
                'body': 'axpy', 'inner': 0, 'addr': 'index', 'mask': 'none', 'sched': 'none',
                'inputs': 1, 'stage_in': 'shared', 'grid': '1', 'exit': 'none', 'iloop': 'range', 'chk': 1,
                'carry': 'tiles', 'cmp': 'lt', 'ybase': 'trip', 'sink': 'end', 'helper': 'inline', 'check': 'none'}

    def space(self, backend):
        space = {'trips': (1, 2, 3, 4, 5, 8), 'coef': (1, 2, -1), 'in_dt': LOOP_DT, 'acc_dt': LOOP_DT,
                 'k': (16, 32, 64), 'pair': (0, 1)}
        if backend == 'triton':
            space.update(loop=('range', 'tl_range', 'static', 'while'), dyn=(0, 1), order=('fwd', 'rev', 'step2'),
                         accform=('arg', 'add'),
                         stages=(0, 1, 2, 3, 4), unroll=(0, 2, 4), flatten=(0, 1), disallow=(0, 1), ws=(0, 1),
                         body=TRITON_BODIES, inner=(0, 2, 3),
                         addr=('index', 'ptr', 'bptr') if triton_block_pointers_available() else ('index', 'ptr'),
                         mask=('none', 'ragged'), shape=TRITON_LOOP_SHAPES, warps=(1, 2, 4, 8),
                         warps2=(1, 2, 4, 8))
        elif backend == 'cutile':
            # loop: the loop statement and iorder its direction (a strided
            # range visits every other tile); dyn takes the trip count from
            # ct.num_tiles; addr, mask, lat, tma and chk are how the body
            # loads (stacked rows, ct.load order, zero-padded or masked
            # partial tiles, hints, unchecked bounds); grid and exit the
            # blocks and the early exits; iloop the inner loop's statement;
            # carry: separate loop variables or one tuple; cmp: the comparison
            # of a branch on the induction variable; ybase: whether the inner
            # loads depend on the outer trip or are loop invariant; sink: the
            # carried tile stored at the end only or in every iteration;
            # helper: the update written inline, in a helper function, or in
            # one that returns early from its branches; check: ct.static_assert
            # of the shape and dtype of the loaded and carried tiles.
            space.update(loop=('range', 'static', 'while'), dyn=(0, 1), order=('fwd', 'rev', 'step2'),
                         accform=('arg', 'add', 'mm'), body=CUTILE_BODIES, inner=(0, 2, 3),
                         iloop=('range', 'static', 'while'), addr=('index', 'rows', 'order'),
                         mask=('none', 'ragged', 'pad'), shape=CUTILE_LOOP_SHAPES, grid=tuple(CUTILE_GRIDS),
                         exit=CUTILE_EXITS, lat=(0, 2, 8), tma=('auto', 'off', 'on'), chk=(1, 0),
                         carry=('tiles', 'tuple'), cmp=tuple(CUTILE_COMPARES), ybase=('trip', 'fixed'),
                         sink=('end', 'every'), helper=('inline', 'call', 'early'), check=('none', 'shape'),
                         opt=CUTILE_OPT_LEVELS, opt2=CUTILE_OPT_LEVELS)
        else:
            space.update(loop=('pipelined', 'serial', 'unroll', 'unroll_explicit', 'while', 'break'),
                         stages=(0, 1, 2, 3), sched=PIPELINE_SCHEDULES,
                         body=TILELANG_BODIES, inputs=(1, 2), stage_in=('shared', 'fragment'),
                         shape=TILELANG_LOOP_SHAPES, threads=(32, 64, 128, 256), threads2=(32, 64, 128, 256))
            space['trips'] = (1, 2, 3, 4, 6)
        space.update(self.config_space(backend))
        return space

    # ---- legalization -------------------------------------------------------
    def legalize(self, params, backend):
        space = self.space(backend)
        for knob, values in space.items():
            if params.get(knob) not in values:
                params[knob] = values[0]
        for knob in list(params):
            if knob not in space:
                del params[knob]
        if backend == 'cutile':
            return self.legalize_cutile(params)
        shape = parse_shape(params['shape'])
        body = params['body']
        in_dt, acc_dt = params['in_dt'], params['acc_dt']
        integer = not DTYPES[acc_dt].is_float
        if body in ('dot', 'gemm'):
            if in_dt not in ('f16', 'bf16', 'i8') + (('f32',) if backend == 'triton' else ()):
                params['in_dt'] = in_dt = 'f16'
            params['acc_dt'] = acc_dt = 'i32' if in_dt == 'i8' else 'f32'
            if in_dt == 'i8':
                params['k'] = max(params['k'], 32)
            if len(shape) != 2 or min(shape) < (16 if backend == 'triton' else 32):
                params['shape'] = '32x32'
                shape = (32, 32)
        else:
            params['k'] = 16
            if body == 'xor' and not integer:
                params['body'] = body = 'axpy'
            if body in ('count', 'cumsum') and len(shape) != 1:
                params['body'] = body = 'axpy'
        if DTYPES[in_dt].kind == 'uint' or DTYPES[acc_dt].kind == 'uint':
            # unsigned values stay non-negative: no subtraction, no negation
            if body in ('cond', 'ifelse'):
                params['body'] = body = 'axpy'
            if params['coef'] == -1:
                params['coef'] = 1
            if DTYPES[acc_dt].kind == 'uint' and DTYPES[in_dt].kind != 'uint':
                params['in_dt'] = in_dt = 'u8'
        if body != 'axpy':
            params['coef'] = 1
        if backend == 'triton':
            self.legalize_triton_loop(params, shape)
        else:
            self.legalize_tilelang_loop(params, shape)
        trips = params['trips']
        inner = params.get('inner', 0)
        nonneg = DTYPES[in_dt].kind == 'uint'
        # each step adds 1 + inner input values (TileLang: x + y with two inputs)
        terms = (1 + inner) * params.get('inputs', 1)
        value = (0 if nonneg else -2 * terms, 2 * terms)
        size = math.prod(shape) if body == 'cumsum' else shape[-1] if body == 'rsum' else 1
        init = -3 if body == 'max' and not nonneg else 0
        bound = envelope(body, params['coef'], trips, value, params['k'], size, init)
        if not fits(*bound, acc_dt):
            if params['coef'] != 1:
                params['coef'] = 1
                return self.legalize(params, backend)
            if body in ('cumsum', 'rsum', 'count') or not fits(*bound, 'f32' if not integer else 'i32'):
                if params['trips'] > 2:
                    params['trips'] = 2
                    return self.legalize(params, backend)
            params['acc_dt'] = acc_dt = 'i32' if integer and not nonneg else 'i64' if integer else 'f32'
            if not fits(*bound, acc_dt):
                params['acc_dt'] = acc_dt = 'i64' if integer else 'f64'
        if not params['pair']:
            params['warps2' if backend == 'triton' else 'threads2'] = params['warps' if backend == 'triton'
                                                                            else 'threads']
        domain = Domain(0, 2) if nonneg else Domain(-2, 2)
        return {'backend': backend, 'shape': shape, 'in_dt': in_dt, 'acc_dt': acc_dt, 'out_dt': acc_dt,
                'body': body, 'input_domain': domain, 'init': init, 'trips': params['trips'], 'k': params['k'],
                'inner': inner}

    # ---- cuTile legalization -------------------------------------------------
    def legalize_cutile(self, params):
        legalize_cutile_configs(params)
        shape = parse_shape(params['shape'])
        body = params['body']
        in_dt, acc_dt = params['in_dt'], params['acc_dt']
        if body == 'dot':
            if in_dt not in ('f16', 'bf16', 'i8', 'f32'):
                params['in_dt'] = in_dt = 'f16'
            params['acc_dt'] = acc_dt = 'i32' if in_dt == 'i8' else 'f32'
            if in_dt == 'i8':
                params['k'] = max(params['k'], 32)
            if len(shape) != 2 or min(shape) < 16:
                params['shape'] = '32x32'
                shape = (32, 32)
            params['inner'] = 0
            if params['mask'] == 'ragged':
                params['mask'] = 'none'
            if params['accform'] == 'mm' and in_dt not in ('f16', 'f32'):
                params['accform'] = 'add'  # the @ operator keeps the operand type: only exact in f16 and f32
        else:
            params['k'] = 16
            params['accform'] = 'arg'
            if body == 'xor' and DTYPES[acc_dt].is_float:
                params['body'] = body = 'axpy'
            if body == 'rsum' and len(shape) != 2:
                params['body'] = body = 'axpy'
        integer = not DTYPES[acc_dt].is_float
        if DTYPES[in_dt].kind == 'uint' or DTYPES[acc_dt].kind == 'uint':
            # unsigned values stay non-negative: no subtraction, no negation
            if body in ('cond', 'ifelse', 'split'):
                params['body'] = body = 'axpy'
            if params['coef'] == -1:
                params['coef'] = 1
            if DTYPES[acc_dt].kind == 'uint' and DTYPES[in_dt].kind != 'uint':
                params['in_dt'] = in_dt = 'u8'
        if body != 'axpy':
            params['coef'] = 1
        if body != 'split':
            params['cmp'] = 'lt'  # only a branch on the induction variable uses it
        # blocks: columns can only be split where no output tile is shared
        grid = params['grid']
        if CUTILE_GRIDS[grid][1] > 1 and (len(shape) != 2 or body == 'rsum'):
            params['grid'] = grid = 'x2'
        g0, g1, mode = CUTILE_GRIDS[grid]
        if mode == 'stride':
            if params['loop'] == 'static':
                params['loop'] = 'range'  # the first tile is the block's index
            params['order'] = 'fwd'
        if params['loop'] == 'static':
            # unrolled at compile time: no run-time trip count, break or continue
            params['dyn'] = 0
            params['exit'] = 'none'
        if not params['inner']:
            params['iloop'] = 'range'
            params['ybase'] = 'trip'
        if params['exit'] != 'none' or body in ('count', 'argmax', 'total'):
            params['sink'] = 'end'  # the carried tile is not the stored tile
        if params['helper'] == 'early' and body not in ('cond', 'ifelse', 'split'):
            params['helper'] = 'call'  # only a branch has an early return
        if params['mask'] == 'pad' and params['addr'] == 'rows' and len(shape) == 1:
            # stacked 1-D tiles are contiguous: there is no padding between them
            params['mask'] = 'none'
        if params['mask'] == 'pad':
            params['chk'] = 1  # a padded partial tile needs its bounds checked
        # an early exit has to leave something to exit from
        lowest = 1 if params['exit'] == 'none' else 3 if params['order'] == 'step2' else 2
        params['trips'] = max(params['trips'], lowest)
        trips, inner = params['trips'], params['inner']
        nonneg = DTYPES[in_dt].kind == 'uint'
        terms = 1 + inner
        value = (0 if nonneg else -2 * terms, 2 * terms)
        size = (math.prod(shape) if body == 'total' else shape[-1] if body in ('cumsum', 'rsum') else 1)
        init = {'max': 0 if nonneg else -3, 'min': 2 * terms,
                'argmax': 0 if nonneg else -2 * terms - 1}.get(body, 0)
        bound = envelope(body, params['coef'], trips, value, params['k'], size, init)
        if params['exit'] != 'none':
            bound = (bound[0], bound[1] + trips)  # the count of processed tiles is added at the end
        if not fits(*bound, acc_dt):
            if params['coef'] != 1:
                params['coef'] = 1
                return self.legalize_cutile(params)
            if body in ('cumsum', 'rsum', 'count') or not fits(*bound, 'f32' if not integer else 'i32'):
                if trips > max(2, lowest):
                    params['trips'] = max(2, lowest)
                    return self.legalize_cutile(params)
            params['acc_dt'] = acc_dt = 'i32' if integer and not nonneg else 'i64' if integer else 'f32'
            if not fits(*bound, acc_dt):
                params['acc_dt'] = acc_dt = 'i64' if integer else 'f64'
        pair_variants(params, 'cutile')
        return cutile_plan(self, params, shape, nonneg, init)

    @staticmethod
    def legalize_triton_loop(params, shape):
        loop = params['loop']
        if loop != 'tl_range':
            for knob in ('stages', 'unroll', 'flatten', 'disallow', 'ws'):
                params[knob] = 0
        if loop == 'static':
            params['dyn'] = 0
        if loop == 'while' and params['order'] != 'fwd':
            params['order'] = 'fwd'
        if not params['inner']:
            params['flatten'] = 0
        if params['body'] == 'dot':
            params['mask'] = 'none'
            params['inner'] = 0
            params['flatten'] = 0
        else:
            params['accform'] = 'arg'
        if params['addr'] == 'bptr' and params['mask'] == 'ragged':
            params['mask'] = 'none'
        if params['addr'] != 'index' and params['order'] == 'step2':
            params['order'] = 'fwd'
        if params['body'] == 'dot' and len(shape) == 2:
            # multi-buffered operands (num_stages, unrolled copies) fit in shared memory
            size = DTYPES[params['in_dt']].bits // 8
            tile = (shape[0] + shape[1]) * params['k'] * size

            def staged():
                return tile * max(1, params['stages']) * max(1, params['unroll'])
            while params['stages'] > 1 and staged() > 64 * 1024:
                params['stages'] -= 1
            while params['unroll'] > 2 and staged() > 64 * 1024:
                params['unroll'] //= 2

    @staticmethod
    def legalize_tilelang_loop(params, shape):
        loop = params['loop']
        if loop != 'pipelined':
            params['stages'], params['sched'] = 0, 'none'
        body = params['body']
        if body == 'gemm':
            params['stage_in'] = 'shared'
            params['inputs'] = 1
        if body == 'rsum':
            params['stage_in'] = 'fragment'
            params['inputs'] = 1
        if loop == 'break' and params['trips'] < 2:
            params['trips'] = 2
        if params['sched'] != 'none' and params['stages'] < 2:
            params['stages'] = 2
        r, c = shape
        size = DTYPES[params['in_dt']].bits // 8
        k = params['k']
        tile = (r * k + k * c) if body == 'gemm' else r * c * params['inputs']
        while params['stages'] > 1 and tile * size * params['stages'] > 96 * 1024:
            params['stages'] -= 1
        if params['sched'] != 'none' and params['stages'] < 2:
            params['sched'] = 'none'
        for knob in ('threads', 'threads2'):
            while params[knob] > 32 and ((r * c) % params[knob] or (body == 'rsum' and r % params[knob] and
                                                                     params[knob] > r)
                                         or (body == 'gemm' and not warp_partition(r, c, params[knob] // 32,
                                                                                   'Square'))):
                params[knob] //= 2
            if body == 'gemm' and not warp_partition(r, c, params[knob] // 32, 'Square'):
                params[knob] = 128

    # ---- harness ------------------------------------------------------------
    def input_shapes(self, plan):
        if plan['backend'] == 'cutile':
            return plan['x_shape'], plan['y_shape']
        # TileLang checks argument shapes: its tiles are stacked along rows
        shape, trips, k = plan['shape'], plan['trips'], plan['k']
        tilelang = plan['backend'] == 'tilelang'
        if plan['body'] in ('dot', 'gemm'):
            m, n = shape
            if tilelang:
                return (trips * m, k), (trips * k, n)
            return (trips, m, k), (trips, k, n)
        if tilelang:
            return (trips * shape[0], shape[1]), (trips * shape[0], shape[1])
        return (trips,) + shape, (max(1, trips * plan['inner']),) + shape

    def plan_data(self, params, plan):
        return {}

    def order_indices(self, p):
        trips = p['trips']
        order = p.get('order', 'fwd')
        if order == 'rev':
            return list(range(trips - 1, -1, -1))
        return list(range(trips))

    def triton_kernel(self, params, plan):
        p = params
        shape, body = plan['shape'], plan['body']
        acc_t = DTYPES[plan['acc_dt']].triton
        size = math.prod(shape)
        trips = p['trips']
        lines = []
        if body == 'dot':
            m, n = shape
            k = p['k']
            a_offs, b_offs = nd_offsets((m, k)), nd_offsets((k, n))
            a_size, b_size = m * k, k * n
            lines.append(f'    acc = tl.zeros({shape!r}, {acc_t})')
        else:
            offs = nd_offsets(shape)
            lines += [f'    offs = {offs}', f'    acc = tl.full({shape!r}, {plan["init"]}, {acc_t})']
            if body == 'count':
                lines.append(f'    cnt = tl.zeros({shape!r}, tl.int32)')
        loop_var = 't'
        order = p['order']
        if order == 'rev':
            bounds = 'n - 1, -1, -1'
        elif order == 'step2':
            bounds = '0, 2 * n, 2'
        else:
            bounds = '0, n'
        index = 't // 2' if order == 'step2' else 't'
        addr = p['addr']
        if addr == 'ptr':
            start = '(n - 1)' if order == 'rev' else '0'
            if body == 'dot':
                lines += [f'    pa = X + {start} * {a_size} + {a_offs}', f'    pb = Y + {start} * {b_size} + {b_offs}']
            else:
                lines.append(f'    px = X + {start} * {size} + offs')
        elif addr == 'bptr':
            start = 'n - 1' if order == 'rev' else '0'
            rows = shape[0] if len(shape) == 2 else 1
            tile = shape if len(shape) == 2 else (shape[0],)
            if body == 'dot':
                lines += [f'    pa = tl.make_block_ptr(X, shape=(n * {m}, {k}), strides=({k}, 1), '
                          f'offsets=(({start}) * {m}, 0), block_shape=({m}, {k}), order=(1, 0))',
                          f'    pb = tl.make_block_ptr(Y, shape=(n * {k}, {n}), strides=({n}, 1), '
                          f'offsets=(({start}) * {k}, 0), block_shape=({k}, {n}), order=(1, 0))']
            elif len(shape) == 2:
                lines.append(f'    px = tl.make_block_ptr(X, shape=(n * {rows}, {shape[1]}), strides=({shape[1]}, 1), '
                             f'offsets=(({start}) * {rows}, 0), block_shape={tile!r}, order=(1, 0))')
            else:
                lines.append(f'    px = tl.make_block_ptr(X, shape=(n * {size},), strides=(1,), '
                             f'offsets=(({start}) * {size},), block_shape=({size},), order=(0,))')
        step = -1 if order == 'rev' else 1
        loop = p['loop']
        if loop == 'while':
            head = ['    t = 0', '    while t < n:']
        else:
            if loop == 'range':
                it = f'range({bounds})'
            elif loop == 'static':
                it = f'tl.static_range({bounds})'
            else:
                options = []
                for knob, name in (('stages', 'num_stages'), ('unroll', 'loop_unroll_factor')):
                    if p[knob]:
                        options.append(f'{name}={p[knob]}')
                for knob, name in (('flatten', 'flatten'), ('disallow', 'disallow_acc_multi_buffer'),
                                   ('ws', 'warp_specialize')):
                    if p[knob]:
                        options.append(f'{name}=True')
                it = f"tl.range({', '.join([bounds] + options)})"
            head = [f'    for {loop_var} in {it}:']
        lines += head
        inside = []
        if body == 'dot':
            if addr == 'index':
                inside += [f'a = tl.load(X + {index} * {a_size} + {a_offs})',
                           f'b = tl.load(Y + {index} * {b_size} + {b_offs})']
            else:
                inside += ['a = tl.load(pa)', 'b = tl.load(pb)']
            inside.append('acc = tl.dot(a, b, acc)' if p['accform'] == 'arg' else 'acc += tl.dot(a, b)')
            if addr == 'ptr':
                inside += [f'pa += {step * a_size}', f'pb += {step * b_size}']
            elif addr == 'bptr':
                inside += [f'pa = tl.advance(pa, ({step * m}, 0))', f'pb = tl.advance(pb, ({step * k}, 0))']
        else:
            mask = ''
            if p['mask'] == 'ragged':
                inside.append(f'm = offs < {size} - {index} * 3')
                mask = ', mask=m, other=0'
            if addr == 'index':
                inside.append(f'v = tl.load(X + {index} * {size} + offs{mask}).to({acc_t})')
            elif addr == 'ptr':
                inside += [f'v = tl.load(px{mask}).to({acc_t})', f'px += {step * size}']
            elif len(shape) == 2:
                inside += [f'v = tl.load(px).to({acc_t})', f'px = tl.advance(px, ({step * shape[0]}, 0))']
            else:
                inside += [f'v = tl.load(px).to({acc_t})', f'px = tl.advance(px, ({step * size},))']
            if p['inner']:
                inside += [f"for u in range({p['inner']}):",
                           f"    v = v + tl.load(Y + ({index} * {p['inner']} + u) * {size} + offs).to({acc_t})"]
            inside += self.triton_update(body, p['coef'], index)
        lines += ['        ' + line for line in inside]
        if loop == 'while':
            lines.append('        t += 1')
        if body == 'count':
            lines += ['    tl.store(OUT + offs, acc)', f'    tl.store(OUT + {size} + offs, cnt.to({acc_t}))']
        else:
            lines.append(f'    tl.store(OUT + {nd_offsets(shape)}, acc)')
        n_param = 'n' if p['dyn'] else 'n: tl.constexpr'
        return '\n'.join(['@triton.jit', f'def kernel(X, Y, OUT, {n_param}):'] + lines + [
            '', 'def launch(X, Y, out, options):', f'    kernel[(1,)](X, Y, out, {trips}, **options)'])

    @staticmethod
    def triton_update(body, coef, index):
        # Triton computes bf16 max/min and narrow integer arithmetic wider;
        # the carried value keeps its dtype
        if body == 'axpy':
            return [{1: 'acc = (acc + v).to(acc.dtype)', 2: 'acc = (acc * 2 + v).to(acc.dtype)',
                     -1: 'acc = (v - acc).to(acc.dtype)'}[coef]]
        if body == 'max':
            return ['acc = tl.maximum(acc, v).to(acc.dtype)']
        if body == 'xor':
            return ['acc = (acc ^ v).to(acc.dtype)']
        if body == 'cond':
            return [f'acc = tl.where({index} % 2 == 0, acc + v, acc - v).to(acc.dtype)']
        if body == 'ifelse':
            return [f'if {index} % 3 == 0:', '    acc = (acc + v).to(acc.dtype)', 'else:',
                    '    acc = (acc - v).to(acc.dtype)']
        if body == 'cumsum':
            return ['acc = (acc + tl.cumsum(v, 0).to(acc.dtype)).to(acc.dtype)']
        if body == 'count':
            return ['acc = (acc + v).to(acc.dtype)', 'cnt = cnt + (v > 0).to(tl.int32)']
        raise ValueError(body)

    # ---- cuTile -------------------------------------------------------------
    def cutile_kernel(self, params, plan):
        return CuTileLoop(self, params, plan).kernel()

    def cutile_reference(self, params, plan):
        return CuTileLoop(self, params, plan).reference()

    def tilelang_kernel(self, params, plan):
        from .cast import tilelang_launch
        p = params
        shape, body = plan['shape'], plan['body']
        r, c = shape
        k = p['k']
        trips = p['trips']
        t_in = DTYPES[plan['in_dt']].tilelang
        t_acc = DTYPES[plan['acc_dt']].tilelang
        alloc_in = 'T.alloc_shared' if p['stage_in'] == 'shared' else 'T.alloc_fragment'
        lines = []
        if body == 'gemm':
            lines += [f'xs = T.alloc_shared(({r}, {k}), "{t_in}")', f'ws = T.alloc_shared(({k}, {c}), "{t_in}")']
            copies = [f'T.copy(X[t * {r}, 0], xs)', f'T.copy(Y[t * {k}, 0], ws)']
            signature = (f'X: T.Tensor(({trips * r}, {k}), "{t_in}"), Y: T.Tensor(({trips * k}, {c}), "{t_in}"), '
                         f'O: T.Tensor(({r}, {c}), "{t_acc}")')
        else:
            lines.append(f'xs = {alloc_in}(({r}, {c}), "{t_in}")')
            copies = [f'T.copy(X[t * {r}, 0], xs)']
            if p['inputs'] == 2:
                lines.append(f'ys = {alloc_in}(({r}, {c}), "{t_in}")')
                copies.append(f'T.copy(Y[t * {r}, 0], ys)')
            out_shape = (r,) if body == 'rsum' else (r, c)
            signature = (f'X: T.Tensor(({trips * r}, {c}), "{t_in}"), Y: T.Tensor(({trips * r}, {c}), "{t_in}"), '
                         f'O: T.Tensor({out_shape!r}, "{t_acc}")')
        acc_shape = (r,) if body == 'rsum' else (r, c)
        lines.append(f'acc = T.alloc_fragment({acc_shape!r}, "{t_acc}")')
        lines.append(f'T.fill(acc, T.cast({plan["init"]}, "{t_acc}"))' if plan['init'] else 'T.clear(acc)')
        if body == 'rsum':
            lines.append(f'row = T.alloc_fragment(({r},), "{t_in}")')
        compute = self.tilelang_compute(p, plan, r, c)
        statements = copies + compute
        loop = p['loop']
        if loop == 'pipelined':
            options = [f"num_stages={p['stages']}"]
            # order/stage/sync/group annotate top-level statements, not lines
            ncopy = len(copies)
            count = ncopy + sum(1 for line in compute if not line.startswith((' ', 'else')))
            stage = [0] * ncopy + [1] * (count - ncopy)
            if p['sched'] == 'order':
                options += [f'order={list(range(count))}', f'stage={stage}']
            elif p['sched'] == 'reorder':
                order = list(range(ncopy))[::-1] + list(range(ncopy, count))
                options += [f'order={order}', f'stage={stage}']
            elif p['sched'] == 'sync':
                options += [f'order={list(range(count))}', f'stage={stage}', f'sync={[[0, ncopy]]}']
            elif p['sched'] == 'group':
                options += [f'order={list(range(count))}', f'stage={stage}',
                            f'group={[[i] for i in range(count)]}']
            head = [f"for t in T.Pipelined({trips}, {', '.join(options)}):"]
        elif loop == 'serial':
            head = [f'for t in T.serial({trips}):']
        elif loop == 'unroll':
            head = [f'for t in T.unroll({trips}):']
        elif loop == 'unroll_explicit':
            head = [f'for t in T.Unroll({trips}, explicit=True):']
        elif loop == 'while':
            lines.append('t = T.alloc_var("int32", init=0)')
            head = [f'while t < {trips}:']
        else:
            head = [f'for t in T.serial({trips}):', f'    if t == {self.break_at(p)}:', '        T.loop_break()']
        lines += head
        lines += ['    ' + line for line in statements]
        if loop == 'while':
            lines.append('    t = t + 1')
        lines.append('T.copy(acc, O)')
        return tilelang_launch(signature, lines)

    @staticmethod
    def break_at(p):
        return max(1, p['trips'] - 1 - p['coef'] % 2)

    @staticmethod
    def tilelang_compute(p, plan, r, c):
        body = plan['body']
        t_acc = DTYPES[plan['acc_dt']].tilelang
        if body == 'gemm':
            return ['T.gemm(xs, ws, acc)']
        if body == 'rsum':
            return ['T.reduce_sum(xs, row, dim=1)', f'for i in T.Parallel({r}):',
                    f'    acc[i] = acc[i] + T.cast(row[i], "{t_acc}")']
        v = f'T.cast(xs[i, j], "{t_acc}")'
        if p['inputs'] == 2:
            v = f'({v} + T.cast(ys[i, j], "{t_acc}"))'
        loop = f'for i, j in T.Parallel({r}, {c}):'
        if body == 'axpy':
            coef = p['coef']
            expr = {1: f'acc[i, j] + {v}', 2: f'acc[i, j] * T.cast(2, "{t_acc}") + {v}',
                    -1: f'{v} - acc[i, j]'}[coef]
            return [loop, f'    acc[i, j] = {expr}']
        if body == 'max':
            return [loop, f'    acc[i, j] = T.max(acc[i, j], {v})']
        if body == 'cond':
            return ['if t % 2 == 0:', '    ' + loop, f'        acc[i, j] = acc[i, j] + {v}', 'else:', '    ' + loop,
                    f'        acc[i, j] = acc[i, j] - {v}']
        raise ValueError(body)

    def reference(self, params, plan):
        if plan['backend'] == 'cutile':
            return self.cutile_reference(params, plan)
        p = params
        body = plan['body']
        backend = plan['backend']
        lines = ['def reference(x, y):']
        shape = plan['shape']
        if backend == 'triton':
            indices = self.order_indices(p)
        else:
            indices = list(range(p['trips']))
            if p['loop'] == 'break':
                indices = indices[:self.break_at(p)]
        if backend == 'tilelang':
            trips, k = p['trips'], p['k']
            if body == 'gemm':
                lines += [f'    x = x.view({trips}, {shape[0]}, {k})', f'    y = y.view({trips}, {k}, {shape[1]})']
            else:
                lines += [f'    x = x.view({trips}, {shape[0]}, {shape[1]})',
                          f'    y = y.view({trips}, {shape[0]}, {shape[1]})']
        lines.append(f'    acc = torch.full({shape[:1] if body == "rsum" else shape!r}, {float(plan["init"])!r}, '
                     f'dtype=torch.float64)')
        if body == 'count':
            lines.append(f'    cnt = torch.zeros({shape!r}, dtype=torch.float64)')
        size = math.prod(shape)
        lines.append(f'    for t in {indices!r}:')
        if body in ('dot', 'gemm'):
            lines.append('        acc = acc + x[t] @ y[t]')
        else:
            lines.append('        v = x[t].clone()')
            if backend == 'tilelang' and p['inputs'] == 2:
                lines.append('        v = v + y[t]')
            if backend == 'triton' and p['mask'] == 'ragged':
                lines.append(f'        v = torch.where(torch.arange({size}).view({shape!r}) < {size} - t * 3, v, '
                             f'torch.zeros_like(v))')
            if backend == 'triton' and p['inner']:
                lines += [f"        for u in range({p['inner']}):", f"            v = v + y[t * {p['inner']} + u]"]
            if body == 'axpy':
                lines.append('        acc = ' + {1: 'acc + v', 2: 'acc * 2 + v', -1: 'v - acc'}[p['coef']])
            elif body == 'max':
                lines.append('        acc = torch.maximum(acc, v)')
            elif body == 'xor':
                lines.append('        acc = (acc.long() ^ v.long()).double()')
            elif body == 'cond':
                lines.append('        acc = acc + v if t % 2 == 0 else acc - v')
            elif body == 'ifelse':
                lines.append('        acc = acc + v if t % 3 == 0 else acc - v')
            elif body == 'cumsum':
                lines.append('        acc = acc + torch.cumsum(v, 0)')
            elif body == 'count':
                lines += ['        acc = acc + v', '        cnt = cnt + (v > 0).double()']
            elif body == 'rsum':
                lines.append('        acc = acc + v.sum(1)')
        lines.append('    return torch.cat([acc, cnt])' if body == 'count' else '    return acc')
        return '\n'.join(lines)


# ---- cuTile -----------------------------------------------------------------

def cutile_plan(slice_, params, shape, nonneg, init):
    """The legalized plan of a cuTile loop program: the geometry of its
    arrays (how blocks, trips and addressing lay out the inputs), the output
    tile and array, and the loop's iteration sequence of each block."""
    p = params
    body, trips, inner, mask = p['body'], p['trips'], p['inner'], p['mask']
    g0, g1, mode = CUTILE_GRIDS[p['grid']]
    # tiles of the arrays along each axis: stride blocks share one tile space
    ga = (g0, g1) if mode == 'tiles' else (1, 1)
    rank = len(shape)
    if body == 'dot':
        m, n = shape
        cut = p['k'] // 4 + 1 if mask == 'pad' else 0
        canon_x, canon_y = (trips, ga[0] * m, p['k'] - cut), (trips, p['k'], ga[1] * n)
    else:
        big = tuple(ga[d] * shape[d] if d < 2 else shape[d] for d in range(rank))
        cut = shape[-1] // 4 + 1 if mask == 'pad' else 0
        canon_x = (trips,) + big[:-1] + (big[-1] - cut,)
        canon_y = (inner if p['ybase'] == 'fixed' else max(1, trips * inner),) + big

    def host(canon):
        """The array as stored: the trip axis leads, stacks the rows or comes second."""
        if p['addr'] == 'rows':
            return (canon[0] * canon[1],) + canon[2:]
        if p['addr'] == 'order':
            return (canon[1], canon[0]) + canon[2:]
        return canon
    if body == 'rsum':
        out_tile = (shape[0],)
    elif body in ('count', 'argmax'):
        out_tile = (2 * shape[0],) + shape[1:]
    else:
        out_tile = shape
    factors = (g0, g1)[:len(out_tile)]
    out_shape = tuple(f * s for f, s in zip(factors, out_tile)) + out_tile[len(factors):]
    return {'backend': 'cutile', 'shape': shape, 'in_dt': p['in_dt'], 'acc_dt': p['acc_dt'], 'out_dt': p['acc_dt'],
            'body': body, 'input_domain': Domain(0, 2) if nonneg else Domain(-2, 2), 'init': init, 'trips': trips,
            'k': p['k'], 'inner': inner, 'grid': (g0, g1, mode), 'cut': cut, 'out_tile': out_tile,
            'out_shape': out_shape, 'x_shape': host(canon_x), 'y_shape': host(canon_y), 'canon_x': canon_x,
            'canon_y': canon_y, 'rank': rank}


def add(a, b):
    """Source of a + b where either may be the literal 0."""
    return b if a == '0' else a if b == '0' else f'{a} + {b}'


def times(a, k):
    return a if k == 1 else f'{a if a.isidentifier() else f"({a})"} * {k}'


class CuTileLoop:
    """Prints the kernel and the reference of one legalized cuTile loop
    program. Both walk the same structure: the blocks of the grid, each with
    its sequence of (loop value, tile) pairs, an optional early exit and the
    body that updates the carried state."""

    def __init__(self, slice_, params, plan):
        self.slice, self.p, self.plan = slice_, params, plan
        self.shape, self.body = plan['shape'], plan['body']
        self.rank = len(self.shape)
        self.g0, self.g1, self.mode = plan['grid']
        self.stride = self.mode == 'stride'
        # tiles of the arrays along the block axes
        self.ga = (1, 1) if self.stride else (self.g0, self.g1)
        self.t_in, self.t_acc = DTYPES[plan['in_dt']].cutile, DTYPES[plan['acc_dt']].cutile
        self.trips, self.inner = plan['trips'], plan['inner']
        self.exit = params['exit']
        self.size = math.prod(self.shape)
        # the loop variables that carry state across iterations
        self.carried = ['acc'] + (['cnt'] if self.body == 'count' else ['at'] if self.body == 'argmax' else [])
        if self.exit != 'none':
            self.carried.append('done')
        self.tuple = params['carry'] == 'tuple'

    # ---- the iteration sequence ----------------------------------------------
    def stop_after(self):
        """Tiles a break / return leaves after having processed."""
        return max(1, (self.trips + 1) // 2)

    def pairs(self, block):
        """(loop value, tile) of every iteration of a block, in order: the
        value the loop statement binds (the counter of a while loop), and the
        tile that iteration processes."""
        n, loop, order = self.trips, self.p['loop'], self.p['order']
        if self.stride:
            return [(t, t) for t in range(block, n, self.g0)]
        if order == 'step2':
            return [(t, t) for t in range(0, n, 2)]
        if order == 'rev':
            if loop == 'range':
                return [(t, n - 1 - t) for t in range(n)]
            return [(t, t) for t in range(n - 1, -1, -1)]
        return [(t, t) for t in range(n)]

    # ---- kernel ----------------------------------------------------------------
    def kernel(self):
        p, plan = self.p, self.plan
        out = []

        def emit(text, level=0):
            out.append('    ' * level + text)
        body, shape = self.body, self.shape
        stride = self.stride
        if body == 'dot':
            acc_shape = shape
        elif body == 'total':
            acc_shape = ()
        else:
            acc_shape = (shape[0],) if body == 'rsum' else shape
        # blocks
        if stride:
            emit('blk = ct.bid(0)')
            emit('nb = ct.num_blocks(0)')
        else:
            if self.g0 > 1:
                emit('b0 = ct.bid(0)')
            if self.g1 > 1:
                emit('b1 = ct.bid(1)')
        self.c0 = 'b0' if self.g0 > 1 and not stride else '0'
        self.c1 = 'b1' if self.g1 > 1 and not stride else '0'
        # the trip count
        if p['dyn']:
            emit(f'n = {self.num_tiles()}')
        count = 'n' if p['dyn'] else str(self.trips)
        if body == 'split':
            # the split point of a branch on the induction variable: a run-time
            # value (loop-invariant) when the trip count is one
            emit(f'half = {"n" if p["dyn"] else self.trips} // 2')
        # carried state
        emit(f'acc = ct.full({acc_shape!r}, {plan["init"] if body != "dot" else 0}, {self.t_acc})')
        if body == 'count':
            emit(f'cnt = ct.full({shape!r}, 0, ct.int32)')
        if body == 'argmax':
            emit(f'at = ct.full({shape!r}, 0, ct.int32)')
        if self.exit != 'none':
            emit('done = 0')
        if p['check'] == 'shape':
            emit(static_check('acc', acc_shape, plan['acc_dt']))
        if self.tuple:
            emit(f'st = ({", ".join(self.carried)}{"," if len(self.carried) == 1 else ""})')
        if p['mask'] == 'ragged':
            flat = 'ct.arange(%d, dtype=ct.int32)' % self.size if self.rank == 1 else (
                f'ct.reshape(ct.arange({self.size}, dtype=ct.int32), {shape!r})')
            emit(f'flat = {flat}')
        # the loop statement: `value` is what it binds (the induction variable
        # or the counter), `tile` the tile the iteration processes
        loop, order = p['loop'], p['order']
        tile = value = 't'
        bump = None
        if loop == 'while':
            if order == 'rev':
                emit(f't = {count} - 1')
                emit('while t >= 0:')
                bump = 't = t - 1'
            else:
                emit(f't = {"blk" if stride else 0}')
                emit(f'while t < {count}:')
                bump = f't = t + {"nb" if stride else 2 if order == "step2" else 1}'
            if self.exit == 'continue':
                # a continue would skip the step at the end of the body
                emit('i = t', 1)
                emit(bump, 1)
                bump = None
                tile = value = 'i'
        else:
            if loop == 'static':
                bounds = {'rev': f'{count} - 1, -1, -1', 'step2': f'0, {count}, 2'}.get(order, count)
                emit(f'for t in ct.static_iter(range({bounds})):')
            elif stride:
                emit(f'for t in range(blk, {count}, nb):')
            elif order == 'step2':
                emit(f'for t in range(0, {count}, 2):')
            else:
                emit(f'for t in range({count}):')
            if order == 'rev' and loop == 'range':
                # a constant negative range step is not supported: count the other way
                emit(f'i = {count} - 1 - t', 1)
                tile = 'i'
        if self.tuple:
            emit(self.unpack(), 1)
        # an early exit before the tile is loaded
        if self.exit == 'break':
            emit(f'if done >= {self.stop_after()}:', 1)
            emit('break', 2)
        elif self.exit == 'continue':
            emit(f'if {value} % 2 == 1:', 1)
            emit('continue', 2)
        for line, level in self.update(tile, value):
            emit(line, level + 1)
        if p['sink'] == 'every':
            emit(self.store_line('acc'), 1)
        if self.exit != 'none':
            emit('done = done + 1', 1)
        if self.tuple:
            emit(self.pack(), 1)
        if self.exit == 'breakend':
            emit(f'if done >= {self.stop_after()}:', 1)
            emit('break', 2)
        elif self.exit == 'return':
            emit(f'if done >= {self.stop_after()}:', 1)
            for line in self.store():
                emit(line, 2)
            emit('return', 2)
        if bump:
            emit(bump, 1)
        if self.tuple:
            emit(self.unpack())
        for line in self.store():
            emit(line)
        grid = (self.g0, self.g1, 1)
        return '\n'.join(self.helper() + ['@ct.kernel', 'def kernel(X, Y, OUT):'] + ['    ' + line for line in out]
                         + cutile_launch(grid=grid))

    def unpack(self):
        names = self.carried
        return f'{names[0]} = st[0]' if len(names) == 1 else f'{", ".join(names)} = st'

    def pack(self):
        names = self.carried
        return f'st = ({", ".join(names)}{"," if len(names) == 1 else ""})'

    def order_kw(self):
        """The order= under which a stored (rows, trips, ...) array reads as (trips, rows, ...)."""
        rank = len(self.plan['canon_x'])
        return "'F'" if rank == 2 else repr((1, 0) + tuple(range(2, rank)))

    def num_tiles(self):
        """ct.num_tiles of the input array along the trip axis."""
        p = self.p
        if self.body == 'dot':
            tile = (self.shape[0], p['k'])
        else:
            tile = self.shape
        if p['addr'] == 'rows':
            # the rows hold ga[0] tiles of every trip
            call = f'ct.num_tiles(X, 0, shape={tile!r})'
            if self.ga[0] == 1:
                return call
            return f'ct.cdiv(ct.assume_divisible_by({call}, {self.ga[0]}), {self.ga[0]})'
        wide = (1,) + tile
        if p['addr'] == 'order':
            return f'ct.num_tiles(X, 0, shape={wide!r}, order={self.order_kw()})'
        return f'ct.num_tiles(X, 0, shape={wide!r})'

    def load(self, which, trip):
        """A ct.load of one tile of the input arrays for the current block:
        X (which = x, or a for a dot) and Y (y, or b)."""
        p = self.p
        hint = cutile_hint(p) + ('' if p['chk'] else ', check_bounds=False')
        arr = 'X' if which in ('x', 'a') else 'Y'
        if which == 'a':
            tile, coord = (self.shape[0], p['k']), (self.c0, '0')
        elif which == 'b':
            tile, coord = (p['k'], self.shape[1]), ('0', self.c1)
        else:
            tile = self.shape
            coord = ((self.c0, self.c1) + ('0',) * (self.rank - 2))[:self.rank]
        if p['mask'] == 'pad' and which in ('x', 'a'):
            hint = ', padding_mode=ct.PaddingMode.ZERO' + hint
        trip = f'({trip})' if ' ' in trip else trip
        if p['addr'] == 'rows':
            first = trip if which == 'b' else add(times(trip, self.ga[0]), coord[0])
            rest = (coord[1],) if which == 'b' else coord[1:]
            index = (first,) + tuple(rest)
            return f'ct.load({arr}, index=({", ".join(index)}{"," if len(index) == 1 else ""}), shape={tile!r}{hint})'
        order = f', order={self.order_kw()}' if p['addr'] == 'order' else ''
        index = (trip,) + tuple(coord)
        return (f'ct.reshape(ct.load({arr}, index=({", ".join(index)}), shape={(1,) + tile!r}{order}{hint}), '
                f'{tile!r})')

    def update(self, tile, value):
        """(statement, indentation) pairs of one iteration: loads, mask,
        inner loop and the update of the carried state (inline, or a call of
        the helper function that holds it)."""
        lines = self.loads(tile)
        if self.p['helper'] == 'inline':
            lines += self.change(tile, value)
        else:
            state = self.carried[:-1] if self.exit != 'none' else self.carried
            operands = ['a', 'b'] if self.body == 'dot' else ['v']
            lines.append((f'{", ".join(state)} = _step({", ".join(state + operands + self.extras(tile, value))})', 0))
        if self.p['check'] == 'shape':
            # the carried tile keeps its type through the body
            lines.append((static_check('acc', self.acc_shape(), self.plan['acc_dt']), 0))
        return lines

    def acc_shape(self):
        if self.body == 'dot':
            return self.shape
        return () if self.body == 'total' else (self.shape[0],) if self.body == 'rsum' else self.shape

    def extras(self, tile, value):
        """The scalars the update reads besides the tiles: the tile index, the loop value and the split point."""
        if self.body in ('cond', 'ifelse', 'argmax'):
            return [tile]
        if self.body == 'split':
            return [value, 'half']
        return []

    def helper(self):
        """The definition of the helper function holding the update, or []."""
        if self.p['helper'] == 'inline':
            return []
        state = self.carried[:-1] if self.exit != 'none' else self.carried
        operands = ['a', 'b'] if self.body == 'dot' else ['v']
        names = {'cond': ['i'], 'ifelse': ['i'], 'argmax': ['i'], 'split': ['j', 'half']}.get(self.body, [])
        lines = [f'def _step({", ".join(state + operands + names)}):']
        if self.p['helper'] == 'early':
            # a branch returns from each arm, as the Python source would
            if self.body == 'cond':
                lines += ['    if i % 2 == 0:', '        return acc + v', '    return acc - v']
            elif self.body == 'ifelse':
                lines += ['    if i % 3 == 0:', '        return acc + v', '    return acc - v']
            else:
                lines += [f'    if j {CUTILE_COMPARES[self.p["cmp"]]} half:', '        return acc + v',
                          '    return acc - v']
            return lines + ['', '']
        lines += ['    ' + '    ' * level + line for line, level in self.change('i', 'j')]
        lines.append(f'    return {", ".join(state)}')
        return lines + ['', '']

    def loads(self, tile):
        """The loads of one iteration, the mask on them, the conversion to the accumulator type and the inner loop."""
        p, body = self.p, self.body
        t_acc, shape = self.t_acc, self.shape
        lines = []
        check = p['check'] == 'shape'
        if body == 'dot':
            lines.append((f'a = {self.load("a", tile)}', 0))
            lines.append((f'b = {self.load("b", tile)}', 0))
            if check:
                lines.append((static_check('a', (shape[0], p['k']), self.plan['in_dt']), 0))
                lines.append((static_check('b', (p['k'], shape[1]), self.plan['in_dt']), 0))
            return lines
        lines.append((f'v = {self.load("x", tile)}', 0))
        if check:
            lines.append((static_check('v', shape, self.plan['in_dt']), 0))
        if p['mask'] == 'ragged':
            lines.append((f'v = ct.where(flat < {self.size} - {times(tile, 3)}, v, '
                          f'ct.full({shape!r}, 0, {self.t_in}))', 0))
        lines.append((f'v = ct.astype(v, {t_acc})', 0))
        if check:
            lines.append((static_check('v', shape, self.plan['acc_dt']), 0))
        if self.inner:
            trip = f'{tile} * {self.inner} + u' if p['ybase'] == 'trip' else 'u'
            term = f'v = v + ct.astype({self.load("y", trip)}, {t_acc})'
            kind = p['iloop']
            if kind == 'while':
                lines += [('u = 0', 0), (f'while u < {self.inner}:', 0), (term, 1), ('u = u + 1', 1)]
            else:
                it = f'range({self.inner})' if kind == 'range' else f'ct.static_iter(range({self.inner}))'
                lines += [(f'for u in {it}:', 0), (term, 1)]
        return lines

    def change(self, tile, value):
        """The update of the carried tiles from the loaded ones."""
        p, body = self.p, self.body
        t_acc, shape = self.t_acc, self.shape
        lines = []
        if body == 'dot':
            zeros = f'ct.full({shape!r}, 0, {t_acc})'
            update = {'arg': 'acc = ct.mma(a, b, acc)', 'add': f'acc = acc + ct.mma(a, b, {zeros})',
                      'mm': f'acc = acc + ct.astype(a @ b, {t_acc})'}[p['accform']]
            return [(update, 0)]
        coef = p['coef']
        if body == 'axpy':
            lines.append(({1: 'acc = acc + v', 2: 'acc = acc * 2 + v', -1: 'acc = v - acc'}[coef], 0))
        elif body == 'max':
            lines.append(('acc = ct.maximum(acc, v)', 0))
        elif body == 'min':
            lines.append(('acc = ct.minimum(acc, v)', 0))
        elif body == 'xor':
            lines.append(('acc = acc ^ v', 0))
        elif body == 'cond':
            lines.append((f'acc = ct.where({tile} % 2 == 0, acc + v, acc - v)', 0))
        elif body == 'ifelse':
            lines += [(f'if {tile} % 3 == 0:', 0), ('acc = acc + v', 1), ('else:', 0), ('acc = acc - v', 1)]
        elif body == 'split':
            lines += [(f'if {value} {CUTILE_COMPARES[p["cmp"]]} half:', 0), ('acc = acc + v', 1), ('else:', 0),
                      ('acc = acc - v', 1)]
        elif body == 'cumsum':
            lines.append((f'acc = acc + ct.cumsum(v, axis={self.rank - 1})', 0))
        elif body == 'count':
            lines += [('acc = acc + v', 0), ('cnt = cnt + ct.astype(v > 0, ct.int32)', 0)]
        elif body == 'rsum':
            lines.append(('acc = acc + ct.sum(v, axis=1)', 0))
        elif body == 'total':
            lines.append(('acc = acc + ct.sum(v)', 0))
        elif body == 'argmax':
            lines += [('take = v > acc', 0), ('acc = ct.where(take, v, acc)', 0),
                      (f'at = ct.where(take, {tile}, at)', 0)]
        return lines

    def store(self):
        """The epilogue: add the count of processed tiles, join the second
        carried tile, store the block's output tile."""
        p, plan, body = self.p, self.plan, self.body
        t_acc = self.t_acc
        lines = []
        result = 'acc'
        if self.exit != 'none':
            lines.append(f'res = acc + ct.astype(done, {t_acc})')
            result = 'res'
        if body == 'total':
            lines.append(f'res = ct.full({self.shape!r}, 0, {t_acc}) + {result}')
            result = 'res'
        elif body == 'count':
            lines.append(f'res = ct.cat(({result}, ct.astype(cnt, {t_acc})), 0)')
            result = 'res'
        elif body == 'argmax':
            lines.append(f'res = ct.cat(({result}, ct.astype(at, {t_acc})), 0)')
            result = 'res'
        if p['check'] == 'shape':
            lines.append(static_check(result, plan['out_tile'], plan['acc_dt']))
        lines.append(self.store_line(result))
        return lines

    def store_line(self, result):
        """The ct.store of a tile into the block's output tile."""
        p, plan = self.p, self.plan
        out_rank = len(plan['out_tile'])
        if self.stride:
            index = ('blk',) + ('0',) * (out_rank - 1)
        else:
            index = ((self.c0, self.c1) + ('0',) * (out_rank - 2))[:out_rank]
        hint = cutile_hint(p) + ('' if p['chk'] else ', check_bounds=False')
        return f'ct.store(OUT, index=({", ".join(index)}{"," if len(index) == 1 else ""}), tile={result}{hint})'

    # ---- reference --------------------------------------------------------------
    def reference(self):
        p, plan, body = self.p, self.plan, self.body
        # the Triton reference is the cuTile one where the programs coincide
        simple = (plan['grid'] == (1, 1, 'tiles') and self.exit == 'none' and p['addr'] == 'index'
                  and p['order'] != 'step2' and p['mask'] != 'pad' and self.rank <= 2 and p['ybase'] == 'trip'
                  and body in TRITON_BODIES and (self.rank == 1 or body not in ('count', 'cumsum')))
        if simple:
            return self.slice.reference(p, dict(plan, backend='triton'))
        trips, inner, shape, rank = self.trips, self.inner, self.shape, self.rank
        g0, g1 = self.g0, self.g1
        lines = ['def reference(x, y):']
        addr = p['addr']
        # both inputs as (trip, rows, cols)
        for name, canon in (('x', plan['canon_x']), ('y', plan['canon_y'])):
            if addr == 'rows':
                lines.append(f'    {name} = {name}.reshape({canon!r})')
            elif addr == 'order':
                lines.append(f'    {name} = {name}.permute({(1, 0) + tuple(range(2, len(canon)))!r})')
        if plan['cut']:
            lines.append(f"    x = torch.nn.functional.pad(x, (0, {plan['cut']}))")
        out_tile, out_shape = plan['out_tile'], plan['out_shape']
        lines.append(f'    out = torch.zeros({out_shape!r}, dtype=torch.float64)')
        lines.append(f'    pairs = {{{", ".join(f"{b}: {self.pairs(b)!r}" for b in range(g0))}}}'
                     if self.stride else f'    pairs = {self.pairs(0)!r}')
        lines.append(f'    for b1 in range({g1}):')
        lines.append(f'        for b0 in range({g0}):')
        ind = '            '
        if self.stride:
            lines += [f'{ind}xb, yb = x, y']
        elif body == 'dot':
            m, n = shape
            lines += [f'{ind}xb = x[:, b0 * {m}:(b0 + 1) * {m}, :]', f'{ind}yb = y[:, :, b1 * {n}:(b1 + 1) * {n}]']
        elif rank == 1:
            lines += [f'{ind}xb = x[:, b0 * {shape[0]}:(b0 + 1) * {shape[0]}]',
                      f'{ind}yb = y[:, b0 * {shape[0]}:(b0 + 1) * {shape[0]}]']
        else:
            sl = f'b0 * {shape[0]}:(b0 + 1) * {shape[0]}, b1 * {shape[1]}:(b1 + 1) * {shape[1]}'
            lines += [f'{ind}xb = x[:, {sl}]', f'{ind}yb = y[:, {sl}]']
        acc_shape = (shape[0],) if body == 'rsum' else () if body == 'total' else shape
        init = float(plan['init']) if body != 'dot' else 0.0
        lines.append(f'{ind}acc = torch.full({acc_shape!r}, {init!r}, dtype=torch.float64)')
        if body == 'count':
            lines.append(f'{ind}cnt = torch.zeros({shape!r}, dtype=torch.float64)')
        if body == 'argmax':
            lines.append(f'{ind}at = torch.zeros({shape!r}, dtype=torch.float64)')
        if body == 'split':
            lines.append(f'{ind}half = {trips} // 2')
        lines.append(f'{ind}done = 0')
        iterate = 'pairs[b0]' if self.stride else 'pairs'
        lines.append(f'{ind}for value, tile in {iterate}:')
        body_ind = ind + '    '
        stop = self.stop_after()
        if self.exit == 'break':
            lines.append(f'{body_ind}if done >= {stop}:')
            lines.append(f'{body_ind}    break')
        elif self.exit == 'continue':
            lines += [f'{body_ind}if value % 2 == 1:', f'{body_ind}    continue']
        if body == 'dot':
            lines.append(f'{body_ind}acc = acc + xb[tile] @ yb[tile]')
        else:
            lines.append(f'{body_ind}v = xb[tile].clone()')
            if p['mask'] == 'ragged':
                lines.append(f'{body_ind}v = torch.where(torch.arange({self.size}).view({shape!r}) < '
                             f'{self.size} - tile * 3, v, torch.zeros_like(v))')
            if inner:
                row = f'tile * {inner} + u' if p['ybase'] == 'trip' else 'u'
                lines += [f'{body_ind}for u in range({inner}):', f'{body_ind}    v = v + yb[{row}]']
            lines += [f'{body_ind}{line}' for line in self.reference_update()]
        lines.append(f'{body_ind}done += 1')
        if self.exit in ('breakend', 'return'):
            lines += [f'{body_ind}if done >= {stop}:', f'{body_ind}    break']
        if self.exit != 'none':
            lines.append(f'{ind}acc = acc + done')
        result = 'acc'
        if body == 'total':
            lines.append(f'{ind}res = torch.zeros({shape!r}, dtype=torch.float64) + acc')
            result = 'res'
        elif body in ('count', 'argmax'):
            lines.append(f"{ind}res = torch.cat([acc, {'cnt' if body == 'count' else 'at'}], 0)")
            result = 'res'
        r = out_tile[0]
        rest = ', '.join(f'0:{n}' for n in out_tile[2:])
        if len(out_tile) == 1:
            target = f'b0 * {r}:(b0 + 1) * {r}'
        elif self.stride:
            target = f'b0 * {r}:(b0 + 1) * {r}, 0:{out_tile[1]}'
        else:
            c = out_tile[1]
            target = f'b0 * {r}:(b0 + 1) * {r}, b1 * {c}:(b1 + 1) * {c}'
        if len(out_tile) > 2:
            target += ', ' + rest
        lines.append(f'{ind}out[{target}] = {result}')
        lines.append('    return out')
        return '\n'.join(lines)

    def reference_update(self):
        p, body = self.p, self.body
        if body == 'axpy':
            return ['acc = ' + {1: 'acc + v', 2: 'acc * 2 + v', -1: 'v - acc'}[p['coef']]]
        if body == 'max':
            return ['acc = torch.maximum(acc, v)']
        if body == 'min':
            return ['acc = torch.minimum(acc, v)']
        if body == 'xor':
            return ['acc = (acc.long() ^ v.long()).double()']
        if body == 'cond':
            return ['acc = acc + v if tile % 2 == 0 else acc - v']
        if body == 'ifelse':
            return ['acc = acc + v if tile % 3 == 0 else acc - v']
        if body == 'split':
            return [f'acc = acc + v if value {CUTILE_COMPARES[p["cmp"]]} half else acc - v']
        if body == 'cumsum':
            return [f'acc = acc + torch.cumsum(v, {self.rank - 1})']
        if body == 'count':
            return ['acc = acc + v', 'cnt = cnt + (v > 0).double()']
        if body == 'rsum':
            return ['acc = acc + v.sum(1)']
        if body == 'total':
            return ['acc = acc + v.sum()']
        if body == 'argmax':
            return ['take = v > acc', 'acc = torch.where(take, v, acc)',
                    'at = torch.where(take, torch.full_like(at, tile), at)']
        raise ValueError(body)
