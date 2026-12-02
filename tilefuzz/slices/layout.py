"""Shape operations chained over a tile in some layout.

Triton lowers every shape operation (reshape, permute, trans, expand_dims /
broadcast_to, join / split / interleave, cat, flip, sort, gather, ravel)
through layout conversions whose correctness depends on the layout the
value arrives in: a load's blocked layout, a value computed from aranges,
an MMA accumulator, a scan, or a reduction broadcast back. TileLang's
equivalents are buffer views and copies between shared memory and register
fragments: T.reshape, T.view, T.transpose, region copies, index remapping,
swizzled shared layouts and reductions broadcast back. A program produces a
tile one way, applies up to three shape operations and stores the result.
Values are small integers whose growth is bounded during legalization, so
the reference (the same operations in torch) is exact.

cuTile chains the same way over reshape, permute, transpose of any two axes,
expand_dims + broadcast_to, cat, extract, insert, keep-dims reductions, scans
and bitcast, on tiles that come from a (possibly transposed) load, aranges, a
mma accumulator, a cumsum, a broadcast reduction or a select between a load
and aranges. Operations without a cuTile counterpart (sort, gather, flip) are
built from the ones it has: flip is a tree of extract and cat on the binary
digits of the axis. The cuTile references run the same torch lines as
Triton's wherever the operation is the same.
"""
import itertools
import math

from .base import CUTILE_OPT_LEVELS, Slice, legalize_cutile_configs, pair_variants, parse_shape
from .cast import CUTILE_COMBINES, cutile_axis_index, cutile_launch
from .dtypes import DTYPES, Domain
from .gemm import warp_partition

MAX_NUMEL = 8192
# Largest integer magnitude a dtype holds exactly.
EXACT = {'f16': 2048, 'bf16': 256, 'f32': 2 ** 24, 'f64': 2 ** 53, 'i8': 127, 'i16': 32767, 'i32': 2 ** 31 - 1,
         'i64': 2 ** 63 - 1, 'u8': 255}
TRITON_SOURCES = ('load', 'arange', 'dot', 'cumsum', 'bcast')
TRITON_OPS = ('none', 'reshape', 'permute', 'trans', 'expand', 'join', 'split', 'interleave', 'flip', 'sort',
              'gather', 'cat', 'sumkeep', 'convert', 'ravel')
TRITON_DT = ('f32', 'f16', 'bf16', 'f64', 'i8', 'i16', 'i32', 'i64', 'u8')
TRITON_LAYOUT_SHAPES = ('128', '256', '1024', '16x16', '16x32', '32x16', '64x8', '8x64', '2x128', '32x32', '64x64',
                        '4x8x8', '2x16x4', '2x4x32', '8x2x16')
TILELANG_SOURCES = ('shared', 'fragment', 'gemm', 'reduce')
TILELANG_OPS = ('none', 'transpose', 'reshape', 'view', 'region', 'shift', 'scale', 'rbcast', 'swizzle', 'copy')
TILELANG_DT = ('f16', 'bf16', 'f32', 'f64', 'i8', 'i16', 'i32', 'i64', 'u8')
TILELANG_LAYOUT_SHAPES = ('16x16', '16x32', '32x16', '32x32', '32x64', '64x32', '64x64', '16x128', '128x16', '64x128')
TWIN = {'f16': 'i16', 'bf16': 'i16', 'f32': 'i32', 'f64': 'i64', 'i16': 'f16', 'i32': 'f32', 'i64': 'f64'}
STEPS = 3
# cuTile: tiles come from a (transposed) load, aranges, a ct.astile literal,
# ct.mma or a matmul, ct.cumsum, a broadcast ct.sum or a ct.where between a
# load and aranges; ct.bitcast
# targets are the same-width formats; the number of spellings of each
# operation (function, method, indexing, an equivalent built from other
# operations) is the range of its style knob.
CUTILE_SOURCES = ('load', 'arange', 'dot', 'cumsum', 'bcast', 'merge', 'literal')
MAX_LITERAL = 256  # elements of a tile written out as a ct.astile literal
CUTILE_OPS = ('none', 'reshape', 'permute', 'trans', 'expand', 'join', 'split', 'interleave', 'flip', 'cat',
              'sumkeep', 'redkeep', 'convert', 'ravel', 'extract', 'insert', 'scan', 'mask', 'view')
CUTILE_LAYOUT_SHAPES = TRITON_LAYOUT_SHAPES + ('2x4x4x8', '4x4x4x4')
CUTILE_VIEW = {'f16': ('i16',), 'bf16': ('i16',), 'f32': ('i32',), 'f64': ('i64',), 'i16': ('f16', 'bf16'),
               'i32': ('f32',), 'i64': ('f64',), 'i8': ('u8',), 'u8': ('i8',)}
CUTILE_STYLES = {'reshape': 3, 'permute': 3, 'trans': 3, 'expand': 3, 'join': 2, 'cat': 2, 'split': 2,
                 'sumkeep': 3, 'redkeep': 3, 'convert': 2, 'ravel': 3, 'extract': 2, 'insert': 2, 'scan': 2,
                 'view': 3}
CUTILE_DT = TRITON_DT
MAX_RANK = 6  # tile ranks a chain may reach
MAX_FLIP = 64  # a flip is a tree over the binary digits of its axis: bound the depth
# A tile holding reinterpreted bit patterns (after ct.bitcast) may be moved
# but not computed on: its values can be NaNs or subnormals.
CUTILE_ARITHMETIC = ('sumkeep', 'redkeep', 'convert', 'scan', 'view')


def fits(bound, nonneg, dt):
    return bound <= EXACT[dt] and (nonneg or dt != 'u8')


def reshapes(shape, max_rank):
    """Power-of-two shapes of the same size, other than shape itself."""
    numel = math.prod(shape)
    log = numel.bit_length() - 1
    found = []
    for rank in range(1, max_rank + 1):
        for parts in itertools.product(range(1, log + 1), repeat=rank):
            if sum(parts) == log:
                candidate = tuple(2 ** p for p in parts)
                if candidate != tuple(shape):
                    found.append(candidate)
    return found


def nth_permutation(rank, k):
    perms = [p for p in itertools.permutations(range(rank)) if list(p) != list(range(rank))]
    return perms[k % len(perms)]


def arange(dim, rank, size):
    index = ['None'] * rank
    index[dim] = ':'
    suffix = '' if rank == 1 else '[' + ', '.join(index) + ']'
    return f'tl.arange(0, {size}){suffix}'


def nd_offsets(shape):
    strides = [math.prod(shape[i + 1:]) for i in range(len(shape))]
    return ' + '.join(f'{arange(d, len(shape), n)} * {s}' for d, (n, s) in enumerate(zip(shape, strides)))


def torch_index(dim, rank, size):
    view = [1] * rank
    view[dim] = size
    return f'torch.arange({size}).view({tuple(view)!r})'


def compositions(total, parts):
    """Ways to write total as an ordered sum of `parts` positive integers, in
    the order itertools.product enumerates them."""
    if parts == 1:
        yield (total,)
        return
    for first in range(1, total - parts + 2):
        for rest in compositions(total - first, parts - 1):
            yield (first,) + rest


def cutile_reshapes(shape, max_rank):
    """reshapes() without enumerating every tuple of exponents."""
    log = math.prod(shape).bit_length() - 1
    return [candidate for rank in range(1, max_rank + 1)
            for candidate in (tuple(2 ** p for p in parts) for parts in compositions(log, rank))
            if candidate != tuple(shape)]


def unit_index(rank, axis, value):
    """(0, ..., value at axis, ..., 0): an index into a grid of sub-tiles."""
    return tuple(value if d == axis else 0 for d in range(rank))


def cutile_order(kind, rank):
    """The ct.load / ct.store `order` of a layout kind, or None for the
    default one: 'F' reverses the axes, 'swap' exchanges the last two. Both
    are their own inverse, so the array and the tile space read the same
    permutation whichever way the permutation is applied."""
    if kind == 'F' and rank >= 2:
        return tuple(range(rank - 1, -1, -1))
    if kind == 'swap' and rank >= 2:
        return tuple(range(rank - 2)) + (rank - 1, rank - 2)
    return None


def cutile_hint(params):
    """Keyword arguments of ct.load / ct.store from the latency and TMA knobs."""
    hint = f', latency={params["lat"]}' if params['lat'] else ''
    if params['tma'] != 'auto':
        hint += f', allow_tma={params["tma"] == "on"}'
    return hint


class LayoutSlice(Slice):
    name = 'layout'
    backends = ('triton', 'tilelang', 'cutile')
    SIMPLEST = {'source': {'triton': 'load', 'tilelang': 'shared', 'cutile': 'load'}, 'dt': 'f32',
                'store': 'native', 'out_dt': 'same', 'op1': 'none', 'op2': 'none', 'op3': 'none', 'arg1': 0,
                'arg2': 0, 'arg3': 0, 'scope1': 'shared', 'scope2': 'shared', 'scope3': 'shared', 'k': 16,
                'style1': 0, 'style2': 0, 'style3': 0, 'lorder': 'C', 'check': 'none'}

    def space(self, backend):
        if backend == 'triton':
            space = {'source': TRITON_SOURCES, 'dt': TRITON_DT, 'shape': TRITON_LAYOUT_SHAPES, 'k': (16, 32, 64),
                     'store': ('native', 'flat'), 'out_dt': ('same',) + TRITON_DT, 'pair': (0, 1),
                     'warps': (1, 2, 4, 8), 'warps2': (1, 2, 4, 8)}
            ops = TRITON_OPS
        elif backend == 'cutile':
            # lorder: the order= of the loads (and of the operands of a dot);
            # store: the tile as it is, flattened, or stored with order=; acc
            # and prec: the accumulator of ct.mma (mm: the @ operator, which
            # keeps the operand type) and the operand precision; check: a
            # ct.static_assert of the shape and dtype after every step, which
            # makes cuTile's own inference an oracle at compile time;
            # lat and tma: latency and allow_tma of every load and store.
            space = {'source': CUTILE_SOURCES, 'dt': CUTILE_DT, 'shape': CUTILE_LAYOUT_SHAPES, 'k': (16, 32, 64),
                     'store': ('native', 'flat', 'rev', 'swap'), 'out_dt': ('same',) + CUTILE_DT, 'pair': (0, 1),
                     'lorder': ('C', 'F', 'swap'), 'acc': ('f32', 'f16', 'mm'), 'prec': ('ieee', 'tf32'),
                     'lat': (0, 2, 8), 'tma': ('auto', 'off', 'on'), 'check': ('none', 'shape'),
                     'opt': CUTILE_OPT_LEVELS, 'opt2': CUTILE_OPT_LEVELS}
            ops = CUTILE_OPS
        else:
            space = {'source': TILELANG_SOURCES, 'dt': TILELANG_DT, 'shape': TILELANG_LAYOUT_SHAPES,
                     'k': (16, 32, 64), 'out_dt': ('same',) + TILELANG_DT, 'pair': (0, 1),
                     'threads': (32, 64, 128, 256), 'threads2': (32, 64, 128, 256)}
            ops = TILELANG_OPS
        for i in range(1, STEPS + 1):
            space[f'op{i}'] = ops
            space[f'arg{i}'] = tuple(range(8))
            if backend == 'tilelang':
                space[f'scope{i}'] = ('shared', 'fragment')
            if backend == 'cutile':
                space[f'style{i}'] = (0, 1, 2)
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
            plan = self.legalize_cutile(params)
        else:
            plan = (self.legalize_triton(params) if backend == 'triton' else self.legalize_tilelang(params))
        plan['backend'] = backend
        plan['input_domain'] = Domain(0 if plan['in_dt'] == 'u8' else -3, 3)
        if backend == 'cutile':
            pair_variants(params, backend)
        elif not params['pair']:
            params['warps2' if backend == 'triton' else 'threads2'] = params['warps' if backend == 'triton'
                                                                            else 'threads']
        return plan

    def legalize_triton(self, params):
        dt = params['dt']
        source = params['source']
        shape = parse_shape(params['shape'])
        if source == 'dot':
            if dt not in ('f16', 'bf16', 'f32', 'i8'):
                params['dt'] = dt = 'f16'
            if len(shape) != 2 or min(shape) < 16:
                params['shape'] = '32x32'
                shape = (32, 32)
            if dt == 'i8':
                params['k'] = max(params['k'], 32)
            cur, bound = ('i32' if dt == 'i8' else 'f32'), 9 * params['k']
        else:
            params['k'] = 16
            cur, bound = dt, 3
            if source in ('cumsum', 'bcast'):
                axis = params['arg1'] % len(shape)
                grown = 3 * shape[axis] if source == 'cumsum' else 3 * (shape[axis] + 1)
                promoted = {'bf16': 'f32' if source == 'cumsum' else 'bf16', 'i8': 'i32', 'i16': 'i32'}.get(dt, dt)
                if dt == 'u8' or not fits(grown, False, promoted):
                    params['source'] = source = 'load'
                else:
                    cur, bound = promoted, grown
        nonneg = cur == 'u8'
        steps = []
        for i in range(1, STEPS + 1):
            op, arg = params[f'op{i}'], params[f'arg{i}']
            step = self.triton_step(op, arg, shape, cur, bound, nonneg)
            if step is None:
                params[f'op{i}'] = op = 'none'
            if op == 'none':
                # arg1 also picks the cumsum/bcast source axis: keep it, or a
                # second legalization reads another axis and another bound.
                if i != 1 or source not in ('cumsum', 'bcast'):
                    params[f'arg{i}'] = 0
                continue
            steps.append(step)
            shape, cur, bound = step['shape'], step['dt'], step['bound']
        out = params['out_dt']
        if out != 'same' and (out == cur or not fits(bound, nonneg, out)):
            params['out_dt'] = out = 'same'
        if len(shape) == 1:
            params['store'] = 'native'
        return {'in_dt': dt, 'source': source, 'shape0': parse_shape(params['shape']), 'steps': steps,
                'final_shape': shape, 'final_dt': cur, 'out_dt': cur if out == 'same' else out,
                'k': params['k'], 'axis0': params['arg1'] % len(parse_shape(params['shape']))}

    def triton_step(self, op, arg, shape, dt, bound, nonneg):
        """One legal step on (shape, dt, bound) or None."""
        rank, numel = len(shape), math.prod(shape)
        step = {'op': op, 'shape': shape, 'dt': dt, 'bound': bound}
        if op == 'none':
            return step
        if op == 'reshape':
            options = reshapes(shape, 4)
            step['shape'] = options[arg % len(options)]
        elif op == 'permute':
            if rank < 2:
                return None
            step['perm'] = nth_permutation(rank, arg)
            step['shape'] = tuple(shape[p] for p in step['perm'])
        elif op == 'trans':
            if rank != 2:
                return None
            step['shape'] = shape[::-1]
        elif op == 'expand':
            if rank > 3 or numel * 2 > MAX_NUMEL:
                return None
            step['axis'] = arg % (rank + 1)
            step['size'] = 4 if arg >= 4 and numel * 4 <= MAX_NUMEL else 2
            step['shape'] = shape[:step['axis']] + (step['size'],) + shape[step['axis']:]
        elif op in ('join', 'interleave', 'cat'):
            if numel * 2 > MAX_NUMEL or (op == 'join' and rank > 3) or not fits(bound + 2, nonneg, dt):
                return None
            step['bound'] = bound + 2
            if op == 'join':
                step['shape'] = shape + (2,)
            elif op == 'interleave':
                step['shape'] = shape[:-1] + (2 * shape[-1],)
            else:
                step['axis'] = arg % rank
                step['shape'] = tuple(2 * n if d == step['axis'] else n for d, n in enumerate(shape))
        elif op == 'split':
            if shape[-1] < 2 or (shape[-1] > 2 and rank > 3):
                return None
            step['pick'] = arg % 3
            if step['pick'] == 2:
                if not fits(2 * bound, nonneg, dt):
                    step['pick'] = 0
                else:
                    step['bound'] = 2 * bound
            step['shape'] = shape[:-1] if shape[-1] == 2 else shape[:-1] + (shape[-1] // 2,)
        elif op == 'flip':
            step['axis'] = arg % rank
        elif op == 'sort':
            step['descending'] = arg % 2
        elif op == 'gather':
            axis = arg % rank
            n = shape[axis]
            choice = (arg // rank) % 3
            m = {0: n, 1: n // 2 if n >= 4 else n, 2: 2 * n}[choice]
            if m * numel // n > MAX_NUMEL:
                m = n
            step['axis'], step['index_len'] = axis, m
            step['coefs'] = tuple(((arg + 3 * d) % 4) or 1 if d == axis else (arg + d) % 3 for d in range(rank))
            step['offset'] = arg % 5
            step['shape'] = tuple(m if d == axis else s for d, s in enumerate(shape))
        elif op == 'sumkeep':
            if nonneg:
                return None
            axis = arg % rank
            result = {'i8': 'i32', 'i16': 'i32'}.get(dt, dt)
            grown = bound * (shape[axis] + 1)
            if not fits(grown, nonneg, result):
                return None
            step.update(axis=axis, dt=result, bound=grown)
        elif op == 'convert':
            targets = [t for t in TRITON_DT if t != dt and fits(bound, nonneg, t)]
            if not targets:
                return None
            step['dt'] = targets[arg % len(targets)]
        elif op == 'ravel':
            if rank == 1:
                return None
            step['shape'] = (numel,)
        return step

    def legalize_tilelang(self, params):
        dt = params['dt']
        source = params['source']
        shape = parse_shape(params['shape'])
        if source == 'gemm':
            if dt not in ('f16', 'bf16', 'i8'):
                params['dt'] = dt = 'f16'
            if dt == 'i8':
                params['k'] = max(params['k'], 32)
            if min(shape) < 32:
                params['shape'] = '32x32'
                shape = (32, 32)
            cur, bound, scope = ('i32' if dt == 'i8' else 'f32'), 9 * params['k'], 'fragment'
        else:
            params['k'] = 16
            cur, bound = dt, 3
            scope = 'fragment' if source in ('fragment', 'reduce') else 'shared'
            if source == 'reduce':
                grown = 3 * (shape[1] + 1)
                if dt == 'u8' or not fits(grown, False, dt):
                    params['source'] = source = 'fragment'
                else:
                    bound = grown
        nonneg = cur == 'u8'
        bits = False
        steps = []
        fragments = [math.prod(shape)] if scope == 'fragment' else []
        for i in range(1, STEPS + 1):
            op, arg, target = params[f'op{i}'], params[f'arg{i}'], params[f'scope{i}']
            if op in ('transpose', 'shift', 'region') and scope == 'fragment':
                # a remap reads shared memory: move the fragment there instead
                params[f'op{i}'], params[f'scope{i}'] = op, target = 'copy', 'shared'
            step = self.tilelang_step(op, arg, target, shape, cur, bound, nonneg, bits, scope)
            if step is None:
                params[f'op{i}'] = op = 'none'
            if op == 'none' or op not in ('transpose', 'region', 'shift', 'scale', 'rbcast', 'copy'):
                params[f'scope{i}'] = 'shared'
            if op == 'none':
                params[f'arg{i}'] = 0
                continue
            if op in ('transpose', 'region', 'shift', 'scale', 'rbcast', 'copy'):
                step['scope'] = params[f'scope{i}']
            steps.append(step)
            shape, cur, bound, bits, scope = step['shape'], step['dt'], step['bound'], step['bits'], step['scope']
            if scope == 'fragment':
                fragments.append(math.prod(shape))
            fragments += step.get('fragments', [])
        out = params['out_dt']
        if out != 'same' and (out == cur or bits or not fits(bound, nonneg, out)):
            params['out_dt'] = out = 'same'
        if out != 'same':
            fragments.append(math.prod(shape))
        smallest = min(fragments) if fragments else 256
        m, n = parse_shape(params['shape'])
        for knob in ('threads', 'threads2'):
            while params[knob] > 32 and (params[knob] > smallest or smallest % params[knob]
                                         or (source == 'gemm' and not warp_partition(m, n, params[knob] // 32,
                                                                                     'Square'))):
                params[knob] //= 2
        return {'in_dt': dt, 'source': source, 'shape0': parse_shape(params['shape']), 'steps': steps,
                'final_shape': shape, 'final_dt': cur, 'out_dt': cur if out == 'same' else out, 'k': params['k'],
                'final_scope': scope}

    def tilelang_step(self, op, arg, target, shape, dt, bound, nonneg, bits, scope):
        rank, numel = len(shape), math.prod(shape)
        step = {'op': op, 'shape': shape, 'dt': dt, 'bound': bound, 'bits': bits, 'scope': scope}
        if op == 'none':
            return step
        # A fragment is distributed over threads: TileLang cannot infer a
        # layout for reading one at remapped indices, so remaps read shared
        # memory (a copy step moves a fragment there first).
        if op == 'transpose':
            if rank != 2 or scope != 'shared':
                return None
            step['shape'] = shape[::-1]
            step['method'] = 'transpose' if target == 'shared' and arg % 2 else 'index'
        elif op == 'reshape':
            options = [s for s in reshapes(shape, 2) if min(s) >= 4 or len(s) == 1]
            if not options:
                return None
            step['shape'] = options[arg % len(options)]
        elif op == 'view':
            if dt not in TWIN or (bits and arg % 2):
                return None
            step['dt'] = TWIN[dt]
            step['bits'] = True
        elif op == 'region':
            if rank != 2 or min(shape) < 8 or scope != 'shared':
                return None
            axis = arg % 2
            step['axis'], step['start'] = axis, (shape[axis] // 2) * ((arg // 2) % 2)
            step['shape'] = (shape[0] // 2, shape[1]) if axis == 0 else (shape[0], shape[1] // 2)
        elif op == 'shift':
            if rank != 2 or scope != 'shared':
                return None
            step['rows'] = (arg % 3) + 1
            step['cols'] = (2 * (arg // 3) + 1, arg % 4)
        elif op == 'scale':
            if bits or not fits(2 * bound + 1, nonneg, dt):
                return None
            step['bound'] = 2 * bound + 1
        elif op == 'rbcast':
            if rank != 2 or bits or nonneg:
                return None
            axis = arg % 2
            grown = bound * (shape[axis] + 1)
            if not fits(grown, nonneg, dt):
                return None
            step['axis'], step['bound'] = axis, grown
            step['fragments'] = [numel, shape[1 - axis]]
            if scope != 'fragment':
                step['fragments'].append(numel)
        elif op == 'swizzle':
            if rank != 2 or dt not in ('f16', 'bf16') or shape[1] < 32 or shape[0] < 8:
                return None
            step['scope'] = 'shared'
        elif op == 'copy':
            if target == scope:
                return None
        return step

    # ---- cuTile legalization -------------------------------------------------
    def legalize_cutile(self, params):
        legalize_cutile_configs(params)
        dt, source = params['dt'], params['source']
        shape = parse_shape(params['shape'])
        nonneg = dt == 'u8'
        lorder, acc, prec = params['lorder'], 'f32', 'ieee'
        if source == 'dot':
            if dt not in ('f16', 'bf16', 'f32', 'i8'):
                params['dt'] = dt = 'f16'
            nonneg = False
            if len(shape) != 2 or min(shape) < 16:
                params['shape'] = '32x32'
                shape = (32, 32)
            if dt == 'i8':
                params['k'] = max(params['k'], 32)
            # both operands are stored transposed, or neither
            lorder = 'C' if lorder == 'C' else 'F'
            if dt == 'f16' or (dt == 'f32' and params['acc'] == 'mm'):
                acc = params['acc']
            if dt == 'f32' and acc != 'mm':
                prec = params['prec']  # tf32 operands of a matmul would give a tf32 result
            cur, bound = ('i32' if dt == 'i8' else dt if acc == 'mm' else acc), 9 * params['k']
        else:
            params['k'] = 16
            cur, bound = dt, 3
            if source == 'literal' and math.prod(shape) > MAX_LITERAL:
                params['source'] = source = 'arange'
            if source in ('arange', 'literal') or len(shape) == 1:
                lorder = 'C'
            if source in ('cumsum', 'bcast'):
                axis = params['arg1'] % len(shape)
                # cuTile scans and sums in the element type: every partial
                # sum has to be exact in it
                grown = 3 * shape[axis] if source == 'cumsum' else 3 * (shape[axis] + 1)
                if not fits(grown, nonneg, dt):
                    params['source'] = source = 'load'
                else:
                    bound = grown
        params['lorder'], params['acc'], params['prec'] = lorder, acc, prec
        bits = False
        steps = []
        for i in range(1, STEPS + 1):
            op, arg, style = params[f'op{i}'], params[f'arg{i}'], params[f'style{i}']
            step = self.cutile_step(op, arg, style, shape, cur, bound, nonneg, bits)
            if step is None:
                params[f'op{i}'] = op = 'none'
            if op == 'none':
                # arg1 also picks the cumsum/bcast source axis, as for Triton
                if i != 1 or source not in ('cumsum', 'bcast'):
                    params[f'arg{i}'] = 0
                params[f'style{i}'] = 0
                continue
            params[f'style{i}'] = step['style']
            steps.append(step)
            shape, cur, bound, bits = step['shape'], step['dt'], step['bound'], step['bits']
        out = params['out_dt']
        if out != 'same' and (out == cur or bits or not fits(bound, nonneg, out)):
            params['out_dt'] = out = 'same'
        if len(shape) == 1:
            params['store'] = 'native'
        tile = parse_shape(params['shape'])
        order = cutile_order(lorder, len(tile))
        return {'in_dt': dt, 'source': source, 'shape0': tile, 'steps': steps, 'final_shape': shape,
                'final_dt': cur, 'out_dt': cur if out == 'same' else out, 'k': params['k'],
                'axis0': params['arg1'] % len(tile), 'lorder': lorder, 'acc_dt': acc, 'prec': prec,
                'mem_shape': tile if order is None else tuple(tile[o] for o in order), 'bits': bits}

    def cutile_step(self, op, arg, style, shape, dt, bound, nonneg, bits):
        """One legal cuTile step on (shape, dt, bound) or None. `style` picks
        among equivalent spellings of the operation; the step keeps the one
        legal for it."""
        rank, numel = len(shape), math.prod(shape)
        step = {'op': op, 'shape': shape, 'dt': dt, 'bound': bound, 'bits': bits, 'style': 0}
        if op == 'none':
            return step
        if bits and op in CUTILE_ARITHMETIC:
            return None  # reinterpreted bit patterns are moved, not computed on
        styles = CUTILE_STYLES.get(op, 1)
        step['style'] = style if style < styles else 0
        if op == 'reshape':
            options = cutile_reshapes(shape, 4)
            step['shape'] = options[arg % len(options)]
        elif op == 'permute':
            if rank < 2:
                return None
            step['perm'] = nth_permutation(rank, arg)
            step['shape'] = tuple(shape[p] for p in step['perm'])
            step['swap'] = tuple(i for i, p in enumerate(step['perm']) if p != i)
            if step['style'] == 2 and len(step['swap']) != 2:
                step['style'] = 0  # only a transposition has a ct.transpose spelling
        elif op == 'trans':
            if rank < 2:
                return None
            axes = (0, 1) if rank == 2 else list(itertools.combinations(range(rank), 2))[arg % (rank * (rank - 1) // 2)]
            swapped = list(shape)
            swapped[axes[0]], swapped[axes[1]] = swapped[axes[1]], swapped[axes[0]]
            step['axes'], step['shape'] = axes, tuple(swapped)
        elif op == 'expand':
            if rank >= MAX_RANK or numel * 2 > MAX_NUMEL:
                return None
            step['axis'] = arg % (rank + 1)
            step['size'] = 4 if arg >= 4 and numel * 4 <= MAX_NUMEL else 2
            step['shape'] = shape[:step['axis']] + (step['size'],) + shape[step['axis']:]
        elif op in ('join', 'interleave', 'cat'):
            if numel * 2 > MAX_NUMEL or (op == 'join' and rank >= MAX_RANK):
                return None
            if not bits:
                if not fits(bound + 2, nonneg, dt):
                    return None
                step['bound'] = bound + 2
            if op == 'join':
                step['shape'] = shape + (2,)
            elif op == 'interleave':
                step['shape'] = shape[:-1] + (2 * shape[-1],)
            else:
                step['axis'] = arg % rank
                step['shape'] = tuple(2 * n if d == step['axis'] else n for d, n in enumerate(shape))
        elif op == 'split':
            if shape[-1] < 2 or (shape[-1] > 2 and rank >= MAX_RANK) or (shape[-1] == 2 and rank == 1):
                return None
            step['pick'] = arg % (2 if bits else 3)
            if step['pick'] == 2:
                if not fits(2 * bound, nonneg, dt):
                    step['pick'] = 0
                else:
                    step['bound'] = 2 * bound
            step['shape'] = shape[:-1] if shape[-1] == 2 else shape[:-1] + (shape[-1] // 2,)
            step['wide'] = shape if shape[-1] == 2 else shape[:-1] + (shape[-1] // 2, 2)
        elif op == 'flip':
            step['axis'] = arg % rank
            if shape[step['axis']] < 2 or shape[step['axis']] > MAX_FLIP:
                return None
        elif op == 'sumkeep':
            step['axis'] = arg % rank
            step['bound'] = bound * (shape[step['axis']] + 1)
            if not fits(step['bound'], nonneg, dt):
                return None
        elif op == 'redkeep':
            choice = arg % (rank + 1)
            step['kind'] = ('max', 'min', 'argmax', 'argmin')[(arg // 2) % 4]
            step['axis'] = None if choice == rank else choice
            extent = numel if step['axis'] is None else shape[step['axis']]
            step['bound'] = 2 * bound if step['kind'] in ('max', 'min') else bound + extent - 1
            if not fits(step['bound'], nonneg, dt):
                return None
            if step['axis'] is None and step['style'] == 1:
                step['style'] = 0  # ct.reduce reduces one axis
        elif op == 'convert':
            targets = [t for t in CUTILE_DT if t != dt and fits(bound, nonneg, t)]
            if not targets:
                return None
            step['dt'] = targets[arg % len(targets)]
        elif op == 'ravel':
            if rank == 1:
                return None
            step['shape'] = (numel,)
        elif op == 'extract':
            step['axis'] = arg % rank
            if shape[step['axis']] < 2:
                return None
            step['parts'] = 4 if arg >= 4 and shape[step['axis']] >= 4 else 2
            step['pos'] = (arg // rank) % step['parts']
            step['shape'] = tuple(n // step['parts'] if d == step['axis'] else n for d, n in enumerate(shape))
        elif op == 'insert':
            step['axis'] = arg % rank
            if shape[step['axis']] < 2 or (not bits and not fits(bound + 1, nonneg, dt)):
                return None
            step['parts'] = 4 if arg >= 4 and shape[step['axis']] >= 4 else 2
            step['src'] = (arg // rank) % step['parts']
            step['dst'] = (step['src'] + 1) % step['parts']
            step['sub'] = tuple(n // step['parts'] if d == step['axis'] else n for d, n in enumerate(shape))
            step['bound'] = bound if bits else bound + 1
        elif op == 'scan':
            step['axis'] = arg % rank
            step['reverse'] = (arg // rank) % 2
            step['bound'] = bound * shape[step['axis']]
            if not fits(step['bound'], nonneg, dt):
                return None
        elif op == 'mask':
            step['variant'] = arg % 3 if rank >= 2 or arg % 3 == 2 else 2
            step['axis'] = arg % rank
            step['const'] = arg // 3
            step['bound'] = max(bound, step['const'])
        elif op == 'view':
            # the tile's bits read as another type: ct.bitcast (the same
            # width), or its bytes (ct.pack_to_bytes) read back with
            # ct.unpack_from_bytes (any width): as a 1-D tile, or reshaped
            # to one of the factorizations of the new element count
            if step['style'] == 0:
                targets = CUTILE_VIEW[dt]
                step['dt'] = targets[arg % len(targets)]
            else:
                size = DTYPES[dt].bits // 8
                targets = [t for t in CUTILE_DT if DTYPES[t].bits // 8 <= numel * size]
                step['dt'] = targets[arg % len(targets)]
                total = numel * size // (DTYPES[step['dt']].bits // 8)
                options = [(total,)] + cutile_reshapes((total,), 3)
                step['shape'] = options[0 if step['style'] == 1 or len(options) == 1
                                        else 1 + (arg // 2) % (len(options) - 1)]
            step['bits'] = True
        return step

    # ---- harness ------------------------------------------------------------
    def input_shapes(self, plan):
        if plan['source'] == 'dot' or plan['source'] == 'gemm':
            m, n = plan['shape0']
            if plan.get('lorder') == 'F':  # cuTile loads both operands transposed
                return (plan['k'], m), (n, plan['k'])
            return (m, plan['k']), (plan['k'], n)
        if plan['source'] in ('arange', 'literal'):
            return (1,), (1,)
        return plan.get('mem_shape', plan['shape0']), (1,)

    def plan_data(self, params, plan):
        return {}

    def triton_kernel(self, params, plan):
        shape0, dt = plan['shape0'], plan['in_dt']
        body = []
        source = plan['source']
        if source == 'dot':
            m, n = shape0
            k = plan['k']
            body += [f'    a = tl.load(X + {nd_offsets((m, k))})', f'    b = tl.load(Y + {nd_offsets((k, n))})',
                     '    x = tl.dot(a, b)']
        elif source == 'arange':
            rank = len(shape0)
            terms = ' + '.join(f'{arange(d, rank, s)} * {d + 2}' for d, s in enumerate(shape0))
            modulus, shift = (4, 0) if dt == 'u8' else (7, 3)
            body.append(f'    x = (tl.broadcast_to({terms}, {shape0!r}) % {modulus} - {shift}).to('
                        f'{DTYPES[dt].triton})')
        else:
            body.append(f'    x = tl.load(X + {nd_offsets(shape0)})')
            if source == 'cumsum':
                # bf16 is scanned in float32 (legalization's model), as Triton
                # 3.8 promoted it; Triton 3.9 would round the sums to bf16
                widened = 'x.to(tl.float32)' if dt == 'bf16' else 'x'
                body.append(f"    x = tl.cumsum({widened}, axis={plan['axis0']})")
            elif source == 'bcast':
                body.append(f"    x = x + tl.sum(x, axis={plan['axis0']}, keep_dims=True)")
        shape = shape0
        for step in plan['steps']:
            body += ['    ' + line for line in self.triton_lines(step, shape)]
            shape = step['shape']
        if plan['out_dt'] != plan['final_dt']:
            body.append(f"    x = x.to({DTYPES[plan['out_dt']].triton})")
        if params['store'] == 'flat':
            numel = math.prod(shape)
            body += [f'    x = tl.reshape(x, ({numel},))', f'    tl.store(OUT + tl.arange(0, {numel}), x)']
        else:
            body.append(f'    tl.store(OUT + {nd_offsets(shape)}, x)')
        return '\n'.join(['@triton.jit', 'def kernel(X, Y, OUT):'] + body + [
            '', 'def launch(X, Y, out, options):', '    kernel[(1,)](X, Y, out, **options)'])

    @staticmethod
    def triton_lines(step, shape):
        op, rank = step['op'], len(shape)
        if op == 'reshape':
            return [f"x = tl.reshape(x, {step['shape']!r})"]
        if op == 'permute':
            return [f"x = tl.permute(x, {step['perm']!r})"]
        if op == 'trans':
            return ['x = tl.trans(x)']
        if op == 'expand':
            return [f"x = tl.broadcast_to(tl.expand_dims(x, {step['axis']}), {step['shape']!r})"]
        if op == 'join':
            return ['x = tl.join(x, x + 1)']
        if op == 'interleave':
            return ['x = tl.interleave(x, x + 2)']
        if op == 'cat':
            return [f"x = tl.cat(x, x + 2, dim={step['axis']})"]
        if op == 'split':
            lines = [] if shape[-1] == 2 else [f"x = tl.reshape(x, {shape[:-1] + (shape[-1] // 2, 2)!r})"]
            lines.append('a, b = tl.split(x)')
            lines.append('x = ' + ('a', 'b', 'a + b')[step['pick']])
            return lines
        if op == 'flip':
            return [f"x = tl.flip(x, {step['axis']})"]
        if op == 'sort':
            return [f"x = tl.sort(x, dim={rank - 1}, descending={bool(step['descending'])})"]
        if op == 'gather':
            axis = step['axis']
            index_shape = step['shape']
            terms = ' + '.join(f'{arange(d, rank, s)} * {c}' for d, (s, c) in enumerate(zip(index_shape,
                                                                                          step['coefs'])))
            return [f"idx = (tl.broadcast_to({terms}, {index_shape!r}) + {step['offset']}) % {shape[axis]}",
                    f'x = tl.gather(x, idx, {axis})']
        if op == 'sumkeep':
            return [f"x = x + tl.sum(x, axis={step['axis']}, keep_dims=True)"]
        if op == 'convert':
            return [f"x = x.to({DTYPES[step['dt']].triton})"]
        if op == 'ravel':
            return ['x = tl.ravel(x)']
        raise ValueError(op)

    def reference(self, params, plan):
        lines = ['def reference(x, y):']
        source = plan['source']
        shape = plan['shape0']
        if plan['backend'] == 'tilelang':
            return self.tilelang_reference(params, plan)
        if plan['backend'] == 'cutile':
            return self.cutile_reference(params, plan)
        if source == 'dot':
            lines.append('    v = x @ y')
        elif source == 'arange':
            rank = len(shape)
            terms = ' + '.join(f'{torch_index(d, rank, s)} * {d + 2}' for d, s in enumerate(shape))
            modulus, shift = (4, 0) if plan['in_dt'] == 'u8' else (7, 3)
            lines.append(f'    v = (({terms}).expand({shape!r}) % {modulus} - {shift}).double()')
        else:
            lines.append('    v = x.clone()')
            if source == 'cumsum':
                lines.append(f"    v = torch.cumsum(v, {plan['axis0']})")
            elif source == 'bcast':
                lines.append(f"    v = v + v.sum({plan['axis0']}, keepdim=True)")
        for step in plan['steps']:
            lines += ['    ' + line for line in self.torch_lines(step, shape)]
            shape = step['shape']
        if params['store'] == 'flat':
            lines.append('    v = v.reshape(-1)')
        lines.append('    return v.contiguous()')
        return '\n'.join(lines)

    @staticmethod
    def torch_lines(step, shape):
        op, rank = step['op'], len(shape)
        if op in ('reshape', 'ravel'):
            return [f"v = v.reshape({step['shape']!r})"]
        if op == 'permute':
            return [f"v = v.permute({step['perm']!r})"]
        if op == 'trans':
            return ['v = v.t()']
        if op == 'expand':
            return [f"v = v.unsqueeze({step['axis']}).expand({step['shape']!r})"]
        if op == 'join':
            return ['v = torch.stack([v, v + 1], -1)']
        if op == 'interleave':
            return [f"v = torch.stack([v, v + 2], -1).reshape({step['shape']!r})"]
        if op == 'cat':
            return [f"v = torch.cat([v, v + 2], {step['axis']})"]
        if op == 'split':
            lines = [] if shape[-1] == 2 else [f"v = v.reshape({shape[:-1] + (shape[-1] // 2, 2)!r})"]
            return lines + ['v = ' + ('v[..., 0]', 'v[..., 1]', 'v[..., 0] + v[..., 1]')[step['pick']]]
        if op == 'flip':
            return [f"v = v.flip({step['axis']})"]
        if op == 'sort':
            return [f"v = torch.sort(v, dim=-1, descending={bool(step['descending'])}).values"]
        if op == 'gather':
            axis = step['axis']
            index_shape = step['shape']
            terms = ' + '.join(f'{torch_index(d, rank, s)} * {c}' for d, (s, c) in enumerate(zip(index_shape,
                                                                                               step['coefs'])))
            return [f"idx = (({terms}).expand({index_shape!r}) + {step['offset']}) % {shape[axis]}",
                    f'v = torch.gather(v, {axis}, idx)']
        if op == 'sumkeep':
            return [f"v = v + v.sum({step['axis']}, keepdim=True)"]
        if op == 'convert':
            return []
        raise ValueError(op)

    # ---- cuTile -------------------------------------------------------------
    def cutile_kernel(self, params, plan):
        dt, source = plan['in_dt'], plan['source']
        t = DTYPES[dt].cutile
        shape = plan['shape0']
        rank = len(shape)
        hint = cutile_hint(params)
        load_order = {'C': '', 'F': ", order='F'"}.get(plan['lorder'], f", order={cutile_order(plan['lorder'], rank)!r}")
        zeros = (0,) * rank
        lines = []
        check = params['check'] == 'shape'
        if source == 'dot':
            m, n = shape
            k = plan['k']
            cur_dt = dot_dtype(plan)
            lines += [f'a = ct.load(X, index=(0, 0), shape=({m}, {k}){load_order}{hint})',
                      f'b = ct.load(Y, index=(0, 0), shape=({k}, {n}){load_order}{hint})']
            if plan['prec'] == 'tf32':
                lines += ['a = ct.astype(a, ct.tfloat32)', 'b = ct.astype(b, ct.tfloat32)']
            lines.append('x = a @ b' if plan['acc_dt'] == 'mm'
                         else f'x = ct.mma(a, b, ct.full(({m}, {n}), 0, {DTYPES[cur_dt].cutile}))')
        else:
            cur_dt = dt
            if source == 'arange':
                lines.append(f'x = {cutile_arange(shape, dt)}')
            elif source == 'literal':
                lines.append(f'x = ct.astile({cutile_literal(shape, dt)!r}, dtype={t})')
            else:
                lines.append(f'x = ct.load(X, index={zeros!r}, shape={shape!r}{load_order}{hint})')
                if source == 'cumsum':
                    lines.append(f"x = ct.cumsum(x, axis={plan['axis0']})")
                elif source == 'bcast':
                    lines.append(f"x = x + ct.sum(x, axis={plan['axis0']}, keepdims=True)")
                elif source == 'merge':
                    # a tile of two producers: the loaded values where the
                    # checkerboard is set, aranges elsewhere
                    first = cutile_axis_index(shape, 0)
                    cond = f'{first} % 2 == 0' if rank == 1 else (
                        f'({first} + {cutile_axis_index(shape, rank - 1)}) % 2 == 0')
                    lines.append(f'x = ct.where({cond}, x, {cutile_arange(shape, dt)})')
        helpers = set()
        if check:
            lines.append(static_check('x', shape, cur_dt))
        for step in plan['steps']:
            lines += cutile_lines(step, shape, cur_dt, helpers)
            shape, cur_dt = step['shape'], step['dt']
            if check:
                lines.append(static_check('x', shape, cur_dt))
        if plan['out_dt'] != plan['final_dt']:
            lines.append(f"x = ct.astype(x, {DTYPES[plan['out_dt']].cutile})")
        origin = (0,) * len(shape)
        store = params['store']
        if store == 'flat':
            lines.append(f'ct.store(OUT, index=(0,), tile=ct.reshape(x, ({math.prod(shape)},)){hint})')
        elif store == 'rev':
            lines.append(f"ct.store(OUT, index={origin!r}, tile=x, order='F'{hint})")
        elif store == 'swap':
            lines.append(f"ct.store(OUT, index={origin!r}, tile=x, order={cutile_order('swap', len(shape))!r}{hint})")
        else:
            lines.append(f'ct.store(OUT, index={origin!r}, tile=x{hint})')
        prefix = []
        if helpers:
            prefix = [CUTILE_COMBINES + (CUTILE_PAIR_MIN if 'pairmin' in helpers else ''), '']
        return '\n'.join(prefix + ['@ct.kernel', 'def kernel(X, Y, OUT):'] + ['    ' + line for line in lines]
                         + cutile_launch())

    def cutile_reference(self, params, plan):
        lines = ['def reference(x, y):']
        source, shape, dt = plan['source'], plan['shape0'], plan['in_dt']
        rank = len(shape)
        order = cutile_order(plan['lorder'], rank)

        def stored(name):
            return name if order is None else f'{name}.permute({order!r})'
        if source == 'dot':
            lines.append(f"    v = {stored('x')} @ {stored('y')}")
        elif source in ('arange', 'literal'):
            terms = ' + '.join(f'{torch_index(d, rank, s)} * {d + 2}' for d, s in enumerate(shape))
            modulus, shift = (4, 0) if dt == 'u8' else (7, 3)
            lines.append(f'    v = (({terms}).expand({shape!r}) % {modulus} - {shift}).double()')
        else:
            lines.append('    v = x.clone()' if order is None else f'    v = {stored("x")}.clone()')
            if source == 'cumsum':
                lines.append(f"    v = torch.cumsum(v, {plan['axis0']})")
            elif source == 'bcast':
                lines.append(f"    v = v + v.sum({plan['axis0']}, keepdim=True)")
            elif source == 'merge':
                terms = ' + '.join(f'{torch_index(d, rank, s)} * {d + 2}' for d, s in enumerate(shape))
                modulus, shift = (4, 0) if dt == 'u8' else (7, 3)
                first = torch_index(0, rank, shape[0])
                cond = f'{first} % 2 == 0' if rank == 1 else (
                    f'({first} + {torch_index(rank - 1, rank, shape[-1])}) % 2 == 0')
                lines += [f'    w = (({terms}).expand({shape!r}) % {modulus} - {shift}).double()',
                          f'    v = torch.where({cond}, v, w)']
        cur_dt = dot_dtype(plan) if source == 'dot' else dt
        for step in plan['steps']:
            lines += ['    ' + line for line in cutile_torch_lines(step, shape, cur_dt)]
            shape, cur_dt = step['shape'], step['dt']
        store = params['store']
        if store == 'flat':
            lines.append('    v = v.reshape(-1)')
        elif store in ('rev', 'swap'):
            lines.append(f"    v = v.permute({cutile_order('F' if store == 'rev' else 'swap', len(shape))!r})")
        lines.append('    return v.contiguous()')
        return '\n'.join(lines)

    # ---- TileLang -----------------------------------------------------------
    def tilelang_kernel(self, params, plan):
        from .cast import tilelang_launch
        dt = plan['in_dt']
        t = DTYPES[dt].tilelang
        shape = plan['shape0']
        lines = []
        source = plan['source']
        if source == 'gemm':
            m, n = shape
            k = plan['k']
            acc = DTYPES['i32' if dt == 'i8' else 'f32'].tilelang
            lines += [f'As = T.alloc_shared(({m}, {k}), "{t}")', f'Bs = T.alloc_shared(({k}, {n}), "{t}")',
                      'T.copy(X, As)', 'T.copy(Y, Bs)', f'b0 = T.alloc_fragment({shape!r}, "{acc}")', 'T.clear(b0)',
                      'T.gemm(As, Bs, b0)']
            signature = (f'X: T.Tensor(({m}, {k}), "{t}"), Y: T.Tensor(({k}, {n}), "{t}"), ')
        else:
            alloc = 'T.alloc_shared' if source == 'shared' else 'T.alloc_fragment'
            lines += [f'b0 = {alloc}({shape!r}, "{t}")', 'T.copy(X, b0)']
            if source == 'reduce':
                lines += [f'r0 = T.alloc_fragment(({shape[0]},), "{t}")', 'T.reduce_sum(b0, r0, dim=1)',
                          f'for i, j in T.Parallel({shape[0]}, {shape[1]}):', '    b0[i, j] = b0[i, j] + r0[i]']
            signature = f'X: T.Tensor({shape!r}, "{t}"), Y: T.Tensor((1,), "{t}"), '
        current = 'b0'
        scope = 'fragment' if source in ('gemm', 'fragment', 'reduce') else 'shared'
        cur_dt = 'i32' if source == 'gemm' and dt == 'i8' else 'f32' if source == 'gemm' else dt
        for index, step in enumerate(plan['steps'], 1):
            name = f'b{index}'
            lines += self.tilelang_lines(step, current, name, shape, scope, cur_dt)
            current, shape, scope, cur_dt = name, step['shape'], step['scope'], step['dt']
        out_t = DTYPES[plan['out_dt']].tilelang
        if plan['out_dt'] != plan['final_dt']:
            idx = ['i', 'j'][:len(shape)]
            lines += [f'oc = T.alloc_fragment({shape!r}, "{out_t}")',
                      f'for {", ".join(idx)} in T.Parallel({", ".join(map(str, shape))}):',
                      f'    oc[{", ".join(idx)}] = T.cast({current}[{", ".join(idx)}], "{out_t}")']
            current = 'oc'
        lines.append(f'T.copy({current}, O)')
        signature += f'O: T.Tensor({tuple(shape)!r}, "{out_t}")'
        return tilelang_launch(signature, lines)

    @staticmethod
    def tilelang_lines(step, src, dst, shape, scope, dt):
        op = step['op']
        t = DTYPES[step['dt']].tilelang
        alloc = 'T.alloc_shared' if step['scope'] == 'shared' else 'T.alloc_fragment'
        new = f'{dst} = {alloc}({step["shape"]!r}, "{t}")'
        if op == 'transpose':
            if step['method'] == 'transpose':
                return [new, f'T.transpose({src}, {dst})']
            r, c = step['shape']
            return [new, f'for i, j in T.Parallel({r}, {c}):', f'    {dst}[i, j] = {src}[j, i]']
        if op == 'reshape':
            return [f'{dst} = T.reshape({src}, {step["shape"]!r})']
        if op == 'view':
            return [f'{dst} = T.view({src}, {step["shape"]!r}, "{t}")']
        if op == 'region':
            r, c = step['shape']
            r0, c0 = (step['start'], 0) if step['axis'] == 0 else (0, step['start'])
            return [new, f'T.copy({src}[{r0}:{r0 + r}, {c0}:{c0 + c}], {dst})']
        if op == 'shift':
            r, c = shape
            mul, add = step['cols']
            return [new, f'for i, j in T.Parallel({r}, {c}):',
                    f"    {dst}[i, j] = {src}[(i + {step['rows']}) % {r}, (j * {mul} + {add}) % {c}]"]
        if op == 'scale':
            idx = ['i', 'j'][:len(shape)]
            at = '[' + ', '.join(idx) + ']'
            offset = '+' if DTYPES[step['dt']].kind == 'uint' else '-'
            return [new, f'for {", ".join(idx)} in T.Parallel({", ".join(map(str, shape))}):',
                    f'    {dst}{at} = {src}{at} * T.cast(2, "{t}") {offset} T.cast(1, "{t}")']
        if op == 'rbcast':
            r, c = shape
            axis = step['axis']
            lines = []
            if scope != 'fragment':
                lines += [f'{dst}f = T.alloc_fragment({shape!r}, "{t}")', f'T.copy({src}, {dst}f)']
                src = f'{dst}f'
            reduced = (r,) if axis == 1 else (c,)
            lines += [f'{dst}r = T.alloc_fragment({reduced!r}, "{t}")', f'T.reduce_sum({src}, {dst}r, dim={axis})',
                      new, f'for i, j in T.Parallel({r}, {c}):',
                      f"    {dst}[i, j] = {src}[i, j] + {dst}r[{'i' if axis == 1 else 'j'}]"]
            return lines
        if op == 'swizzle':
            return [new, f'T.annotate_layout({{{dst}: tilelang.layout.make_swizzled_layout({dst})}})',
                    f'T.copy({src}, {dst})']
        if op == 'copy':
            return [new, f'T.copy({src}, {dst})']
        raise ValueError(op)

    def tilelang_reference(self, params, plan):
        torch_t = {d: DTYPES[d].torch for d in DTYPES}
        lines = ['def reference(x, y):']
        source, shape, dt = plan['source'], plan['shape0'], plan['in_dt']
        if source == 'gemm':
            acc = 'i32' if dt == 'i8' else 'f32'
            lines.append(f'    v = (x @ y).to(torch.{torch_t[acc]})')
        else:
            lines.append(f'    v = x.to(torch.{torch_t[dt]})')
            if source == 'reduce':
                lines.append(f'    v = (v.double() + v.double().sum(1, keepdim=True)).to(torch.{torch_t[dt]})')
        for step in plan['steps']:
            op = step['op']
            to = f"torch.{torch_t[step['dt']]}"
            if op == 'transpose':
                lines.append('    v = v.t().contiguous()')
            elif op == 'reshape':
                lines.append(f"    v = v.reshape({step['shape']!r})")
            elif op == 'view':
                lines.append(f'    v = v.contiguous().view({to})')
            elif op == 'region':
                r, c = step['shape']
                r0, c0 = (step['start'], 0) if step['axis'] == 0 else (0, step['start'])
                lines.append(f'    v = v[{r0}:{r0 + r}, {c0}:{c0 + c}].contiguous()')
            elif op == 'shift':
                r, c = shape
                mul, add = step['cols']
                lines += [f"    rows = (torch.arange({r}) + {step['rows']}) % {r}",
                          f'    cols = (torch.arange({c}) * {mul} + {add}) % {c}',
                          '    v = v[rows][:, cols].contiguous()']
            elif op == 'scale':
                offset = '+' if DTYPES[step['dt']].kind == 'uint' else '-'
                lines.append(f'    v = (v.double() * 2 {offset} 1).to({to})')
            elif op == 'rbcast':
                lines.append(f"    v = (v.double() + v.double().sum({step['axis']}, keepdim=True)).to({to})")
            shape = step['shape']
        if plan['out_dt'] != plan['final_dt']:
            lines.append(f"    v = v.double().to(torch.{torch_t[plan['out_dt']]})")
        lines.append('    return v.contiguous()')
        return '\n'.join(lines)


# ---- cuTile lowering --------------------------------------------------------

# ct.argmin reduces (value, index) pairs: the smallest index among equals.
CUTILE_PAIR_MIN = """

def _ct_pairmin(v1, i1, v2, i2):
    take = (v1 < v2) | ((v1 == v2) & (i1 < i2))
    return ct.where(take, v1, v2), ct.where(take, i1, i2)
"""


def static_check(name, shape, dt):
    """A compile-time assertion that cuTile infers `shape` and `dt` for the tile `name`.

    static_assert evaluates its condition with static_eval semantics: a
    compile-time constant is a plain Python object there (a 0-d
    `ct.full((), 0, ct.int32)` is the int 0), which has no shape or dtype. A
    scalar may be such a constant, so its check holds for a Python scalar and
    stays strict for a dynamic tile."""
    check = f'{name}.shape == {tuple(shape)!r} and {name}.dtype == {DTYPES[dt].cutile}'
    if tuple(shape) == ():
        check = f"not hasattr({name}, 'shape') or ({check})"
    return f'ct.static_assert({check})'


def dot_dtype(plan):
    """The element type of the dot source: the accumulator, or the operand type of a matmul."""
    dt = plan['in_dt']
    return 'i32' if dt == 'i8' else dt if plan['acc_dt'] == 'mm' else plan['acc_dt']


def cutile_literal(shape, dt):
    """The arange source's values as a nested tuple of Python numbers."""
    modulus, shift = (4, 0) if dt == 'u8' else (7, 3)

    def build(prefix):
        if len(prefix) == len(shape):
            return sum(i * (d + 2) for d, i in enumerate(prefix)) % modulus - shift
        return tuple(build(prefix + (i,)) for i in range(shape[len(prefix)]))
    return build(())


def cutile_arange(shape, dt):
    """The tile of the arange source: weighted aranges broadcast over the
    shape, taken modulo a small number and shifted around zero."""
    rank = len(shape)
    modulus, shift = (4, 0) if dt == 'u8' else (7, 3)
    terms = []
    for d, n in enumerate(shape):
        arange = f'ct.arange({n}, dtype=ct.int32)'
        if rank > 1:
            arange = f"ct.reshape({arange}, {tuple(n if i == d else 1 for i in range(rank))!r})"
        terms.append(f'{arange} * {d + 2}')
    return (f"ct.astype(ct.broadcast_to({' + '.join(terms)}, {tuple(shape)!r}) % {modulus} - {shift}, "
            f"{DTYPES[dt].cutile})")


def cutile_lines(step, shape, dt, helpers):
    """cuTile statements applying one legalized layout step to the tile `x`
    of `shape` and dtype `dt`; helpers collects the combine functions used."""
    from .base import literal, neutral
    op, style, rank, bits = step['op'], step['style'], len(shape), step['bits']
    t = DTYPES[dt].cutile
    new = step['shape']
    if op == 'reshape':
        if style == 1:
            return [f'x = ct.reshape(x, {new[:-1] + (-1,)!r})']
        return [f'x = ct.reshape(x, {new!r})' if style == 0 else f'x = x.reshape({new!r})']
    if op == 'ravel':
        return [(f'x = ct.reshape(x, {new!r})', 'x = ct.reshape(x, (-1,))', f'x = x.reshape({new!r})')[style]]
    if op == 'permute':
        if style == 1:
            return [f"x = x.permute({step['perm']!r})"]
        if style == 2:
            return [f"x = ct.transpose(x, {step['swap'][0]}, {step['swap'][1]})"]
        return [f"x = ct.permute(x, {step['perm']!r})"]
    if op == 'trans':
        a, b = step['axes']
        if style == 2:
            perm = list(range(rank))
            perm[a], perm[b] = perm[b], perm[a]
            return [f'x = ct.permute(x, {tuple(perm)!r})']
        both = '' if rank == 2 else f'{a}, {b}'
        return [f'x = ct.transpose(x{", " if both else ""}{both})' if style == 0 else f'x = x.transpose({both})']
    if op == 'expand':
        axis = step['axis']
        if style == 0:
            return [f'x = ct.broadcast_to(ct.expand_dims(x, {axis}), {new!r})']
        if style == 1:
            index = ', '.join('None' if d == axis else ':' for d in range(rank + 1))
            return [f'x = ct.broadcast_to(x[{index}], {new!r})']
        return [f'x = ct.broadcast_to(ct.reshape(x, {shape[:axis] + (1,) + shape[axis:]!r}), {new!r})']
    if op in ('join', 'interleave', 'cat'):
        # the second operand is the tile shifted by a constant; a tile of bit
        # patterns is joined with itself
        shift = f'ct.ones({shape!r}, {t})' if op == 'join' else f'ct.full({shape!r}, 2, {t})'
        lines = ['p = x' if bits else f'p = x + {shift}']
        if op == 'cat':
            axis = step['axis']
            if style == 0:
                return lines + [f'x = ct.cat((x, p), axis={axis})']
            return lines + [f'z = ct.zeros({new!r}, {t})', f'z = ct.insert(z, {unit_index(rank, axis, 0)!r}, x)',
                            f'x = ct.insert(z, {unit_index(rank, axis, 1)!r}, p)']
        joined = f'ct.cat((ct.expand_dims(x, {rank}), ct.expand_dims(p, {rank})), axis={rank})'
        if op == 'interleave':
            return lines + [f'x = ct.reshape({joined}, {new!r})']
        if style == 0:
            return lines + [f'x = {joined}']
        wide = shape + (1,)
        return lines + [f'z = ct.zeros({new!r}, {t})',
                        f'z = ct.insert(z, {unit_index(rank + 1, rank, 0)!r}, ct.reshape(x, {wide!r}))',
                        f'x = ct.insert(z, {unit_index(rank + 1, rank, 1)!r}, ct.reshape(p, {wide!r}))']
    if op == 'split':
        wide = step['wide']
        pieces = wide[:-1] + (1,)
        lines = [] if wide == shape else [f'x = ct.reshape(x, {wide!r})']

        def piece(name, index):
            where = unit_index(len(wide), len(wide) - 1, index)
            call = f'ct.extract(x, {where!r}, {pieces!r})' if style == 0 else f'x.extract({where!r}, {pieces!r})'
            return f'{name} = ct.reshape({call}, {wide[:-1]!r})'
        pick = step['pick']
        if pick == 0:
            return lines + [piece('x', 0)]
        if pick == 1:
            return lines + [piece('x', 1)]
        return lines + [piece('a', 0), piece('b', 1), 'x = a + b']
    if op == 'flip':
        # a flip reverses every binary digit of the index along the axis:
        # swap the two halves of each digit's dimension
        axis = step['axis']
        digits = shape[axis].bit_length() - 1
        wide = shape if digits == 1 else shape[:axis] + (2,) * digits + shape[axis + 1:]
        lines = [] if digits == 1 else [f'x = ct.reshape(x, {wide!r})']
        for j in range(digits):
            d = axis + j
            half = wide[:d] + (1,) + wide[d + 1:]
            lines += [f'lo = ct.extract(x, {unit_index(len(wide), d, 0)!r}, {half!r})',
                      f'hi = ct.extract(x, {unit_index(len(wide), d, 1)!r}, {half!r})',
                      f'x = ct.cat((hi, lo), axis={d})']
        return lines + ([] if digits == 1 else [f'x = ct.reshape(x, {shape!r})'])
    if op == 'sumkeep':
        axis = step['axis']
        if style == 1:
            helpers.add('combine')
            return [f'x = x + ct.reduce(x, {axis}, _ct_add, 0, keepdims=True)']
        if style == 2:
            return [f'x = x + ct.expand_dims(ct.sum(x, axis={axis}), {axis})']
        return [f'x = x + ct.sum(x, axis={axis}, keepdims=True)']
    if op == 'redkeep':
        kind, axis = step['kind'], step['axis']
        if style == 0:
            return [f'r = ct.{kind}(x, axis={axis}, keepdims=True)', f'x = x + ct.astype(r, {t})']
        if style == 2:
            reduced = (f'ct.reshape(ct.{kind}(x), {(1,) * rank!r})' if axis is None
                       else f'ct.expand_dims(ct.{kind}(x, axis={axis}), {axis})')
            return [f'r = {reduced}', f'x = x + ct.astype(r, {t})']
        helpers.add('combine')
        if kind in ('max', 'min'):
            identity = literal(neutral(kind, dt))
            return [f'r = ct.reduce(x, {axis}, _ct_{kind}, {identity}, keepdims=True)', 'x = x + r']
        identity = literal(neutral('max' if kind == 'argmax' else 'min', dt))
        if kind == 'argmin':
            helpers.add('pairmin')
        return [f'idx = {cutile_axis_index(shape, axis)}',
                f"_, r = ct.reduce((x, idx), {axis}, {'_ct_pair' if kind == 'argmax' else '_ct_pairmin'}, "
                f'({identity}, 0), keepdims=True)', f'x = x + ct.astype(r, {t})']
    if op == 'convert':
        target = DTYPES[step['dt']].cutile
        return [f'x = ct.astype(x, {target})' if style == 0 else f'x = x.astype({target})']
    if op == 'extract':
        index = unit_index(rank, step['axis'], step['pos'])
        return [f'x = ct.extract(x, {index!r}, {new!r})' if style == 0 else f'x = x.extract({index!r}, {new!r})']
    if op == 'insert':
        axis, sub = step['axis'], step['sub']
        piece = f"ct.extract(x, {unit_index(rank, axis, step['src'])!r}, {sub!r})"
        if not bits:
            piece += f' + ct.full({sub!r}, 1, {t})'
        where = unit_index(rank, axis, step['dst'])
        if style == 0:
            return [f'x = ct.insert(x, {where!r}, {piece})']
        return [f's = {piece}', f'x = x.insert({where!r}, s)']
    if op == 'scan':
        axis, reverse = step['axis'], bool(step['reverse'])
        if style == 1:
            helpers.add('combine')
            return [f'x = ct.scan(x, {axis}, _ct_add, 0, reverse={reverse})']
        return [f'x = ct.cumsum(x, axis={axis}, reverse={reverse})']
    if op == 'mask':
        variant, axis, const = step['variant'], step['axis'], step['const']
        if variant == 0:
            cond = f'{cutile_axis_index(shape, 0)} >= {cutile_axis_index(shape, rank - 1)}'
        elif variant == 1:
            cond = f'({cutile_axis_index(shape, 0)} + {cutile_axis_index(shape, rank - 1)}) % 2 == 0'
        else:
            cond = f'{cutile_axis_index(shape, axis)} < {shape[axis] // 2}'
        return [f'x = ct.where({cond}, x, ct.full({shape!r}, {const}, {t}))']
    if op == 'view':
        if style == 0:
            return [f"x = ct.bitcast(x, {DTYPES[step['dt']].cutile})"]
        lines = [f"x = ct.unpack_from_bytes(ct.pack_to_bytes(x), {DTYPES[step['dt']].cutile})"]
        if new != (math.prod(new),):
            lines.append(f'x = ct.reshape(x, {new!r})')
        return lines
    raise ValueError(op)


def cutile_torch_lines(step, shape, dt):
    """The torch statements of a cuTile layout step on the float64 tile `v`:
    those of Triton's where the operation is the same."""
    op, bits, rank = step['op'], step['bits'], len(shape)
    if op == 'trans' and rank > 2:
        a, b = step['axes']
        return [f'v = v.transpose({a}, {b})']
    if op in ('join', 'interleave', 'cat') and bits:
        if op == 'cat':
            return [f"v = torch.cat([v, v], {step['axis']})"]
        stacked = 'torch.stack([v, v], -1)'
        return [f'v = {stacked}'] if op == 'join' else [f"v = {stacked}.reshape({step['shape']!r})"]
    if op in ('reshape', 'ravel', 'permute', 'trans', 'expand', 'join', 'interleave', 'cat', 'split', 'flip',
              'sumkeep', 'convert'):
        return LayoutSlice.torch_lines(step, shape)
    if op == 'redkeep':
        kind, axis = step['kind'], step['axis']
        if kind in ('max', 'min'):
            return [f"v = v + v.a{kind}({tuple(range(rank)) if axis is None else axis!r}, keepdim=True)"]
        if axis is None:
            return [f'v = v + torch.{kind}(v.reshape(-1)).double().reshape({(1,) * rank!r})']
        return [f'v = v + torch.{kind}(v, {axis}, keepdim=True).double()']
    if op == 'extract':
        return [f"v = v.narrow({step['axis']}, {step['pos'] * step['shape'][step['axis']]}, "
                f"{step['shape'][step['axis']]})"]
    if op == 'insert':
        axis, size = step['axis'], step['sub'][step['axis']]
        piece = f"v.narrow({axis}, {step['src'] * size}, {size})" + ('' if bits else ' + 1')
        return ['w = v.clone()', f"w.narrow({axis}, {step['dst'] * size}, {size}).copy_({piece})", 'v = w']
    if op == 'scan':
        axis = step['axis']
        if step['reverse']:
            return [f'v = torch.cumsum(v.flip({axis}), {axis}).flip({axis})']
        return [f'v = torch.cumsum(v, {axis})']
    if op == 'mask':
        variant, axis, const = step['variant'], step['axis'], step['const']
        first, last = torch_index(0, rank, shape[0]), torch_index(rank - 1, rank, shape[-1])
        cond = {0: f'{first} >= {last}', 1: f'({first} + {last}) % 2 == 0',
                2: f'{torch_index(axis, rank, shape[axis])} < {shape[axis] // 2}'}[variant]
        return [f'cond = {cond}', f'v = torch.where(cond, v, torch.full_like(v, {const}))']
    if op == 'view':
        if step['style'] == 0:
            return [f"v = v.to(torch.{DTYPES[dt].torch}).contiguous().view(torch.{DTYPES[step['dt']].torch}).double()"]
        return [f"v = v.to(torch.{DTYPES[dt].torch}).reshape(-1).contiguous().view(torch.uint8).view("
                f"torch.{DTYPES[step['dt']].torch}).reshape({step['shape']!r}).double()"]
    raise ValueError(op)
