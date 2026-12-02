"""Conversion and elementwise chains across the full dtype lattice.

Bug study (ISSTA'26): data-type semantics are 19% of tile codegen bugs and
both DSLs specialize conversions per (source, target, vector width). The
focus here is the chain itself: three steps, each an operation in the
current dtype followed by a conversion, over every storage and compute dtype
the installed DSLs expose (bf16, fp8, fp64, 16/64-bit and unsigned ints).
"""
from .base import zero, Slice, triton_offsets
from .dtypes import DTYPES


class CastSlice(Slice):
    name = 'cast'
    backends = ('triton', 'tilelang', 'cutile')
    pre_steps = 3
    post_steps = 0

    def triton_kernel(self, params, plan):
        shape, valid = plan['shape'], plan['valid']
        offs, mask, names = triton_offsets(shape, valid, params['dynamic'])
        args = ', '.join(f'n{i}' for i in range(len(shape)))
        body = [f'    offs = {offs}', f'    mask = {mask}',
                f'    v = tl.load(X + offs, mask=mask, other={zero(plan["in_dt"])})',
                f'    w = tl.load(Y + offs, mask=mask, other={zero(plan["in_dt"])})']
        body += ['    ' + line for line in self.triton_chain('v', plan['pre'], shape, 'w')]
        body.append(f'    tl.store(OUT + offs, v.to({DTYPES[plan["out_dt"]].triton}), mask=mask)')
        extents = ', '.join(str(v) for v in valid)
        return '\n'.join(['@triton.jit', f'def kernel(X, Y, OUT, {args}):'] + body + [
            '', 'def launch(X, Y, out, options):',
            f'    kernel[(1,)](X, Y, out, {extents}, **options)'])

    def tilelang_kernel(self, params, plan):
        return tilelang_elementwise(self, params, plan, lambda src, operand: self.tilelang_chain(src, plan['pre'], operand))

    def cutile_kernel(self, params, plan):
        scalars = bool(params.get('scalars'))
        return cutile_elementwise(plan, lambda tile: self.cutile_chain('v', plan['pre'], tile, 'w', scalars),
                                  params.get('split', 1))

    def reference(self, params, plan):
        return '\n'.join(['def reference(x, y):', '    v = x'] + self.reference_chain('v', 'pre')
                         + ["    return _slice_cast(v, PLAN['out_dt'])"])

    def plan_data(self, params, plan):
        data = super().plan_data(params, plan)
        data['out_dt'] = plan['out_dt']
        return data


def tilelang_index(rank):
    return ['i'] if rank == 1 else ['i', 'j'] if rank == 2 else ['i', 'j', 'k']


def tilelang_elementwise(slice_, params, plan, chain):
    """A one-block TileLang kernel computing chain(X, Y) elementwise."""
    shape, valid = plan['shape'], plan['valid']
    rank = len(shape)
    idx = tilelang_index(rank)
    at = '[' + ', '.join(idx) + ']'
    origin = '[' + ', '.join('0' for _ in shape) + ']'
    in_t, out_t = DTYPES[plan['in_dt']].tilelang, DTYPES[plan['out_dt']].tilelang
    guard = ' and '.join(f'{i} < {v}' for i, v in zip(idx, valid))
    stage = params['stage']
    lines = []
    if stage == 'global':
        src = f'T.if_then_else({guard}, X{at}, T.cast(0, "{in_t}"))'
        operand = f'T.if_then_else({guard}, Y{at}, T.cast(0, "{in_t}"))'
    else:
        alloc = 'T.alloc_fragment' if stage == 'fragment' else 'T.alloc_shared'
        lines += [f'xs = {alloc}({shape!r}, "{in_t}")', f'ys = {alloc}({shape!r}, "{in_t}")',
                  f'T.copy(X{origin}, xs)', f'T.copy(Y{origin}, ys)']
        src, operand = f'xs{at}', f'ys{at}'
    expr = f'T.cast({chain(src, operand)}, "{out_t}")'
    loop = f'for {", ".join(idx)} in T.Parallel({", ".join(map(str, shape))}):'
    if stage == 'global':
        lines += [loop, f'    if {guard}:', f'        O{at} = {expr}']
    else:
        lines += [f'of = T.alloc_fragment({shape!r}, "{out_t}")', loop, f'    of{at} = {expr}',
                  f'T.copy(of, O{origin})']
    return tilelang_launch(f'X: T.Tensor({valid!r}, "{in_t}"), Y: T.Tensor({valid!r}, "{in_t}"), '
                           f'O: T.Tensor({tuple(plan["out_shape"]) if "out_shape" in plan else valid!r}, "{out_t}")',
                           lines)


def tilelang_launch(signature, lines, grid='1'):
    body = '\n'.join('                ' + line for line in lines)
    return f'''def build(threads, configs):
    @tilelang.jit(pass_configs=configs)
    def kern():
        @T.prim_func
        def main({signature}):
            with T.Kernel({grid}, threads=threads) as bx:
{body}
        return main
    return kern()


_KERNELS = {{}}


def launch(X, Y, out, options):
    key = (options['threads'], repr(sorted(options.get('pass_configs', {{}}).items())))
    if key not in _KERNELS:
        _KERNELS[key] = build(options['threads'], options.get('pass_configs'))
    _KERNELS[key](X, Y, out)'''


def cutile_load(array, shape, padding='ZERO'):
    """A one-tile cuTile load of the array's first tile; elements past the
    array's (valid) extent read as the padding value."""
    origin = (0,) * len(shape)
    return f'ct.load({array}, index={origin!r}, shape={tuple(shape)!r}, padding_mode=ct.PaddingMode.{padding})'


def cutile_store(array, shape, value):
    """Store a tile into the first tile of the array; bounds-checked, so a
    tile larger than the array writes only the array's elements."""
    origin = (0,) * len(shape)
    return f'ct.store({array}, index={origin!r}, tile={value})'


def cutile_launch(args='X, Y, out', grid=(1, 1, 1)):
    return ['', 'def launch(X, Y, out, options):', f'    _slice_cutile_launch(kernel, {tuple(grid)!r}, ({args}), options)']


def cutile_partition(shape, valid, split, axes):
    """(tile shape, grid, index expressions) of a kernel that splits each
    of `axes` of a `shape` tile into `split` tiles, one block per tile.

    Tile extents stay powers of two. A partitioned axis gets as many blocks
    as tiles overlap its valid extent: cuTile leaves a load of a tile lying
    entirely outside the array undefined. Blocks take grid axes in the order
    of the partitioned axes; an axis in one tile is indexed 0."""
    tile, grid, index = list(shape), [], ['0'] * len(shape)
    for axis in axes:
        if split > 1 and shape[axis] > 1:
            tile[axis] = max(1, shape[axis] // split)
            count = -(-valid[axis] // tile[axis])
            if count > 1 and len(grid) < 3:
                index[axis] = f'ct.bid({len(grid)})'
                grid.append(count)
            elif count > 1:
                tile[axis] = shape[axis]
    return tuple(tile), tuple(grid + [1] * (3 - len(grid))), index


def cutile_tile_load(array, tile, index, padding='ZERO'):
    """Load the tile at `index` (expressions) of the array's tile space."""
    at = '(' + ', '.join(index) + (',)' if len(index) == 1 else ')')
    return f'ct.load({array}, index={at}, shape={tuple(tile)!r}, padding_mode=ct.PaddingMode.{padding})'


def cutile_tile_store(array, index, value):
    at = '(' + ', '.join(index) + (',)' if len(index) == 1 else ')')
    return f'ct.store({array}, index={at}, tile={value})'


def cutile_elementwise(plan, chain, split=1):
    """A cuTile kernel applying chain lines to v (from X) and w (from Y)
    and storing v converted to the output dtype: one block for the whole
    array, or with `split` > 1 one block per tile of every axis split into
    `split` tiles. `chain` maps the tile shape to the chain's lines."""
    shape, valid = plan['shape'], plan['valid']
    out_t = DTYPES[plan['out_dt']].cutile
    tile, grid, index = cutile_partition(shape, valid, split, range(len(shape)))
    body = [f'    v = {cutile_tile_load("X", tile, index)}', f'    w = {cutile_tile_load("Y", tile, index)}']
    body += ['    ' + line for line in chain(tile)]
    body.append(f'    {cutile_tile_store("OUT", index, f"ct.astype(v, {out_t})")}')
    return '\n'.join(['@ct.kernel', 'def kernel(X, Y, OUT):'] + body + cutile_launch(grid=grid))


def cutile_axis_index(shape, axis):
    """An int32 tile of `shape` holding each element's index along `axis`."""
    n = shape[axis]
    view = tuple(n if i == axis else 1 for i in range(len(shape)))
    index = f'ct.arange({n}, dtype=ct.int32)'
    if len(shape) == 1:
        return index
    return f'ct.broadcast_to(ct.reshape({index}, {view!r}), {tuple(shape)!r})'


def cutile_mask(shape, valid):
    """A bool tile of `shape`: True inside the array's valid extents."""
    terms = []
    for axis, extent in enumerate(valid):
        if extent < shape[axis]:
            terms.append(f'({cutile_axis_index(shape, axis)} < {extent})')
    if not terms:
        return f'ct.full({tuple(shape)!r}, True, ct.bool_)'
    return ' & '.join(terms)


CUTILE_COMBINES = """def _ct_add(a, b):
    return a + b


def _ct_max(a, b):
    return ct.maximum(a, b)


def _ct_min(a, b):
    return ct.minimum(a, b)


def _ct_pair(v1, i1, v2, i2):
    take = (v1 > v2) | ((v1 == v2) & (i1 < i2))
    return ct.where(take, v1, v2), ct.where(take, i1, i2)


def _ct_minmax(a1, b1, a2, b2):
    return ct.minimum(a1, a2), ct.maximum(b1, b2)


def _ct_lin(a1, b1, a2, b2):
    return a1 * a2, b1 * a2 + b2
"""
