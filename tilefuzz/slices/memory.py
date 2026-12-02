"""Memory access forms: strides, masks, block pointers, descriptors, hints.

Vectorization, coalescing and alignment analyses specialize a load or store
on what they can prove about its addresses and masks: contiguity and
divisibility hints, strides (transposed or padded views), a ragged or
irregular mask, the fill value of masked lanes, block-pointer boundary
checks and padding, tensor descriptors, cache modifiers and eviction
policies, and atomic-free scatters. A program copies a strided window of a
2-D source tensor into a 2-D output through one access form, optionally
transforming the value, and the reference is the same indexing in torch:
every masked-off output lane holds the fill value and every lane outside
the window keeps the canary.

cuTile reads and writes the tile space of an array, not its elements: a
window origin is a tile index, a transposed view is `order=(1, 0)`, and a
partial tile at the edge reads its padding value (a float mode, or an
undetermined one the program must never let reach the output) and writes
only the lanes inside the array. The cuTile space covers those tile
loads and stores and the element-granular forms around them: tiled views
(also with overlapping traversal steps), array slices that move the origin
by any number of elements, `ct.gather`/`ct.scatter` with masks and padding
values, advanced indexing with a sparse row index and a dense slice, and
raw-memory offsets with a mask. The source is sized so that every block's
tile intersects it, and an output trimmed to the ragged window relies on
the store dropping the lanes outside it.
"""
from .base import CUTILE_OPT_LEVELS, Slice, cutile_dtype_knobs, legalize_cutile_configs, pair_variants
from .dtypes import DTYPES, Domain
from tilefuzz.backends.inspect_dsl import triton_block_pointers_available

MEMORY_DT = ('f32', 'f16', 'bf16', 'f64', 'f8e4', 'f8e5', 'i8', 'i16', 'i32', 'i64', 'u8')
TILES = ((16, 16), (16, 32), (32, 16), (32, 32), (8, 64), (64, 8), (32, 64), (64, 32), (16, 128))
FILLS = (0, 1, -2, 7)
# cuTile tiles are powers of two; a few small ones beside the Triton pool.
CUTILE_TILES = TILES + ((8, 8), (4, 128), (128, 8))
CUTILE_LOADS = ('tile', 'view', 'slice', 'gather', 'adv', 'raw')
CUTILE_STORES = ('tile', 'view', 'scatter', 'adv', 'raw')
# the first value is what a knob the program does not use is reset to
CUTILE_PADDING = ('zero', 'undetermined', 'neg_zero', 'nan', 'pos_inf', 'neg_inf')
PAD_VALUE = {'zero': '0.0', 'neg_zero': '-0.0', 'nan': "float('nan')", 'pos_inf': "float('inf')",
             'neg_inf': "float('-inf')", 'undetermined': "float('nan')"}
# tileiras 13.4 rejects ct.load/TiledView.load(padding_mode=<any but UNDETERMINED>, check_bounds=False) with
# "failed to compile Tile IR program" (no diagnostic) although the tile is in bounds and the padding is
# documented as ignored (a finding: claude_work/wt_scratch/atomic_memory/repros/padding_with_check_bounds_false.py).
# It stays reachable, about 4% of the programs; set True to keep explicit padding away from unchecked loads.
AVOID_UNCHECKED_PADDING = False
CT_LOAD_ORDER = {'relaxed': 'RELAXED', 'acquire': 'ACQUIRE'}
CT_STORE_ORDER = {'relaxed': 'RELAXED', 'release': 'RELEASE'}
CT_SCOPE = {'gpu': 'DEVICE', 'cta': 'BLOCK', 'sys': 'SYS'}


def tile_name(tile):
    return f'{tile[0]}x{tile[1]}'


class MemorySlice(Slice):
    name = 'memory'
    backends = ('triton', 'tilelang', 'cutile')
    SIMPLEST = {'dt': 'f32', 'tile': '16x16', 'origin': 0, 'row_pad': 0, 'col_extent': 'full',
                'row_extent': 'full', 'view': 'row', 'fill': 0, 'transform': 'none', 'grid': 1,
                'access': {'triton': 'ptr', 'tilelang': 'copy', 'cutile': 'tile'}, 'mask': 'none', 'hint': 'none',
                'cache': 'none', 'evict': 'none', 'volatile': 0, 'scache': 'none', 'sevict': 'none',
                'padding': 'zero', 'dyn': 0, 'coalesced': 0, 'disable_tma': 0, 'stage': 'fragment',
                'gridc': 1, 'org': 0, 'shift': 0, 'store': 'tile', 'colform': 'order', 'steps': 'none',
                'swapform': 'permute', 'bounds': 1, 'trim': 0, 'ldmo': 'weak', 'stmo': 'weak', 'mscope': 'gpu',
                'walk': 'grid', 'bcast': 0}

    def space(self, backend):
        if backend == 'cutile':
            return self.cutile_space()
        space = {'dt': MEMORY_DT, 'tile': tuple(tile_name(t) for t in TILES), 'origin': (0, 1, 3, 8),
                 'row_pad': (0, 1, 4, 16), 'col_extent': ('full', 'cut'), 'row_extent': ('full', 'cut'),
                 'view': ('row', 'col'), 'fill': FILLS, 'transform': ('none', 'neg', 'add', 'swap'),
                 'grid': (1, 2, 4), 'pair': (0, 1)}
        if backend == 'triton':
            access = ('ptr', 'bptr', 'desc') if triton_block_pointers_available() else ('ptr', 'desc')
            space.update(access=access, mask=('none', 'bound', 'ragged', 'parity'),
                         hint=('none', 'multiple', 'contig', 'both', 'assume'),
                         cache=('none', '.ca', '.cg', '.cv'), evict=('none', 'evict_first', 'evict_last'),
                         volatile=(0, 1), scache=('none', '.wb', '.cg', '.cs', '.wt'),
                         sevict=('none', 'evict_first', 'evict_last'), padding=('zero', 'nan'),
                         dyn=(0, 1), warps=(1, 2, 4, 8), warps2=(1, 2, 4, 8))
        else:
            space.update(access=('copy', 'loop', 'region'), mask=('none', 'bound', 'ragged'),
                         coalesced=(0, 1, 2, 4, 8), disable_tma=(0, 1),
                         evict=('none', 'evict_first', 'evict_last'), stage=('fragment', 'shared'),
                         threads=(32, 64, 128, 256), threads2=(32, 64, 128, 256))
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
        dt = params['dt']
        d = DTYPES[dt]
        tile = tuple(int(v) for v in params['tile'].split('x'))
        if d.is_fp8 and params['transform'] in ('neg', 'add'):
            params['transform'] = 'none'
        if d.kind == 'uint' and params['transform'] == 'neg':
            params['transform'] = 'add'
        if d.kind == 'uint' and params['fill'] < 0:
            params['fill'] = 1
        if params['transform'] == 'swap' and (tile[0] != tile[1] or params['grid'] != 1):
            params['transform'] = 'none'
        if backend == 'triton':
            self.legalize_triton(params, tile)
        else:
            self.legalize_tilelang(params, tile)
        rows, cols = tile[0] * params['grid'], tile[1]
        cut_rows = rows - rows // 4 - 1 if params['row_extent'] == 'cut' else rows
        cut_cols = cols - cols // 4 - 1 if params['col_extent'] == 'cut' else cols
        if params['view'] == 'col':
            # the source is the transpose of a row-major tensor
            src_shape = (cut_cols + params['origin'], cut_rows + params['origin'] + params['row_pad'])
        else:
            src_shape = (cut_rows + params['origin'], cut_cols + params['origin'] + params['row_pad'])
        if not params['pair']:
            params['warps2' if backend == 'triton' else 'threads2'] = params['warps' if backend == 'triton'
                                                                            else 'threads']
        nonneg = d.kind == 'uint'
        return {'backend': backend, 'tile': tile, 'rows': rows, 'cols': cols, 'cut_rows': cut_rows,
                'cut_cols': cut_cols, 'src_shape': src_shape, 'dt': dt, 'in_dt': dt, 'out_dt': dt,
                'input_domain': Domain(0, 6) if nonneg else Domain(-4, 4)}

    @staticmethod
    def legalize_triton(params, tile):
        access = params['access']
        if access == 'desc':
            # descriptors need 16-byte aligned blocks and row strides
            size = DTYPES[params['dt']].bits // 8
            if (tile[1] * size) % 16 or params['view'] == 'col':
                # A descriptor cannot describe this layout. Preserve coverage
                # using ordinary pointers when the block-pointer API is gone.
                params['access'] = access = 'bptr' if triton_block_pointers_available() else 'ptr'
            else:
                params['origin'] = 0
                cols = tile[1] - tile[1] // 4 - 1 if params['col_extent'] == 'cut' else tile[1]
                pads = [params['row_pad']] + [v for v in (0, 1, 4, 16) if v != params['row_pad']]
                aligned = [v for v in pads if ((cols + v) * size) % 16 == 0]
                if aligned:
                    params['row_pad'] = aligned[0]
                else:
                    params['col_extent'] = 'full'
                    params['row_pad'] = next(v for v in pads if ((tile[1] + v) * size) % 16 == 0)
        if access in ('bptr', 'desc'):
            params['hint'] = 'none'
            params['mask'] = 'bound'
        else:
            params['padding'] = 'zero'
        if access == 'desc':
            params['padding'] = 'zero'
            params['cache'], params['evict'], params['volatile'] = 'none', 'none', 0
            params['scache'], params['sevict'] = 'none', 'none'
        if params['mask'] == 'none':
            params['row_extent'] = params['col_extent'] = 'full'
        if params['mask'] in ('none', 'bound') and params['padding'] == 'zero':
            pass
        if not DTYPES[params['dt']].is_float:
            params['padding'] = 'zero'
        # PTX rejects these combinations outright (ptxas: modifier ... cannot
        # be combined with ...): one cache control per access
        if params['volatile']:
            params['cache'], params['evict'] = 'none', 'none'
        if params['cache'] != 'none':
            params['evict'] = 'none'
        if params['scache'] != 'none':
            params['sevict'] = 'none'
        if params['hint'] in ('multiple', 'both') and params['origin'] % 8:
            params['hint'] = 'contig'
        if params['hint'] == 'assume' and not params['dyn']:
            params['hint'] = 'none'
        if params['fill'] != 0 and params['mask'] == 'none':
            params['fill'] = 0
        if DTYPES[params['dt']].is_fp8 and params['fill'] not in (0, 1):
            params['fill'] = 1

    @staticmethod
    def legalize_tilelang(params, tile):
        access = params['access']
        if params['view'] == 'col':
            params['access'] = access = 'loop'
        if access in ('copy', 'region'):
            params['mask'] = 'bound'
            params['fill'] = 0
        if access == 'loop':
            params['coalesced'], params['disable_tma'], params['evict'] = 0, 0, 'none'
        if params['mask'] == 'none':
            params['row_extent'] = params['col_extent'] = 'full'
        if params['fill'] != 0 and params['mask'] == 'none':
            params['fill'] = 0
        if DTYPES[params['dt']].is_fp8:
            params['transform'] = 'none' if params['transform'] in ('neg', 'add') else params['transform']
            if params['fill'] not in (0, 1):
                params['fill'] = 1
        size = DTYPES[params['dt']].bits // 8
        for knob in ('threads', 'threads2'):
            while params[knob] > 32 and (tile[0] * tile[1]) % params[knob]:
                params[knob] //= 2
        # a coalesced width must divide the vector the copy can prove aligned,
        # and a copy into a fragment gives each thread at most tile / threads
        # elements (ComputePlanCandidate halves the vector until it fits)
        cols = tile[1] - tile[1] // 4 - 1 if params['col_extent'] == 'cut' else tile[1]
        threads = max(params['threads'], params['threads2'] if params['pair'] else 0)
        if params['coalesced'] and (params['origin'] or ((cols + params['row_pad']) * size) % 16
                                    or params['access'] == 'loop'):
            params['coalesced'] = 0
        while params['coalesced'] and (tile[1] % params['coalesced'] or params['coalesced'] * size > 16
                                       or (tile[0] * tile[1]) % (threads * params['coalesced'])):
            params['coalesced'] //= 2

    # ---- harness ------------------------------------------------------------
    def input_shapes(self, plan):
        return plan['src_shape'], (1,)

    def plan_data(self, params, plan):
        return {}

    def mask_expr(self, params, r, c, plan, lang):
        """The element mask over global (row, col) of the output tile."""
        mask = params['mask']
        terms = []
        if mask in ('bound', 'ragged', 'parity'):
            terms += [f'({r} < {plan["cut_rows"]})', f'({c} < {plan["cut_cols"]})']
        if mask == 'ragged':
            terms.append(f'({c} <= {r} % {plan["cols"]} + {plan["cols"] // 3})')
        if mask == 'parity':
            terms.append(f'(({r} + {c}) % 3 != 1)')
        joiner = ' & ' if lang == 'triton' else ' and '
        return joiner.join(terms)

    def triton_kernel(self, params, plan):
        rows_tile, cols = plan['tile']
        origin = params['origin']
        src_rows, src_cols = plan['src_shape']
        if params['view'] == 'col':
            row_stride, col_stride = 1, src_cols
        else:
            row_stride, col_stride = src_cols, 1
        fill = params['fill']
        other = f'{float(fill)!r}' if DTYPES[plan['dt']].is_float else f'{fill}'
        lines = ['    pid = tl.program_id(0)', f'    r = pid * {rows_tile} + tl.arange(0, {rows_tile})[:, None]',
                 f'    c = tl.arange(0, {cols})[None, :]']
        access = params['access']
        load_opts = []
        if params['cache'] != 'none':
            load_opts.append(f"cache_modifier='{params['cache']}'")
        if params['evict'] != 'none':
            load_opts.append(f"eviction_policy='{params['evict']}'")
        if params['volatile']:
            load_opts.append('volatile=True')
        store_opts = []
        if params['scache'] != 'none':
            store_opts.append(f"cache_modifier='{params['scache']}'")
        if params['sevict'] != 'none':
            store_opts.append(f"eviction_policy='{params['sevict']}'")
        if access == 'ptr':
            strides = ('rs', 'cs') if params['dyn'] else (row_stride, col_stride)
            lines += [f'    ri = pid * {rows_tile} + tl.arange(0, {rows_tile}) + {origin}',
                      f'    ci = tl.arange(0, {cols}) + {origin}']
            hint = params['hint']
            if hint in ('multiple', 'both'):
                lines += [f'    ri = tl.multiple_of(ri, [{min(rows_tile, origin) if origin else rows_tile}])',
                          f'    ci = tl.multiple_of(ci, [{min(cols, origin) if origin else cols}])']
            if hint in ('contig', 'both'):
                lines += [f'    ri = tl.max_contiguous(ri, [{rows_tile}])', f'    ci = tl.max_contiguous(ci, [{cols}])']
            if hint == 'assume':
                lines += ['    tl.assume(rs > 0)', '    tl.assume(cs > 0)']
            lines.append(f'    offs = ri[:, None] * {strides[0]} + ci[None, :] * {strides[1]}')
            mask = self.mask_expr(params, 'r', 'c', plan, 'triton')
            masking = f', mask={mask}, other={other}' if mask else ''
            opts = ''.join(', ' + o for o in load_opts)
            lines.append(f'    v = tl.load(X + offs{masking}{opts})')
        elif access == 'bptr':
            order = '(1, 0)' if params['view'] == 'row' else '(0, 1)'
            lines += [f'    p = tl.make_block_ptr(X, shape=({plan["cut_rows"] + origin}, {plan["cut_cols"] + origin}), '
                      f'strides=({row_stride}, {col_stride}), offsets=(pid * {rows_tile} + {origin}, {origin}), '
                      f'block_shape=({rows_tile}, {cols}), order={order})']
            padding = f", padding_option='{params['padding']}'"
            opts = ''.join(', ' + o for o in load_opts)
            lines.append(f'    v = tl.load(p, boundary_check=(0, 1){padding}{opts})')
        else:
            lines += [f'    d = tl.make_tensor_descriptor(X, shape=[{plan["cut_rows"]}, {plan["cut_cols"]}], '
                      f'strides=[{row_stride}, 1], block_shape=[{rows_tile}, {cols}])',
                      f'    v = d.load([pid * {rows_tile}, 0])']
        lines += self.triton_transform(params, plan)
        out_offs = f'r * {cols} + c'
        store_mask = f'(r < {plan["rows"]}) & (c < {cols})'
        opts = ''.join(', ' + o for o in store_opts)
        lines.append(f'    tl.store(OUT + {out_offs}, v, mask={store_mask}{opts})')
        signature = 'X, Y, OUT, rs, cs' if params['dyn'] and access == 'ptr' else 'X, Y, OUT'
        launch_args = f', {row_stride}, {col_stride}' if params['dyn'] and access == 'ptr' else ''
        setup = []
        if access == 'desc':
            setup = ['    triton.set_allocator(lambda size, align, stream: torch.empty(size, dtype=torch.int8, '
                     "device='cuda'))"]
        return '\n'.join(['@triton.jit', f'def kernel({signature}):'] + lines + [
            '', 'def launch(X, Y, out, options):'] + setup + [
            f"    kernel[({params['grid']},)](X, Y, out{launch_args}, **options)"])

    @staticmethod
    def triton_transform(params, plan):
        transform = params['transform']
        if transform == 'neg':
            return ['    v = -v']
        if transform == 'add':
            return [f"    v = v + {'1.0' if DTYPES[plan['dt']].is_float else '1'}"]
        if transform == 'swap':
            return ['    v = tl.trans(v)']
        return []

    def tilelang_kernel(self, params, plan):
        from .cast import tilelang_launch
        rows_tile, cols = plan['tile']
        t = DTYPES[plan['dt']].tilelang
        origin = params['origin']
        src_rows, src_cols = plan['src_shape']
        col_view = params['view'] == 'col'
        fill = float(params['fill']) if DTYPES[plan['dt']].is_float else params['fill']
        one = '1.0' if DTYPES[plan['dt']].is_float else '1'
        access = params['access']
        alloc = 'T.alloc_shared' if params['stage'] == 'shared' else 'T.alloc_fragment'
        lines = [f'b = {alloc}(({rows_tile}, {cols}), "{t}")']
        index = (f'X[{origin} + j, bx * {rows_tile} + i + {origin}]' if col_view
                 else f'X[bx * {rows_tile} + i + {origin}, {origin} + j]')
        if access in ('copy', 'region'):
            copy_opts = []
            if params['coalesced']:
                copy_opts.append(f"coalesced_width={params['coalesced']}")
            if params['disable_tma']:
                copy_opts.append('disable_tma=True')
            if params['evict'] != 'none':
                copy_opts.append(f"eviction_policy='{params['evict']}'")
            opts = ''.join(', ' + o for o in copy_opts)
            if col_view:
                # a strided source is gathered element by element
                lines += [f'for i, j in T.Parallel({rows_tile}, {cols}):', f'    b[i, j] = {index}']
            elif access == 'copy':
                lines.append(f'T.copy(X[bx * {rows_tile} + {origin}, {origin}], b{opts})')
            else:
                lines.append(f'T.copy(X[bx * {rows_tile} + {origin}:bx * {rows_tile} + {origin + rows_tile}, '
                             f'{origin}:{origin + cols}], b{opts})')
        else:
            mask = self.mask_expr(params, f'(bx * {rows_tile} + i)', 'j', plan, 'tilelang')
            value = index if not mask else f'T.if_then_else({mask}, {index}, T.cast({fill}, "{t}"))'
            if mask:
                # clamp the address so that masked lanes never read out of bounds
                safe = (f'X[T.min({origin} + j, {src_rows - 1}), T.min(bx * {rows_tile} + i + {origin}, {src_cols - 1})]'
                        if col_view else
                        f'X[T.min(bx * {rows_tile} + i + {origin}, {src_rows - 1}), T.min({origin} + j, {src_cols - 1})]')
                value = f'T.if_then_else({mask}, {safe}, T.cast({fill}, "{t}"))'
            lines += [f'for i, j in T.Parallel({rows_tile}, {cols}):', f'    b[i, j] = {value}']
        transform = params['transform']
        out = 'b'
        if transform != 'none':
            lines.append(f'o = T.alloc_fragment(({rows_tile}, {cols}), "{t}")')
            if transform == 'swap':
                expr = 'b[j, i]'
            elif transform == 'neg':
                expr = '(-b[i, j])'
            elif transform == 'add':
                expr = f'(b[i, j] + T.cast({one}, "{t}"))'
            else:
                expr = 'b[i, j]'
            lines += [f'for i, j in T.Parallel({rows_tile}, {cols}):', f'    o[i, j] = {expr}']
            out = 'o'
        lines.append(f'T.copy({out}, O[bx * {rows_tile}, 0])')
        signature = (f'X: T.Tensor({tuple(plan["src_shape"])!r}, "{t}"), Y: T.Tensor((1,), "{t}"), '
                     f'O: T.Tensor(({plan["rows"]}, {cols}), "{t}")')
        return tilelang_launch(signature, lines, grid=str(params['grid']))

    def reference(self, params, plan):
        if plan['backend'] == 'cutile':
            return self.reference_cutile(params, plan)
        rows, cols = plan['rows'], plan['cols']
        rows_tile = plan['tile'][0]
        origin = params['origin']
        backend = plan['backend']
        fill = float(params['fill'])
        lines = ['def reference(x, y):',
                 f'    src = x.t() if {params["view"] == "col"!r} else x',
                 f'    r = torch.arange({rows}).view(-1, 1)',
                 f'    c = torch.arange({cols}).view(1, -1)',
                 f'    rr = torch.clamp(r + {origin}, max=src.shape[0] - 1)',
                 f'    cc = torch.clamp(c + {origin}, max=src.shape[1] - 1)',
                 '    v = src[rr, cc]']
        access = params['access']
        cut = f'(r < {plan["cut_rows"]}) & (c < {plan["cut_cols"]})'
        if backend == 'triton' and access in ('bptr', 'desc'):
            pad = 'float("nan")' if params['padding'] == 'nan' else '0.0'
            lines.append(f'    v = torch.where({cut}, v, torch.full_like(v, {pad}))')
        elif backend == 'tilelang' and access in ('copy', 'region'):
            lines.append(f'    inside = (r + {origin} < src.shape[0]) & (c + {origin} < src.shape[1])')
            lines.append('    v = torch.where(inside, v, torch.zeros_like(v))')
        else:
            mask = self.mask_expr(params, 'r', 'c', plan, 'triton')
            if mask:
                lines.append(f'    v = torch.where({mask}, v, torch.full_like(v, {fill!r}))')
        transform = params['transform']
        if transform == 'neg':
            lines.append('    v = -v')
        elif transform == 'add':
            lines.append('    v = v + 1')
        elif transform == 'swap':
            lines.append(f'    v = v.view({rows_tile}, {cols}).t().contiguous().view({rows}, {cols})')
        lines.append('    return v.contiguous()')
        return '\n'.join(lines)

    # ---- cuTile ---------------------------------------------------------------
    def sample(self, rng, backend):
        params = super().sample(rng, backend)
        if (backend == 'cutile' and params['bounds'] == 0 and params['access'] in ('tile', 'view', 'slice')
                and params['padding'] != 'undetermined' and rng.random() < 0.5):
            # tileiras 13.4 rejects this pairing (see AVOID_UNCHECKED_PADDING): reach it half as often
            params['bounds'] = 1
        return params

    def cutile_space(self):
        space = {'dt': MEMORY_DT, 'tile': tuple(tile_name(t) for t in CUTILE_TILES), 'grid': (1, 2, 4),
                 'gridc': (1, 2), 'org': (0, 1, 2), 'shift': (0, 1, 3, 8), 'row_pad': (0, 1, 4, 16),
                 'col_extent': ('full', 'cut'), 'row_extent': ('full', 'cut'), 'view': ('row', 'col'),
                 'fill': FILLS, 'transform': ('none', 'neg', 'add', 'swap'), 'access': CUTILE_LOADS,
                 'store': CUTILE_STORES, 'mask': ('none', 'bound', 'ragged', 'parity'),
                 'padding': CUTILE_PADDING, 'colform': ('order', 'permute', 'F'), 'steps': ('none', 'elem', 'half'),
                 'swapform': ('permute', 'order', 'transpose', 'F'), 'bounds': (1, 0), 'trim': (0, 1),
                 'lat': (0, 2, 8), 'tma': ('auto', 'off', 'on'), 'ldmo': ('weak', 'relaxed', 'acquire'),
                 'stmo': ('weak', 'relaxed', 'release'), 'mscope': ('gpu', 'cta', 'sys'), 'walk': ('grid', 'stride'),
                 'bcast': (0, 1), 'pair': (0, 1), 'opt': CUTILE_OPT_LEVELS, 'opt2': CUTILE_OPT_LEVELS}
        space.update(self.config_space('cutile'))
        return space

    def legalize_cutile(self, params):
        cutile_dtype_knobs(params, ['dt'])
        dt = params['dt']
        d = DTYPES[dt]
        tr, tc = (int(v) for v in params['tile'].split('x'))
        if d.is_fp8 and params['transform'] in ('neg', 'add'):
            params['transform'] = 'none'
        if d.kind == 'uint' and params['transform'] == 'neg':
            params['transform'] = 'add'
        if d.kind == 'uint' and params['fill'] < 0:
            params['fill'] = 1
        if d.is_fp8 and params['fill'] not in (0, 1):
            params['fill'] = 1
        access, store = params['access'], params['store']
        swap = params['transform'] == 'swap'
        if store == 'adv' and swap:
            store = params['store'] = 'tile'  # an indexed store cannot place a transposed tile
        if access == 'adv':
            params['row_extent'] = 'full'  # the sparse index must stay inside the array
        if access == 'view' and params['steps'] != 'none':
            # a strided view's tile space need not contain a tile that reaches past the array
            params['row_extent'] = params['col_extent'] = 'full'
        full = params['row_extent'] == 'full' and params['col_extent'] == 'full'
        if store == 'adv' or full:
            params['trim'] = 0  # nothing to drop, or a store that does not drop
        if access == 'raw' and not full and params['mask'] == 'none':
            params['mask'] = 'bound'  # raw loads have no bounds check: the mask must skip the lanes outside
        # check_bounds=False promises that no tile reaches past an array
        takes_bounds = access in ('tile', 'view', 'slice', 'gather') or store in ('tile', 'view', 'scatter')
        if not takes_bounds or not full or params['trim']:
            params['bounds'] = 1
        # the origin moves by whole tiles unless the form can address single elements
        elementwise = access in ('slice', 'gather', 'adv', 'raw') or (access == 'view' and params['steps'] == 'elem')
        if not elementwise:
            params['shift'] = 0
        if access != 'view':
            params['steps'] = 'none'
        if not (params['view'] == 'col' and access in ('tile', 'slice')):
            params['colform'] = 'order'  # a tiled view and the element forms transpose by other means
        # padding: floats only (tileiras rejects the others for integers), no infinity in e4m3, and an
        # undetermined value must never reach the output
        padded = access in ('tile', 'view', 'slice', 'adv')
        pad = params['padding'] if padded else 'zero'
        if not d.is_float and pad not in ('zero', 'undetermined'):
            pad = 'zero'
        if dt == 'f8e4' and pad in ('pos_inf', 'neg_inf'):
            pad = 'zero'
        if pad == 'undetermined' and not full and params['mask'] == 'none' and not params['trim']:
            pad = 'zero'
        if not params['bounds'] and AVOID_UNCHECKED_PADDING and access in ('tile', 'view', 'slice'):
            pad = 'undetermined'
        params['padding'] = pad
        # the fill value reaches the output through a mask, or as the padding of a gather past the array
        if params['mask'] == 'none' and not (access == 'gather' and not full):
            params['fill'] = 0
        if access in ('gather', 'raw') and store in ('scatter', 'raw'):
            params['tma'] = 'auto'
        if access not in ('tile', 'slice'):
            params['ldmo'] = 'weak'
        if store != 'tile':
            params['stmo'] = 'weak'
        if params['ldmo'] == 'weak' and params['stmo'] == 'weak':
            params['mscope'] = 'gpu'
        if not (swap and store == 'tile'):
            params['swapform'] = 'permute'
        if not (access in ('gather', 'raw') or store in ('scatter', 'raw') or params['mask'] != 'none'):
            params['bcast'] = 0  # no per-element coordinates are built
        gr, gc = params['grid'], params['gridc']
        rows, cols = gr * tr, gc * tc
        # a ragged window loses less than a tile, so every block's tile still meets the array
        cut_rows = rows - (tr // 4 + 1) if params['row_extent'] == 'cut' else rows
        cut_cols = cols - (tc // 4 + 1) if params['col_extent'] == 'cut' else cols
        origin = (params['org'] * tr + params['shift'], params['org'] * tc + params['shift'])
        pad_rows = params['row_pad'] if params['view'] == 'col' else 0
        pad_cols = params['row_pad'] if params['view'] == 'row' else 0
        rows_src, cols_src = origin[0] + cut_rows + pad_rows, origin[1] + cut_cols + pad_cols
        src_shape = (cols_src, rows_src) if params['view'] == 'col' else (rows_src, cols_src)
        # a slice ends at the window: what lies beyond it is outside the sliced array
        ext = (origin[0] + cut_rows, origin[1] + cut_cols) if access == 'slice' else (rows_src, cols_src)
        out_rows, out_cols = (cut_rows, cut_cols) if params['trim'] else (rows, cols)
        pair_variants(params, 'cutile')
        legalize_cutile_configs(params)
        pair_variants(params, 'cutile')
        nonneg = d.kind == 'uint'
        return {'backend': 'cutile', 'tile': (tr, tc), 'grid': (gr, gc), 'rows': rows, 'cols': cols,
                'cut_rows': cut_rows, 'cut_cols': cut_cols, 'origin': origin, 'ext': ext,
                'src_shape': src_shape, 'out_rows': out_rows, 'out_cols': out_cols,
                'out_shape': (out_cols, out_rows) if swap else (out_rows, out_cols),
                'dt': dt, 'in_dt': dt, 'out_dt': dt, 'input_domain': Domain(0, 6) if nonneg else Domain(-4, 4)}

    @staticmethod
    def cutile_mask(params, plan, r, c):
        """The element mask of the output tile over (r, c): the same text in the kernel and the reference."""
        tc = plan['tile'][1]
        mask = params['mask']
        terms = []
        if mask != 'none':
            terms += [f'({r} < {plan["cut_rows"]})', f'({c} < {plan["cut_cols"]})']
        if mask == 'ragged':
            terms.append(f'(({c} % {tc}) <= ({r} % {tc}) + {tc // 3})')
        if mask == 'parity':
            terms.append(f'((({r} + {c}) % 3) != 1)')
        return ' & '.join(terms)

    def cutile_kernel(self, params, plan):
        tr, tc = plan['tile']
        gr, gc = plan['grid']
        d = DTYPES[plan['dt']]
        t = d.cutile
        access, store = params['access'], params['store']
        col, swap = params['view'] == 'col', params['transform'] == 'swap'
        org = params['org']
        origin_r, origin_c = plan['origin']
        fill = repr(float(params['fill']) if d.is_float else int(params['fill']))
        padding = f"padding_mode=ct.PaddingMode.{params['padding'].upper()}"
        check = '' if params['bounds'] else ', check_bounds=False'
        lat = f", latency={params['lat']}" if params['lat'] else ''
        tma = '' if params['tma'] == 'auto' else f", allow_tma={params['tma'] == 'on'}"
        scope = f"ct.MemoryScope.{CT_SCOPE[params['mscope']]}"
        ld_order = (f", memory_order=ct.MemoryOrder.{CT_LOAD_ORDER[params['ldmo']]}, memory_scope={scope}"
                    if params['ldmo'] != 'weak' else '')
        st_order = (f", memory_order=ct.MemoryOrder.{CT_STORE_ORDER[params['stmo']]}, memory_scope={scope}"
                    if params['stmo'] != 'weak' else '')
        mask = self.cutile_mask(params, plan, 'rr', 'cc')
        body = []
        if access in ('gather', 'raw') or store in ('scatter', 'raw') or mask:
            # element coordinates: full tiles, or a column and a row that the indexing operations broadcast
            rows_ = f'ct.reshape(ct.arange({tr}, dtype=ct.int32), ({tr}, 1))'
            cols_ = f'ct.reshape(ct.arange({tc}, dtype=ct.int32), (1, {tc}))'
            if not params['bcast']:
                rows_, cols_ = (f'ct.broadcast_to({rows_}, ({tr}, {tc}))', f'ct.broadcast_to({cols_}, ({tr}, {tc}))')
            body += [f'rr = bi * {tr} + {rows_}', f'cc = bj * {tc} + {cols_}']
        fused = access in ('gather', 'raw')

        def tile_load(array, padding_arg):
            if not col:
                return f'ct.load({array}, index=(bi + {org}, bj + {org}), shape=({tr}, {tc}), {padding_arg}{check}{lat}{tma}{ld_order})'
            if params['colform'] in ('order', 'F'):
                spelled = '(1, 0)' if params['colform'] == 'order' else "'F'"
                return (f'ct.load({array}, index=(bi + {org}, bj + {org}), shape=({tr}, {tc}), order={spelled}, '
                        f'{padding_arg}{check}{lat}{tma}{ld_order})')
            return (f'ct.permute(ct.load({array}, index=(bj + {org}, bi + {org}), shape=({tc}, {tr}), '
                    f'{padding_arg}{check}{lat}{tma}{ld_order}), (1, 0))')
        if access == 'tile':
            body.append(f'v = {tile_load("X", padding)}')
        elif access == 'slice':
            # the slice starts at the element shift and ends where the window does
            if col:
                first = (0, origin_c - org * tc, origin_c + plan['cut_cols'])
                second = (1, origin_r - org * tr, origin_r + plan['cut_rows'])
            else:
                first = (0, origin_r - org * tr, origin_r + plan['cut_rows'])
                second = (1, origin_c - org * tc, origin_c + plan['cut_cols'])
            body.append(f'S = X.slice({first[0]}, {first[1]}, {first[2]}).slice({second[0]}, {second[1]}, {second[2]})')
            body.append(f'v = {tile_load("S", padding)}')
        elif access == 'view':
            steps = params['steps']
            shape = (tc, tr) if col else (tr, tc)
            if steps == 'elem':
                extra = ', traversal_steps=(1, 1)'
                index = (f'bj * {tc} + {origin_c}, bi * {tr} + {origin_r}' if col
                         else f'bi * {tr} + {origin_r}, bj * {tc} + {origin_c}')
            elif steps == 'half':
                extra = f', traversal_steps=({shape[0] // 2}, {shape[1] // 2})'
                index = f'2 * (bj + {org}), 2 * (bi + {org})' if col else f'2 * (bi + {org}), 2 * (bj + {org})'
            else:
                extra = ''
                index = f'bj + {org}, bi + {org}' if col else f'bi + {org}, bj + {org}'
            body.append(f'tv = X.tiled_view({shape}, {padding}{extra})')
            load = f'tv.load(({index}){check}{lat}{tma})'
            body.append(f'v = ct.permute({load}, (1, 0))' if col else f'v = {load}')
        elif access == 'gather':
            if col:
                indices = f'(cc + {origin_c}, rr + {origin_r})'
            else:
                indices = f'(rr + {origin_r}, cc + {origin_c})'
            skip = f', mask={mask}' if mask else ''
            body.append(f'v = ct.gather(X, {indices}{skip}, padding_value={fill}{check}{lat})')
        elif access == 'adv':
            rows = f'bi * {tr} + {origin_r} + ct.arange({tr}, dtype=ct.int32)'
            start = f'bj * {tc} + {origin_c}'
            body.append(f'rows = {rows}')
            if col:
                body.append(f'v = ct.permute(ct.load_advanced_indexing(X, (ct.Slice({start}, {tc}), rows), '
                            f'{padding}{lat}{tma}), (1, 0))')
            else:
                body.append(f'v = ct.load_advanced_indexing(X, (rows, ct.Slice({start}, {tc})), {padding}{lat}{tma})')
        else:
            if col:
                offsets = f'(cc + {origin_c}) * X.strides[0] + (rr + {origin_r}) * X.strides[1]'
            else:
                offsets = f'(rr + {origin_r}) * X.strides[0] + (cc + {origin_c}) * X.strides[1]'
            body += ['raw = X.get_raw_memory()', f'offsets = {offsets}']
            skip = f', mask={mask}, padding_value={fill}' if mask else ''
            body.append(f'v = raw.load_offset(offsets{skip}{lat})')
        if mask and not fused:
            body.append(f'v = ct.where({mask}, v, ct.full(({tr}, {tc}), {fill}, {t}))')
        transform = params['transform']
        if transform == 'neg':
            body.append(f'v = ct.astype(-v, {t})')
        elif transform == 'add':
            body.append(f'v = ct.astype(v + ct.full(({tr}, {tc}), 1, {t}), {t})')
        out_rows, out_cols = plan['out_rows'], plan['out_cols']
        keep = f'(rr < {out_rows}) & (cc < {out_cols})'
        if store == 'tile':
            if swap and params['swapform'] == 'permute':
                body.append(f'ct.store(OUT, index=(bj, bi), tile=ct.permute(v, (1, 0)){check}{lat}{tma}{st_order})')
            elif swap and params['swapform'] == 'transpose':
                body.append(f'ct.store(OUT, index=(bj, bi), tile=ct.transpose(v){check}{lat}{tma}{st_order})')
            elif swap:
                spelled = '(1, 0)' if params['swapform'] == 'order' else "'F'"
                body.append(f'ct.store(OUT, index=(bi, bj), tile=v, order={spelled}{check}{lat}{tma}{st_order})')
            else:
                body.append(f'ct.store(OUT, index=(bi, bj), tile=v{check}{lat}{tma}{st_order})')
        elif store == 'view':
            if swap:
                body.append(f'ov.store((bj, bi), ct.transpose(v){check}{lat}{tma})')
            else:
                body.append(f'ov.store((bi, bj), v{check}{lat}{tma})')
        elif store == 'scatter':
            # a trimmed output ends inside the tile: the bounds check drops the lanes past it
            indices = '(cc, rr)' if swap else '(rr, cc)'
            body.append(f'ct.scatter(OUT, {indices}, v{check}{lat})')
        elif store == 'raw':
            offsets = 'cc * OUT.strides[0] + rr * OUT.strides[1]' if swap else 'rr * OUT.strides[0] + cc * OUT.strides[1]'
            skip = f', mask={keep}' if params['trim'] else ''
            body += ['out_raw = OUT.get_raw_memory()', f'out_raw.store_offset({offsets}, v{skip}{lat})']
        else:
            body.append(f'ct.store_advanced_indexing(OUT, (bi * {tr} + ct.arange({tr}, dtype=ct.int32), '
                        f'ct.Slice(bj * {tc}, {tc})), v{lat}{tma})')
        lines = ['@ct.kernel', 'def kernel(X, OUT):', '    bj = ct.bid(1)']
        if store == 'view':
            lines.append(f'    ov = OUT.tiled_view(({tc}, {tr}))' if swap else f'    ov = OUT.tiled_view(({tr}, {tc}))')
        if params['walk'] == 'stride':
            # persistent blocks: each walks the row tiles of the output, whose count is read from its shape
            if store == 'view':
                rows = 'ov.num_tiles(1)' if swap else 'ov.num_tiles(0)'
            else:
                rows = (f'ct.num_tiles(OUT, 1, shape=({tc}, {tr}))' if swap
                        else f'ct.num_tiles(OUT, 0, shape=({tr}, {tc}))')
            lines.append(f'    for bi in range(ct.bid(0), {rows}, ct.num_blocks(0)):')
            lines += ['        ' + line for line in body]
            launched = max(1, gr // 2)
        else:
            lines.append('    bi = ct.bid(0)')
            lines += ['    ' + line for line in body]
            launched = gr
        lines += ['', 'def launch(X, Y, out, options):',
                  f'    _slice_cutile_launch(kernel, ({launched}, {gc}, 1), (X, out), options)']
        return '\n'.join(lines)

    def reference_cutile(self, params, plan):
        rows, cols = plan['rows'], plan['cols']
        tr, tc = plan['tile']
        origin_r, origin_c = plan['origin']
        ext_r, ext_c = plan['ext']
        # a lane outside the source reads the padding value of a tile load, or what gather and raw loads
        # substitute (the fill); an undetermined value is NaN here so that a leak cannot match anything
        fused = params['access'] in ('gather', 'raw')
        outside = repr(float(params['fill'])) if fused else PAD_VALUE[params['padding']]
        lines = ['def reference(x, y):',
                 f'    src = x.t() if {params["view"] == "col"!r} else x',
                 f'    r = torch.arange({rows}).view(-1, 1)',
                 f'    c = torch.arange({cols}).view(1, -1)',
                 f'    inside = (r + {origin_r} < {ext_r}) & (c + {origin_c} < {ext_c})',
                 f'    v = src[torch.clamp(r + {origin_r}, max=src.shape[0] - 1), '
                 f'torch.clamp(c + {origin_c}, max=src.shape[1] - 1)]',
                 f'    v = torch.where(inside, v, torch.full_like(v, {outside}))']
        mask = self.cutile_mask(params, plan, 'r', 'c')
        if mask:
            lines.append(f'    v = torch.where({mask}, v, torch.full_like(v, {float(params["fill"])!r}))')
        transform = params['transform']
        if transform == 'neg':
            lines.append('    v = -v')
        elif transform == 'add':
            lines.append('    v = v + 1')
        if params['trim']:
            lines.append(f'    v = v[:{plan["out_rows"]}, :{plan["out_cols"]}]')
        if transform == 'swap':
            lines.append('    v = v.t()')
        lines.append('    return v.contiguous()')
        return '\n'.join(lines)
