"""Global-memory atomics: dtype x operation x contention x ordering.

Atomic lowering is selected per (operation, dtype, width): CUDA has no
native 16-bit max/min, 64-bit integer overloads differ between `long` and
`long long`, and TileLang packs vectorized adds. Every contribution is a
small integer-valued element, so the final contents are order-independent
and exact; the harness output buffer starts at 7 in every slot.

cuTile has no atomic mask argument: its atomics (`ct.atomic_*`) take an
index tile and skip every lane whose index is outside the array, so a lane
is masked by an out-of-range (or negative) index, in the row or in the
column of a two-dimensional destination. The raw-memory form
(`Array.get_raw_memory().atomic_*_offset`) has a real mask, and the
tiled-view form (`TiledView.atomic_store_*`) updates whole tiles of the
output (the last one may stick out of the array). The cuTile space covers
all three forms and every operation the installed cuda.tile accepts
(add/max/min/and/or/xor/xchg/cas), all four memory orders and three scopes,
32/64-bit signed and unsigned integers and 16/32/64-bit floats (bf16 add
needs sm_90), implicit and explicit widening of the update, tile, scalar and
zero-dimensional updates, and the shapes of a real kernel: a grid of
blocks, a loop over tiles (counted, or strided by ct.num_blocks), a
conditional block, a ragged tail and a gather-style load. Only the final
memory contents are checked, so exchange and compare-and-swap use a unique
destination per lane (as Triton's exchange does), because the value they
return depends on the arrival order; that value, which is then always the
initial one, can be consumed by a second atomic.

TileLang (2026-11-28): every read-modify-write takes a memory order or none
(`memory_order=`, `order`), the input element is read plainly or with
T.atomic_load at a load order (`src`), and op 'store' writes each element
with T.atomic_store (relaxed / release / seq_cst) to a slot of its own.
"""
from .base import CUTILE_FP8_TARGETS, CUTILE_OPT_LEVELS, Slice, legalize_cutile_configs, neutral, pair_variants
from .chain import OPS, WRAPPING, backend_ops, legalize_steps
from .dtypes import DTYPES, Domain, bit_bound, value_regimes

TRITON_OPS = ('add', 'max', 'min', 'and', 'or', 'xor', 'xchg')
TILELANG_OPS = ('add', 'max', 'min', 'or', 'addx2', 'addx4', 'store')
TILELANG_ORDERS = ('none', 'relaxed', 'acquire', 'release', 'acq_rel', 'seq_cst', 'consume')
TILELANG_STORE_ORDERS = ('none', 'relaxed', 'release', 'seq_cst')
TILELANG_SOURCES = ('plain', 'relaxed', 'acquire', 'seq_cst', 'consume')   # T.atomic_load orders
TRITON_DTYPES = ('f16', 'bf16', 'f32', 'f64', 'i32', 'i64')
TILELANG_DTYPES = ('f16', 'bf16', 'f32', 'f64', 'i32', 'i64')
INIT = 7

# ---- cuTile -------------------------------------------------------------------
CUTILE_OPS = ('add', 'max', 'min', 'and', 'or', 'xor', 'xchg', 'cas')
CUTILE_DTYPES = ('f16', 'bf16', 'f32', 'f64', 'i32', 'i64', 'u32', 'u64')
_CUTILE_INTS = ('i32', 'i64', 'u32', 'u64')
# Array dtypes each atomic accepts (cuda.tile 1.7.0): only add takes 16-bit
# floats, only the exchanges take float32/64, the rest are 32/64-bit integers.
CUTILE_SUPPORT = {'add': CUTILE_DTYPES, 'max': _CUTILE_INTS, 'min': _CUTILE_INTS, 'and': _CUTILE_INTS,
                  'or': _CUTILE_INTS, 'xor': _CUTILE_INTS, 'xchg': ('f32', 'f64') + _CUTILE_INTS,
                  'cas': ('f32', 'f64') + _CUTILE_INTS}
# The array dtype of a widened accumulator: the next width of the same kind
# ('wide') or a float ('float'). cuTile promotes each update to it implicitly.
WIDER = {'f16': 'f32', 'bf16': 'f32', 'f32': 'f64', 'i32': 'i64', 'u32': 'u64'}
AS_FLOAT = {'i32': 'f32', 'u32': 'f32', 'i64': 'f64', 'u64': 'f64'}
# Inputs that straddle the sign bit (u32) or the 32-bit boundary (64-bit
# integers): unsigned and 64-bit max/min/bit operations see their high bits.
HIGH = {'u32': Domain(2 ** 31 - 4, 2 ** 31 + 3), 'u64': Domain(2 ** 32 - 4, 2 ** 32 + 3),
        'i64': Domain(2 ** 32 - 4, 2 ** 32 + 3)}
CT_ORDER = {'relaxed': 'RELAXED', 'acquire': 'ACQUIRE', 'release': 'RELEASE', 'acq_rel': 'ACQ_REL'}
CT_SCOPE = {'gpu': 'DEVICE', 'cta': 'BLOCK', 'sys': 'SYS'}
CT_INDEX = {'i32': 'ct.int32', 'i64': 'ct.int64', 'u32': 'ct.uint32'}
# torch names of the buffers DTYPES cannot describe (it predates torch's
# unsigned 32/64-bit dtypes); the cuTile harness spells them itself.
CT_STORAGE = {'u32': 'uint32', 'u64': 'uint64'}
# The constant of a scalar update, per operation: it changes the initial 7
# (max 9, min 4, and 5, or 8) and is exact in every dtype.
SCALAR = {'add': 3, 'max': 9, 'min': 4, 'and': 5, 'or': 8, 'xor': 5, 'xchg': 9, 'cas': 9}
MAX_SLOTS = 1024
MAX_UNIQUE = 2048  # exchange and compare-and-swap give every lane its own slot
# the identity element of each operation: an update that leaves a slot unchanged (the other way to skip a lane)
IDENTITY_KIND = {'add': 'sum', 'max': 'max', 'min': 'min', 'and': 'and', 'or': 'or', 'xor': 'xor'}


def accumulator(dtype, kind):
    """The array dtype of an atomic whose updates are `dtype` values."""
    if kind == 'wide':
        return WIDER.get(dtype, dtype)
    if kind == 'float':
        return AS_FLOAT.get(dtype) or WIDER.get(dtype, dtype)
    return dtype


def grid_columns(slots):
    """Columns of a two-dimensional destination of `slots` elements."""
    return 8 if slots % 8 == 0 else 4 if slots % 4 == 0 else 1


class AtomicSlice(Slice):
    name = 'atomic'
    backends = ('triton', 'tilelang', 'cutile')
    pre_steps = 1
    post_steps = 0
    SIMPLEST = {'form': 'scatter', 'acc': 'same', 'iters': 1, 'tail': 0, 'load': 'tile', 'bounds': 1,
                'oob': 'hi', 'idx_dt': 'i32', 'cast': 'explicit', 'upd': 'tile', 'dest': 'flat',
                'loop': 'static', 'branch': 0, 'old': 0, 'skip': 'index', 'order': 'none', 'src': 'plain'}

    def space(self, backend):
        if backend == 'cutile':
            return self.cutile_space()
        space = {'in_dt': TRITON_DTYPES if backend == 'triton' else TILELANG_DTYPES,
                 'values': ('tiny', 'small', 'nonneg', 'unit', 'half'), 'operand': ('const', 'input'),
                 'op': TRITON_OPS if backend == 'triton' else TILELANG_OPS,
                 'n': (32, 128, 256, 1024), 'blocks': (1, 2, 4), 'slots': (1, 4, 16, 64),
                 'contention': ('mod', 'block', 'reverse'), 'mask': (0, 1), 'pair': (0, 1),
                 'pre1_op': tuple(op for op in backend_ops(backend) if op not in WRAPPING), 'pre1_dt': ('same',)}
        if backend == 'triton':
            space.update(sem=('relaxed', 'acquire', 'release', 'acq_rel'), scope=('gpu', 'cta', 'sys'),
                         warps=(1, 2, 4, 8), warps2=(1, 2, 4, 8))
        else:
            space.update(threads=(32, 64, 128, 256), threads2=(32, 64, 128, 256), order=TILELANG_ORDERS,
                         src=TILELANG_SOURCES)
        space.update(self.config_space(backend))
        return space

    def legalize(self, params, backend):
        if backend == 'cutile':
            return self.legalize_cutile(params)
        space = self.space(backend)
        for knob, values in space.items():
            if params.get(knob) not in values:
                params[knob] = values[0]
        for knob in list(params):
            if knob not in space:
                del params[knob]
        dt, op = params['in_dt'], params['op']
        d = DTYPES[dt]
        if op in ('and', 'or', 'xor') and d.is_float:
            op = 'add'
        if backend == 'triton' and op in ('max', 'min', 'xchg') and dt in ('f16', 'bf16'):
            op = 'add'  # Triton rejects 16-bit float max/min/xchg
        if op in ('addx2', 'addx4') and dt not in ('f16', 'bf16', 'f32'):
            op = 'add'
        lanes = {'addx2': 2, 'addx4': 4}.get(op, 1)
        if lanes > 1:
            params['slots'] = max(params['slots'], lanes)
            params['pre1_op'] = 'none'
            params['mask'] = 0
            params['contention'] = 'mod'
        params['op'] = op
        regimes = value_regimes()
        domain = regimes[params['values']]
        if op in ('and', 'or', 'xor') or not domain.fits(dt) or (d.kind == 'uint' and domain.lo < 0):
            params['values'], domain = 'nonneg', regimes['nonneg']
            if not domain.fits(dt):
                params['values'], domain = 'unit', regimes['unit']
        total = params['n'] * params['blocks']
        if backend == 'tilelang':
            if d.bits < 32:
                # AtomicLoad / AtomicStore are cuda::atomic_ref<T>, which the libcu++ of CUDA 12.4 rejects for 1-
                # and 2-byte types ("atomic_ref does not support 1 or 2 byte types", a static assertion in nvcc)
                params['src'] = 'plain'
                if op == 'store':
                    op = params['op'] = 'add'
            if lanes > 1:   # T.atomic_addx2 / addx4 take no memory order and a buffer region
                params['order'], params['src'] = 'none', 'plain'
            elif op == 'store' and params['order'] not in TILELANG_STORE_ORDERS:
                params['order'] = 'release'
        if op in ('xchg', 'store'):
            # A unique destination per element keeps the final contents defined.
            params['slots'], params['contention'], params['mask'] = 64, 'mod', 0
            params['n'], params['blocks'] = 32, 2
            total = 64
        operand = domain if params['operand'] == 'input' else None
        semantics = 'trunc' if backend == 'triton' else 'floor'
        params['pre1_dt'] = 'same'
        chain_params = {'pre1_op': params['pre1_op'], 'pre1_dt': dt}
        _, value, pre = legalize_steps(chain_params, 'pre', 1, dt, domain, backend, operand, semantics,
                                       operand_dt=dt)
        params['pre1_op'] = chain_params['pre1_op']
        hits = -(-total // params['slots'])
        init = Domain(INIT, INIT)
        if op in ('add', 'addx2', 'addx4'):
            result = Domain(INIT + hits * min(value.lo, 0), INIT + hits * max(value.hi, 0), value.frac)
            if not result.fits(dt):
                params['values'], value = 'unit', regimes['unit']
                pre, params['pre1_op'] = [('none', dt, dt, 'const', None)], 'none'
                result = Domain(INIT - hits, INIT + hits)
            while not result.fits(dt) and params['slots'] < 64:
                params['slots'] *= 4
                hits = -(-total // params['slots'])
                result = Domain(INIT - hits, INIT + hits)
            while not result.fits(dt) and params['blocks'] > 1:
                params['blocks'] //= 2
                total = params['n'] * params['blocks']
                hits = -(-total // params['slots'])
                result = Domain(INIT - hits, INIT + hits)
        elif op in ('and', 'or', 'xor'):
            result = bit_bound(value.join(init))
        else:
            result = value.join(init)
        if not params['pair']:
            params['warps2' if backend == 'triton' else 'threads2'] = params['warps' if backend == 'triton' else 'threads']
        return {'backend': backend, 'semantics': semantics, 'input_domain': domain, 'in_dt': dt, 'out_dt': dt,
                'pre': pre, 'post': [], 'operand': params['operand'], 'valid': (params['n'] * params['blocks'],),
                'lanes': lanes, 'result': result}

    def plan_data(self, params, plan):
        if plan['backend'] == 'cutile':
            return self.plan_data_cutile(params, plan)
        return {'pre': plan['pre'], 'post': [], 'semantics': plan['semantics'], 'op': params['op'],
                'n': params['n'], 'blocks': params['blocks'], 'slots': params['slots'],
                'contention': params['contention'], 'mask': params['mask'], 'lanes': plan['lanes'],
                'init': INIT, 'out_dt': plan['out_dt']}

    @staticmethod
    def index_expr(params, flat):
        """Destination slot of element `flat` (an expression)."""
        slots, n, blocks = params['slots'], params['n'], params['blocks']
        if params['contention'] == 'block':
            return f'(({flat}) // {max(1, (n * blocks) // slots)}) % {slots}'
        if params['contention'] == 'reverse':
            return f'({n * blocks - 1} - ({flat})) % {slots}'
        return f'({flat}) % {slots}'

    def triton_kernel(self, params, plan):
        n, t = params['n'], DTYPES[params['in_dt']].triton
        body = ['    pid = tl.program_id(0)', f'    offs = pid * {n} + tl.arange(0, {n})',
                '    v = tl.load(X + offs)', '    w = tl.load(Y + offs)']
        body += ['    ' + line for line in self.triton_chain('v', plan['pre'], (n,), 'w')]
        body.append(f'    idx = {self.index_expr(params, "offs")}')
        mask = ', mask=(offs % 3) != 1' if params['mask'] else ''
        op = params['op']
        sem = f", sem='{params['sem']}', scope='{params['scope']}'"
        if op == 'xchg':
            body.append(f'    tl.atomic_xchg(OUT + idx, v.to({t}){mask}{sem})')
        else:
            body.append(f'    tl.atomic_{op}(OUT + idx, v.to({t}){mask}{sem})')
        return '\n'.join(['@triton.jit', 'def kernel(X, Y, OUT):'] + body + [
            '', 'def launch(X, Y, out, options):',
            f'    out.fill_({INIT})',
            f'    kernel[({params["blocks"]},)](X, Y, out, **options)'])

    def tilelang_kernel(self, params, plan):
        n, blocks, slots = params['n'], params['blocks'], params['slots']
        t = DTYPES[params['in_dt']].tilelang
        op, lanes = params['op'], plan['lanes']
        total = n * blocks
        if lanes > 1:
            loop = [f'for i in T.Parallel({n // lanes}):',
                    f'    T.atomic_{op}(O[(bx * {n} + i * {lanes}) % {slots}], X[bx * {n} + i * {lanes}])']
        else:
            source = f'X[bx * {n} + i]'
            if params['src'] != 'plain':
                source = f'T.atomic_load({source}, memory_order="{params["src"]}")'
            value = self.tilelang_chain(source, plan['pre'], f'Y[bx * {n} + i]')
            target = f'O[{self.index_expr(params, f"bx * {n} + i")}]'
            order = '' if params['order'] == 'none' else f', memory_order="{params["order"]}"'
            call = f'T.atomic_{op}({target}, T.cast({value}, "{t}"){order})'
            loop = [f'for i in T.Parallel({n}):']
            if params['mask']:
                loop += [f'    if (bx * {n} + i) % 3 != 1:', f'        {call}']
            else:
                loop.append(f'    {call}')
        body = '\n'.join('                ' + line for line in loop)
        return f'''def build(threads, configs):
    @tilelang.jit(pass_configs=configs)
    def kern():
        @T.prim_func
        def main(X: T.Tensor(({total},), "{t}"), Y: T.Tensor(({total},), "{t}"), O: T.Tensor(({slots},), "{t}")):
            with T.Kernel({blocks}, threads=threads) as bx:
{body}
        return main
    return kern()


_KERNELS = {{}}


def launch(X, Y, out, options):
    key = (options['threads'], repr(sorted(options.get('pass_configs', {{}}).items())))
    if key not in _KERNELS:
        _KERNELS[key] = build(options['threads'], options.get('pass_configs'))
    out.fill_({INIT})
    _KERNELS[key](X, Y, out)'''

    def reference(self, params, plan):
        if plan['backend'] == 'cutile':
            return self.reference_cutile(params, plan)
        return '\n'.join(['def reference(x, y):', '    import torch', '    v = x'] + self.reference_chain('v', 'pre') + [
            "    n, blocks, slots, lanes = PLAN['n'], PLAN['blocks'], PLAN['slots'], PLAN['lanes']",
            '    flat = torch.arange(n * blocks)',
            "    if lanes > 1:",
            '        base = (flat // lanes) * lanes',
            '        idx = (base % slots) + (flat - base)',
            "    elif PLAN['contention'] == 'block':",
            '        idx = (flat // max(1, (n * blocks) // slots)) % slots',
            "    elif PLAN['contention'] == 'reverse':",
            '        idx = (n * blocks - 1 - flat) % slots',
            '    else:',
            '        idx = flat % slots',
            "    keep = (flat % 3) != 1 if PLAN['mask'] else torch.ones_like(flat, dtype=torch.bool)",
            "    out = torch.full((slots,), float(PLAN['init']), dtype=torch.float64)",
            "    op = PLAN['op']",
            "    if op in ('add', 'addx2', 'addx4'):",
            '        out.index_add_(0, idx[keep], v[keep])',
            "    elif op in ('max', 'min'):",
            "        out = out.scatter_reduce(0, idx[keep], v[keep], 'amax' if op == 'max' else 'amin', include_self=True)",
            "    elif op in ('xchg', 'store'):",
            '        out[idx[keep]] = v[keep]',
            '    else:',
            '        acc = out.to(torch.int64)',
            '        for i, value in zip(idx[keep].tolist(), v[keep].to(torch.int64).tolist()):',
            "            acc[i] = acc[i] & value if op == 'and' else acc[i] | value if op == 'or' else acc[i] ^ value",
            '        out = acc.double()',
            '    return out'])

    # ---- cuTile ---------------------------------------------------------------
    def sample(self, rng, backend):
        params = super().sample(rng, backend)
        if backend == 'cutile' and params['upd'] == 'scalar' and rng.random() < 0.7:
            params['upd'] = 'tile'  # a scalar update leaves the chain and the input regime unused
        return params

    def cutile_space(self):
        space = {'in_dt': CUTILE_DTYPES, 'acc': ('same', 'wide', 'float'), 'cast': ('explicit', 'implicit'),
                 'upd': ('tile', 'scalar'), 'values': ('tiny', 'small', 'nonneg', 'unit', 'half', 'high'),
                 'operand': ('const', 'input'), 'op': CUTILE_OPS, 'form': ('scatter', 'raw', 'view'),
                 'dest': ('flat', 'grid'), 'load': ('tile', 'gather'), 'n': (16, 32, 128, 256, 1024),
                 'blocks': (1, 2, 3, 4), 'iters': (1, 2, 4), 'loop': ('static', 'stride'), 'branch': (0, 1),
                 'slots': (1, 4, 16, 64, 256, 1024), 'contention': ('mod', 'block', 'reverse'),
                 'mask': (0, 1), 'tail': (0, 1), 'skip': ('index', 'identity'), 'old': (0, 1),
                 'sem': ('relaxed', 'acquire', 'release', 'acq_rel'),
                 'scope': ('gpu', 'cta', 'sys'), 'bounds': (1, 0), 'oob': ('hi', 'neg', 'col'),
                 'idx_dt': ('i32', 'i64', 'u32'), 'pair': (0, 1), 'pre1_op': OPS, 'pre1_dt': ('same',),
                 'opt': CUTILE_OPT_LEVELS, 'opt2': CUTILE_OPT_LEVELS}
        space.update(self.config_space('cutile'))
        return space

    def legalize_cutile(self, params):
        space = self.space('cutile')
        for knob, values in space.items():
            value = params.get(knob)
            # legalization derives a slot count (a tile count, a lane count) and halves a tile length
            if knob == 'slots' and isinstance(value, int) and not isinstance(value, bool) and value >= 1:
                continue
            if knob == 'n' and value in (16, 32, 64, 128, 256, 512, 1024):
                continue
            if value not in values:
                params[knob] = values[0]
        for knob in list(params):
            if knob not in space:
                del params[knob]
        dt = params['in_dt']
        acc = accumulator(dt, params['acc'])
        if acc == 'bf16' and params['cfg_target'] not in CUTILE_FP8_TARGETS:
            dt = acc = params['in_dt'] = 'f16'  # atomic add of bfloat16 needs sm_90 (the GPU in use counts as older)
        op, form = params['op'], params['form']
        supported = CUTILE_SUPPORT[op]
        if acc not in supported:
            if dt in supported:
                acc = dt  # the widening is what the operation lacks
            else:
                # the operation has no array of this dtype: map it onto one, keeping the operation
                legal = [t for t in CUTILE_DTYPES if t in supported]
                dt = acc = params['in_dt'] = legal[CUTILE_DTYPES.index(dt) % len(legal)]
        params['acc'] = 'same' if acc == dt else 'wide' if acc == WIDER.get(dt) else 'float'
        if form == 'view' and op in ('xchg', 'cas'):
            form = 'scatter'  # tiles are updated by add/max/min/and/or/xor only
        params['op'], params['form'] = op, form
        bitwise, unique = op in ('and', 'or', 'xor'), op in ('xchg', 'cas')
        if bitwise or acc == dt:
            params['cast'] = 'explicit'  # bit operations need the exact dtype; nothing to widen
        if not unique:
            params['old'] = 0  # only a unique slot makes the returned value (always the initial one) known
        if unique or form == 'view' or not (params['mask'] or params['tail']):
            params['skip'] = 'index'  # an exchange has no identity; a tile update skips no lane
        if params['skip'] == 'identity':
            params['cast'] = 'explicit'  # the update is selected against the identity: one dtype
        scalar = params['upd'] == 'scalar'
        if scalar:
            # the update is a constant: no load, no chain, no input regime, nothing to widen
            params['operand'], params['pre1_op'], params['load'], params['cast'] = 'const', 'none', 'tile', 'explicit'
        n, blocks, iters, slots = params['n'], params['blocks'], params['iters'], params['slots']
        tail = params['tail']
        if unique:
            # every lane owns its slot, so the final contents do not depend on arrival order
            while n * blocks * iters > MAX_UNIQUE and iters > 1:
                iters //= 2
            while n * blocks * iters > MAX_UNIQUE and blocks > 1:
                blocks //= 2
            slots = max(slots, n * blocks * iters)
        if form == 'view':
            params['contention'], params['mask'], params['dest'] = 'mod', 0, 'flat'
            params['sem'], params['scope'] = 'relaxed', 'gpu'  # the tile atomics fix both
            params['bounds'], params['oob'], params['idx_dt'] = 1, 'hi', 'i32'
        elif form == 'raw':
            params['bounds'], params['oob'], params['dest'] = 1, 'hi', 'flat'  # a mask skips a lane
        else:
            # a lane is skipped by an index outside the array, which check_bounds=False would not test;
            # compare-and-swap uses the mask for lanes that expect the wrong value instead
            skipped = ((params['mask'] and op != 'cas') or tail) and params['skip'] == 'index'
            if skipped:
                params['bounds'] = 1
                if params['idx_dt'] == 'u32' and params['oob'] == 'neg':
                    params['oob'] = 'hi'  # an unsigned index has no -1
            else:
                params['oob'] = 'hi'
            if params['oob'] == 'col' and params['dest'] != 'grid':
                params['oob'] = 'hi'
        if params['dest'] == 'flat' and params['oob'] == 'col':
            params['oob'] = 'hi'
        regimes = value_regimes()
        init = Domain(INIT, INIT)
        d = DTYPES[dt]
        name = params['values']
        if scalar:
            name = 'tiny'
        safe = 'nonneg' if d.kind == 'uint' or bitwise else 'unit'
        stage = 0
        destination = max(1, -(-slots // n))  # tiles of a tiled-view destination
        for _ in range(48):
            tiles = blocks * iters
            if form == 'view':
                destination = max(1, min(tiles, destination))
                slots = (destination - 1) * n + (n // 2 + 1 if tail else n)  # the last tile may stick out
            domain = HIGH.get(dt) if name == 'high' else regimes[name]
            if domain is None or not (domain.fits(dt) and domain.fits(acc)) or (
                    (d.kind == 'uint' or bitwise) and domain.lo < 0):
                name, domain = 'nonneg', regimes['nonneg']
            operand = domain if params['operand'] == 'input' else None
            chain_params = {'pre1_op': params['pre1_op'], 'pre1_dt': dt}
            _, value, pre = legalize_steps(chain_params, 'pre', 1, dt, domain, 'cutile', operand, 'floor',
                                           operand_dt=dt)
            if scalar:
                constant = SCALAR[op]
                value = Domain(constant, constant)
            hits = -(-n * tiles // slots)
            if op == 'add':
                result = Domain(INIT + hits * min(value.lo, 0), INIT + hits * max(value.hi, 0), value.frac)
            elif bitwise:
                result = bit_bound(value.join(init))
            else:
                result = value.join(init)
            if params['old']:
                result = result.join(Domain(value.lo + INIT, value.hi + 2 * INIT, value.frac))
            if result.fits(acc) and value.fits(acc):
                break
            # shrink the sums: more slots, fewer tiles, no chain, smaller inputs, shorter tiles
            if op == 'add' and stage == 0:
                if form == 'view' and destination < tiles:
                    destination = min(tiles, destination * 4)
                    continue
                if form != 'view' and slots < MAX_SLOTS:
                    slots = min(MAX_SLOTS, slots * 4)
                    continue
                stage = 1
            if op == 'add' and stage == 1:
                if iters > 1:
                    iters //= 2
                    continue
                if blocks > 1:
                    blocks //= 2
                    continue
                stage = 2
            if stage == 2:
                stage = 3
                if not scalar and name != safe and name != 'nonneg':
                    name = safe
                    stage = 2
                    continue
            if stage == 3:
                stage = 4
                if not scalar and name != 'nonneg':
                    name = 'nonneg'
                    stage = 3
                    continue
            if stage == 4:
                stage = 5
                if params['pre1_op'] != 'none':
                    params['pre1_op'] = 'none'
                    continue
            n = max(16, n // 2)
            slots = min(slots, MAX_SLOTS) if form != 'view' else slots
        params['values'], params['pre1_op'] = name, chain_params['pre1_op']
        params['n'], params['blocks'], params['iters'], params['slots'] = n, blocks, iters, slots
        if params['dest'] == 'grid' and grid_columns(slots) == 1:
            params['dest'] = 'flat'  # a single column is no grid
        if params['dest'] == 'flat' and params['oob'] == 'col':
            params['oob'] = 'hi'
        total = n * blocks * iters
        if form == 'view':
            params['tail'] = int(slots % n != 0)  # a short last tile is a ragged tail of the destination
            valid = total
        else:
            valid = total - (n // 4 + 1) if params['tail'] else total  # the last tile is partly empty
        legalize_cutile_configs(params)
        pair_variants(params, 'cutile')
        cols = grid_columns(slots) if params['dest'] == 'grid' else 0
        return {'backend': 'cutile', 'semantics': 'floor', 'input_domain': domain, 'in_dt': dt, 'out_dt': acc,
                'pre': pre, 'post': [], 'operand': params['operand'], 'valid': (valid,), 'lanes': 1,
                'result': result, 'tiles': blocks * iters, 'cols': cols, 'out_shape': (slots // cols, cols)
                if cols else (slots,), 'scalar': SCALAR[op] if scalar else None}

    def plan_data_cutile(self, params, plan):
        form = params['form']
        return {'pre': plan['pre'], 'post': [], 'semantics': plan['semantics'],
                # a successful compare-and-swap is an exchange; a failed one skips the lane
                'op': 'xchg' if params['op'] == 'cas' else params['op'], 'cas': params['op'] == 'cas',
                'n': params['n'], 'blocks': plan['tiles'], 'slots': params['slots'],
                'contention': params['contention'], 'mask': params['mask'], 'lanes': 1, 'init': INIT,
                'out_dt': plan['out_dt'], 'branch': params['branch'], 'old': params['old'],
                'view': form == 'view', 'cols': plan['cols'], 'scalar': plan['scalar']}

    def emit(self, program, config):
        text = super().emit(program, config)
        if program.backend != 'cutile':
            return text
        params = dict(program.params)
        plan = self.legalize(params, 'cutile')
        if plan['in_dt'] in CT_STORAGE:
            for name in ('x', 'y'):
                text = text.replace(f"_slice_storage({name}, '')",
                                    f"_slice_storage({name}, {CT_STORAGE[plan['in_dt']]!r})")
        if plan['out_dt'] in CT_STORAGE:
            text = text.replace("_slice_output(tuple(expected.shape), '', ",
                                f"_slice_output(tuple(expected.shape), {CT_STORAGE[plan['out_dt']]!r}, ")
        return text

    def cutile_kernel(self, params, plan):
        n, blocks, iters, slots = params['n'], params['blocks'], params['iters'], params['slots']
        tiles = blocks * iters
        total = n * tiles
        valid = plan['valid'][0]
        op, form, dest = params['op'], params['form'], params['dest']
        acc_dt = plan['out_dt']
        acc = DTYPES[acc_dt].cutile
        index = CT_INDEX[params['idx_dt']]
        order = f"memory_order=ct.MemoryOrder.{CT_ORDER[params['sem']]}"
        scope = f"memory_scope=ct.MemoryScope.{CT_SCOPE[params['scope']]}"
        scalar = plan['scalar']
        uses_y = any(step[3] == 'input' for step in plan['pre'])
        ragged = bool(params['tail']) and form != 'view'
        unit = ['flat = tile * %d + ct.arange(%d, dtype=ct.int32)' % (n, n)]
        if scalar is None:
            if params['load'] == 'gather':
                edge = f', mask=flat < {valid}' if ragged else ''
                unit.append(f'v = ct.gather(X, flat{edge}, padding_value=0)')
                if uses_y:
                    unit.append(f'w = ct.gather(Y, flat{edge}, padding_value=0)')
            else:
                unit.append(f'v = ct.load(X, index=(tile,), shape=({n},), padding_mode=ct.PaddingMode.ZERO)')
                if uses_y:
                    unit.append(f'w = ct.load(Y, index=(tile,), shape=({n},), padding_mode=ct.PaddingMode.ZERO)')
            unit += self.cutile_chain('v', plan['pre'], (n,), 'w')
        # the update: the tile, converted to the array dtype unless cuTile does it implicitly, or a scalar
        if scalar is not None:
            # cuda.tile 1.7 types a Python literal as int32/float32 (not loosely) in an atomic: it widens
            # into a signed 32/64-bit or float array, but not into an unsigned one, a bit operation on a
            # 64-bit array or a 16-bit float from a float literal; everything else is a zero-dimensional tile
            literal = (acc_dt in ('i32', 'i64', 'f32', 'f64', 'f16', 'bf16')
                       and not (op in ('and', 'or', 'xor') and acc_dt != 'i32'))
            update = repr(float(scalar) if acc_dt in ('f32', 'f64') else scalar) if literal \
                else f'ct.full((), {scalar}, {acc})'
        elif plan['in_dt'] == acc_dt or params['cast'] == 'implicit':
            update = 'v'
        else:
            update = f'ct.astype(v, {acc})'
        body = []
        if form != 'view':
            if params['contention'] == 'block':
                idx = f'(flat // {max(1, total // slots)}) % {slots}'
            elif params['contention'] == 'reverse':
                idx = f'({total - 1} - flat) % {slots}'
            else:
                idx = f'flat % {slots}'
            # lanes a program leaves out: the `mask` pattern and the ragged tail; for compare-and-swap
            # the pattern instead makes a lane expect a value the slot does not hold
            skipped = ([] if op == 'cas' or not params['mask'] else ['(flat % 3) != 1']) + (
                [f'flat < {valid}'] if ragged else [])
            selected = ' & '.join(f'({t})' for t in skipped) if len(skipped) > 1 else skipped[0] if skipped else ''
            by_index = params['skip'] == 'index'
            if not by_index and selected:
                # skip the lanes by what they add: the identity element of the operation
                unit_tile = f'ct.full(({n},), {scalar}, {acc})' if scalar is not None else update
                identity = neutral(IDENTITY_KIND[op], acc_dt)
                body.append(f'upd = ct.where({selected}, {unit_tile}, ct.full(({n},), {identity!r}, {acc}))')
                update = 'upd'
            body.append(f'idx = {idx}')
            indices = 'idx'
            if form == 'scatter' and dest == 'grid':
                cols = plan['cols']
                body += [f'row = idx // {cols}', f'col = idx % {cols}']
                if selected and by_index:
                    if params['oob'] == 'col':
                        body.append(f'col = ct.where({selected}, col, ct.full(({n},), {cols}, ct.int32))')
                    else:
                        sentinel = '-1' if params['oob'] == 'neg' else str(slots // cols)
                        body.append(f'row = ct.where({selected}, row, ct.full(({n},), {sentinel}, ct.int32))')
                if index != 'ct.int32':
                    body += [f'row = ct.astype(row, {index})', f'col = ct.astype(col, {index})']
                indices = '(row, col)'
            else:
                if form == 'scatter' and selected and by_index:
                    sentinel = '-1' if params['oob'] == 'neg' else str(slots)
                    body.append(f'idx = ct.where({selected}, idx, ct.full(({n},), {sentinel}, ct.int32))')
                if index != 'ct.int32':
                    body.append(f'idx = ct.astype(idx, {index})')
            if op == 'cas':
                if params['mask']:
                    body.append(f'expected = ct.where((flat % 3) != 1, ct.full(({n},), {INIT}, {acc}), '
                                f'ct.full(({n},), {INIT + 1}, {acc}))')
                else:
                    body.append(f'expected = ct.full(({n},), {INIT}, {acc})')
            bounds = f'check_bounds={bool(params["bounds"])}, '
            mask = f'mask={selected}, ' if selected and by_index else ''
            result = 'old = ' if params['old'] else ''
            if form == 'scatter':
                if op == 'cas':
                    body.append(f'{result}ct.atomic_cas(OUT, {indices}, expected, {update}, {bounds}{order}, {scope})')
                else:
                    body.append(f'{result}ct.atomic_{op}(OUT, {indices}, {update}, {bounds}{order}, {scope})')
                if params['old']:
                    body.append(f'ct.atomic_add(OUT, {indices}, old, {bounds}{order}, {scope})')
            else:
                body.append('raw = OUT.get_raw_memory()')
                if op == 'cas':
                    body.append(f'{result}raw.atomic_cas_offset(idx, expected, {update}, {mask}{order}, {scope})')
                else:
                    body.append(f'{result}raw.atomic_{op}_offset(idx, {update}, {mask}{order}, {scope})')
                if params['old']:
                    body.append(f'raw.atomic_add_offset(idx, old, {mask}{order}, {scope})')
        else:
            body.append(f'OUT.tiled_view(({n},)).atomic_store_{op}(tile % {-(-slots // n)}, {update})')
        lines = ['@ct.kernel', 'def kernel(X, Y, OUT):', '    bid = ct.bid(0)']
        indent = '    '
        if params['loop'] == 'stride':
            lines.append(f'    for tile in range(bid, {tiles}, ct.num_blocks(0)):')
            indent += '    '
        elif iters > 1:
            lines += [f'    for it in range({iters}):', f'        tile = it * {blocks} + bid']
            indent += '    '
        else:
            lines.append('    tile = bid')
        lines += [indent + line for line in unit]
        if params['branch']:
            lines.append(indent + 'if tile % 2 == 0:')
            indent += '    '
        lines += [indent + line for line in body]
        lines += ['', 'def launch(X, Y, out, options):', f'    out.fill_({INIT})',
                  f'    _slice_cutile_launch(kernel, ({blocks}, 1, 1), (X, Y, out), options)']
        return '\n'.join(lines)

    def reference_cutile(self, params, plan):
        chain = (["    v = torch.full_like(x, float(PLAN['scalar']))"] if plan['scalar'] is not None
                 else ['    v = x'] + self.reference_chain('v', 'pre'))
        return '\n'.join(['def reference(x, y):', '    import torch'] + chain + [
            "    n, tiles, slots = PLAN['n'], PLAN['blocks'], PLAN['slots']",
            # the lanes past a ragged tail do not exist
            '    flat = torch.arange(n * tiles)[:v.shape[0]]',
            '    tile = flat // n',
            "    if PLAN['view']:",
            '        idx = (tile % -(-slots // n)) * n + flat % n',
            "    elif PLAN['contention'] == 'block':",
            '        idx = (flat // max(1, (n * tiles) // slots)) % slots',
            "    elif PLAN['contention'] == 'reverse':",
            '        idx = (n * tiles - 1 - flat) % slots',
            '    else:',
            '        idx = flat % slots',
            # a tile of the destination may extend past its end: those elements are ignored
            '    ran = idx < slots',
            "    if PLAN['branch']:",
            '        ran = ran & (tile % 2 == 0)',
            "    pattern = (flat % 3) != 1 if PLAN['mask'] else torch.ones_like(ran)",
            '    landed = ran & pattern',
            # a lane the pattern leaves out still runs a compare-and-swap, which then fails
            "    ran = ran if PLAN['cas'] else landed",
            "    out = torch.full((slots,), float(PLAN['init']), dtype=torch.float64)",
            "    op = PLAN['op']",
            "    if op == 'add':",
            '        out.index_add_(0, idx[landed], v[landed])',
            "    elif op in ('max', 'min'):",
            "        out = out.scatter_reduce(0, idx[landed], v[landed], 'amax' if op == 'max' else 'amin', "
            'include_self=True)',
            "    elif op == 'xchg':",
            '        out[idx[landed]] = v[landed]',
            '    else:',
            '        acc = out.to(torch.int64)',
            '        for i, value in zip(idx[landed].tolist(), v[landed].to(torch.int64).tolist()):',
            "            acc[i] = acc[i] & value if op == 'and' else acc[i] | value if op == 'or' else acc[i] ^ value",
            '        out = acc.double()',
            "    if PLAN['old']:",
            # the exchange returned the initial value, which the second atomic added
            "        out.index_add_(0, idx[ran], torch.full((int(ran.sum()),), float(PLAN['init']), "
            'dtype=torch.float64))',
            # integer atomics wrap to the slot's width (the second atomic of `old` can carry a high slot past it)
            "    dt = PLAN['out_dt']",
            "    if dt[0] in 'iu':",
            '        span = 1 << int(dt[1:])',
            "        wrap = [int(value) % span for value in out.tolist()]",
            "        wrap = [value - span if dt[0] == 'i' and value >= span // 2 else value for value in wrap]",
            '        out = torch.tensor(wrap, dtype=torch.float64)',
            "    return out.reshape(-1, PLAN['cols']) if PLAN['cols'] else out"])
