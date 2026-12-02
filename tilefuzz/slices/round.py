"""Rounding conversions: inexact values through every conversion path.

The cast slice keeps every value exactly representable, so it cannot see a
conversion that rounds wrongly. Here the inputs are ties and near-ties of
the destination grid, subnormals and range edges, and the reference is the
correctly rounded result (one rounding, ties to even, or toward zero for
Triton's fp_downcast_rounding='rtz'); float-to-integer conversions truncate.
A conversion can go through a wider format first, which must not change it.

cuTile adds what the other front ends lack: every rounding mode that
`ct.astype(..., rounding_mode=)` accepts for the conversion (nearest even,
toward zero, toward -inf, toward +inf, nearest with ties away), the tile-only
formats tfloat32, float4_e2m1fn and float8_e8m0fnu, integer to integer
conversions (wrap-around, sign and zero extension), a second rounding after
the first (the two must not be fused), and two grid forms (a block per tile,
or a grid-stride loop over `ct.num_tiles` / `ct.num_blocks`). Each of them
has an exact reference: a value rounds once, in its mode, per conversion.
"""
import inspect
import zlib

from .base import CUTILE_OPT_LEVELS, GUARD, Slice, legalize_cutile_configs
from .runtime import CUTILE_IMPORT, SOURCES, _SLICE_FORMATS
from .dtypes import DTYPES

FLOATS = ('f64', 'f32', 'f16', 'bf16', 'f8e4', 'f8e5')
INTEGERS = ('i8', 'i16', 'i32', 'i64', 'u8')
TRITON_BLOCKS = (64, 128, 256, 1024)
TILELANG_BLOCKS = (128, 256, 512)
WIDTH = {'f64': 64, 'f32': 32, 'f16': 16, 'bf16': 16, 'f8e4': 8, 'f8e5': 8}


def wider(via, src):
    """True when float format via represents every value of src exactly."""
    order = {'f8e4': ('f16', 'bf16', 'f32', 'f64'), 'f8e5': ('f16', 'bf16', 'f32', 'f64'),
             'f16': ('f32', 'f64'), 'bf16': ('f32', 'f64'), 'f32': ('f64',), 'f64': (),
             'i8': ('f16', 'bf16', 'f32', 'f64'), 'u8': ('f16', 'bf16', 'f32', 'f64'),
             'i16': ('f32', 'f64'), 'i32': ('f64',), 'i64': ()}
    return via in order[src]


# ---- cuTile -----------------------------------------------------------------
# Source types: every float and every integer array dtype (torch 2.4 has the unsigned
# 16-64 bit dtypes). Destinations add the tile-only float formats, which no array
# holds: a program converts into them and widens the result to float32 (exactly) before
# the store.
CUTILE_INTEGERS = INTEGERS + ('u16', 'u32', 'u64')
CUTILE_TILE_FORMATS = ('tf32', 'f4e2', 'f8e8')
CUTILE_SRC = FLOATS + CUTILE_INTEGERS
CUTILE_DST = FLOATS[1:] + CUTILE_TILE_FORMATS + CUTILE_INTEGERS
CUTILE_VIA = ('none', 'f16', 'bf16', 'f32', 'f64', 'tf32')
CUTILE_THEN = ('none', 'f32', 'f16', 'bf16', 'f8e4', 'f8e5', 'tf32', 'f4e2', 'f8e8')
# Rounding-mode knob values and the cuda.tile.RoundingMode member each spells; 'default'
# passes no rounding_mode (nearest even), 'rtne' passes RN explicitly.
CUTILE_MODES = ('default', 'rtne', 'rtz', 'rtm', 'rtp', 'rta')
CUTILE_ROUNDING = {'rtne': 'RN', 'rtz': 'RZ', 'rtm': 'RM', 'rtp': 'RP', 'rta': 'RA'}
CUTILE_INTERNAL = {'default': 'rn', 'rtne': 'rn', 'rtz': 'rz', 'rtm': 'rm', 'rtp': 'rp', 'rta': 'ra'}
CUTILE_BLOCKS = (32, 64, 128, 256, 1024)
CUTILE_PADS = ('zero', 'neg_zero', 'nan', 'pos_inf', 'neg_inf', 'undetermined')
CUTILE_PAD_MODES = {name: name.upper() for name in CUTILE_PADS}
CUTILE_LATENCY = (0, 1, 5, 10)
# The first architecture that supports a format (check_dtype_support in cuda.tile 1.7.0);
# a program for 'native' counts as the oldest, as for the other fp8 knobs. float8_e5m3fnu is
# left out: the front end admits it from sm_107 on by number, but tileiras 13.4 compiles it
# for sm_107 only, and no target is sm_107.
CUTILE_MIN_SM = {'f8e4': 90, 'f8e5': 90, 'f4e2': 100, 'f8e8': 100}
CUTILE_ARCH = {'native': 0, 'sm80': 80, 'sm90': 90, 'sm100': 100, 'sm120': 120}
# What replaces a format the target lacks.
CUTILE_FALLBACK = {'f8e4': 'f16', 'f8e5': 'f16', 'f4e2': 'f16', 'f8e8': 'f32'}
CUTILE_TYPE = {'f64': 'ct.float64', 'f32': 'ct.float32', 'f16': 'ct.float16', 'bf16': 'ct.bfloat16',
               'f8e4': 'ct.float8_e4m3fn', 'f8e5': 'ct.float8_e5m2', 'tf32': 'ct.tfloat32',
               'f4e2': 'ct.float4_e2m1fn', 'f8e8': 'ct.float8_e8m0fnu', 'i8': 'ct.int8', 'i16': 'ct.int16',
               'i32': 'ct.int32', 'i64': 'ct.int64', 'u8': 'ct.uint8', 'u16': 'ct.uint16', 'u32': 'ct.uint32',
               'u64': 'ct.uint64'}
# Torch dtype of the arrays that hold a format (the tile-only formats have none).
CUTILE_TORCH = {'f64': 'float64', 'f32': 'float32', 'f16': 'float16', 'bf16': 'bfloat16', 'f8e4': 'float8_e4m3fn',
                'f8e5': 'float8_e5m2', 'i8': 'int8', 'i16': 'int16', 'i32': 'int32', 'i64': 'int64',
                'u8': 'uint8', 'u16': 'uint16', 'u32': 'uint32', 'u64': 'uint64'}
# (significand bits, minimum normal exponent, largest finite, has infinities) of the tile-only
# formats: tf32 has float32's exponent and 10 stored significand bits; float4_e2m1fn has the
# subnormal 0.5, the normals 1 to 6 and no NaN or infinity; float8_e8m0fnu holds the powers of
# two 2**-127 .. 2**127 (no sign, no zero).
CUTILE_FORMATS = {'tf32': (11, -126, (2 - 2.0 ** -10) * 2.0 ** 127, True), 'f4e2': (2, 0, 6.0, False),
                  'f8e8': (1, -127, 2.0 ** 127, False)}
_FORMATS = {**_SLICE_FORMATS, **CUTILE_FORMATS}


def is_integer(fmt):
    return fmt[0] in 'iu' and fmt[1:].isdigit()


def int_bits(fmt):
    return int(fmt[1:])


def exact_via(via, src):
    """True when float format via holds every value of src exactly (cuTile)."""
    exact = {'f16': ('f8e4', 'f8e5', 'i8', 'u8'), 'bf16': ('f8e4', 'f8e5', 'i8', 'u8'),
             'tf32': ('f16', 'bf16', 'f8e4', 'f8e5', 'i8', 'u8'),
             'f32': ('f16', 'bf16', 'f8e4', 'f8e5', 'i8', 'u8', 'i16', 'u16'),
             'f64': ('f32', 'f16', 'bf16', 'f8e4', 'f8e5', 'i8', 'u8', 'i16', 'u16', 'i32', 'u32')}
    return src in exact.get(via, ())


def ftof_modes(src, dst):
    """The rounding modes that `ct.astype(x, dst, rounding_mode=)` accepts for a float to float
    conversion from src (FTOF_ROUNDING_REGISTRY of cuda.tile 1.7.0), as 'rn', 'rz', 'rm', 'rp' and
    'ra'. bfloat16 to float16 lists the directed modes the front end allows and the Tile IR verifier
    of tileiras 13.4 rejects ('cuda_tile.ftof' op invalid rounding mode specified): a finding, kept
    reachable. An empty tuple means the conversion is the identity."""
    every = ('rn', 'rz', 'rm', 'rp', 'ra')
    if src == dst:
        return ()
    if dst == 'f64':
        return every
    if dst == 'f32':
        return ('rn', 'rz') if src == 'f8e8' else every[:4] if src == 'f64' else every
    if dst == 'tf32':
        return ('rn', 'rz') if src in ('f64', 'f8e8') else ('rn', 'rz', 'ra')
    if dst == 'f16':
        return every if src in ('bf16', 'f8e4', 'f8e5', 'f4e2') else ('rn', 'rz')
    if dst == 'bf16':
        return ('rn', 'rz')
    if dst == 'f8e8':
        return ('rz', 'rp')
    return ('rn',)  # float8_e4m3fn, float8_e5m2, float4_e2m1fn


def cutile_legal_modes(src, dst):
    """The values of a `mode` knob legal for a conversion src -> dst: 'default' (no rounding_mode,
    nearest even) when nearest even is allowed, the spelled modes the conversion accepts. Integers
    take none."""
    if is_integer(src) or is_integer(dst):
        return ('default',)
    modes = ftof_modes(src, dst)
    spelled = tuple(name for name in CUTILE_MODES[1:] if CUTILE_INTERNAL[name] in modes)
    return (('default',) + spelled) if 'rn' in modes else spelled


def fallback_mode(mode, modes):
    """The legal mode that replaces an illegal one: a directed or ties-away request settles on
    toward zero when the conversion has it, anything else on the first legal mode."""
    return 'rtz' if mode in ('rtm', 'rtp', 'rta') and 'rtz' in modes else modes[0]


def _slice_round_modes(x, fmt, mode='rn'):
    """Correctly rounded conversion of float64 values to a binary format in one of cuTile's
    rounding modes: rn (nearest, ties to even), rz (toward zero), rm (toward -inf), rp (toward
    +inf) or ra (nearest, ties away from zero); subnormals included. Past the format's range a mode
    that rounds away gives infinity (NaN for a format without one), the others the largest finite
    value."""
    import torch
    mant, emin, largest, has_inf = _SLICE_FORMATS[fmt]
    a = x.abs()
    _, exponent = torch.frexp(a)
    e = torch.clamp(exponent.to(torch.float64) - 1, min=emin)
    quantum = torch.pow(torch.full_like(a, 2.0), e - (mant - 1))
    q = a / quantum
    low = torch.floor(q)
    if mode == 'rn':
        r = torch.round(q)
    elif mode == 'ra':
        r = torch.where(q - low >= 0.5, low + 1, low)
    elif mode == 'rz':
        r = low
    else:
        up = x > 0 if mode == 'rp' else x < 0
        r = torch.where(up & (q > low), low + 1, low)
    out = r * quantum
    over = out > largest
    if mode in ('rn', 'ra'):
        jump = torch.ones_like(over)
    elif mode == 'rz':
        jump = torch.zeros_like(over)
    else:
        jump = x > 0 if mode == 'rp' else x < 0
    unrepresentable = torch.full_like(out, float('inf') if has_inf else float('nan'))
    out = torch.where(over, torch.where(jump, unrepresentable, torch.full_like(out, largest)), out)
    out = torch.where(a == 0, a, out)
    out = torch.where(torch.isinf(a), a if has_inf else torch.full_like(a, float('nan')), out)
    out = torch.where(torch.isnan(a), a, out)
    return torch.copysign(out, x)


def _slice_wrapint(x, dt):
    """Exact integers x (as float64) converted to integer type dt: two's complement wrap-around
    (a narrowing drops the high bits, a change of sign at one width reinterprets, a widening
    extends by the source's signedness, which keeps the value). The wrap is computed on Python
    integers: a float64 remainder modulo 2**64 rounds (-14 became 2**64, then 0)."""
    import math
    import torch
    bits = int(dt[1:])
    modulus = 1 << bits

    def wrap(value):
        if not math.isfinite(value):
            return float('nan')
        v = int(value) % modulus
        if dt[0] == 'i' and v >= modulus >> 1:
            v -= modulus
        return float(v)
    t = torch.trunc(x)
    return torch.tensor([wrap(v) for v in t.flatten().tolist()], dtype=torch.float64).reshape(t.shape).to(t.device)


def _slice_convert_chain(x, steps):
    """Reference of a chain of conversions, steps = ((format, mode), ...): a float format rounds
    once in its mode, an integer type truncates toward zero and wraps."""
    v = x
    for fmt, mode in steps:
        if fmt[0] in 'iu' and fmt[1:].isdigit():
            v = _slice_wrapint(v, fmt)
        else:
            v = _slice_round_modes(v, fmt, mode)
    return v


def _slice_round_values_ct(src, steps, n, seed, mix):
    """_slice_round_values for a chain of conversions, steps = ((format, mode), ...): ties and
    near-ties of the first format's grid, kept inside the range of every later format (an overflow
    would be infinity in one format and a NaN or a saturated value in another), exact in src; a few
    float64 values off the grid by an ulp; positive powers of two and more for float8_e8m0fnu, which
    has no sign and no zero; integers across the whole source range for an integer to integer
    conversion (a narrowing wraps)."""
    import torch
    first = steps[0][0]
    integer = src[0] in 'iu' and src[1:].isdigit()
    if integer and first[0] in 'iu' and first[1:].isdigit():
        g = torch.Generator().manual_seed(seed)
        bits = min(int(src[1:]), 53)
        lo, hi = (0, 2 ** bits - 1) if src[0] == 'u' else (-2 ** (bits - 1), 2 ** (bits - 1) - 1)
        if first == 'u64':
            lo = 0  # a negative value would wrap to a number float64 cannot hold
        magnitude = torch.pow(2.0, torch.rand(n, generator=g).double() * bits)
        sign = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0).double()
        values = torch.trunc(sign * magnitude)
        edges = torch.tensor([lo, hi, 0, 1, hi - 1, lo + 1, 2 ** (bits // 2), 2 ** (bits // 2) - 1,
                              -(2 ** (bits // 2)), 127, 128, 255, 256, -128, -129], dtype=torch.float64)
        pick = torch.rand(n, generator=g) < 0.3
        values = torch.where(pick, edges[torch.randint(0, len(edges), (n,), generator=g)], values)
        return torch.clamp(values, lo, hi)
    values = _slice_round_values(src, first, n, seed, mix)
    if len(steps) > 1:
        # no later format may overflow: bound by the largest value of each, rounded toward zero
        # onto the grid of the formats before it
        bound = float('inf')
        for fmt, _ in reversed(steps):
            bound = min(bound, _SLICE_FORMATS[fmt][2])
            bound = _slice_round_modes(torch.full((1,), bound, dtype=torch.float64), fmt, 'rz').item()
        values = torch.clamp(values, -bound, bound)
        values = torch.trunc(values) if integer else _slice_round_modes(values, src, 'rz')
    if src == 'f64' and first in _SLICE_FORMATS:
        # an ulp or two of float64 off the grid: a conversion that goes through float32 first
        # rounds the offset away and then breaks the tie the other way
        g = torch.Generator().manual_seed(seed + 29)
        toward = torch.where(torch.rand(n, generator=g) < 0.5, float('inf'), -float('inf')).double()
        count = torch.randint(0, 3, (n,), generator=g)
        for k in range(2):
            values = torch.where(count > k, torch.nextafter(values, toward), values)
        bound = _SLICE_FORMATS[steps[-1][0]][2] if steps[-1][0] in _SLICE_FORMATS else float('inf')
        values = torch.clamp(values, -bound, bound)
    if any(fmt == 'f8e8' for fmt, _ in steps):
        g = torch.Generator().manual_seed(seed + 17)
        values = values.abs()
        values = torch.where(values < 2.0 ** -126, torch.ones_like(values), values)
        _, exponent = torch.frexp(values)
        power = torch.ldexp(torch.ones_like(values), exponent - 1)
        values = torch.where(torch.rand(n, generator=g) < 0.25, power, values)
    return values


CUTILE_ROUND_SOURCES = '\n\n'.join(
    [f'_SLICE_FORMATS.update({CUTILE_FORMATS!r})'] +
    [inspect.getsource(fn) for fn in (_slice_round_modes, _slice_wrapint, _slice_convert_chain,
                                      _slice_round_values_ct)])


class RoundSlice(Slice):
    name = 'round'
    backends = ('triton', 'tilelang', 'cutile')
    # cuTile's simplest conversion rounds to nearest without naming a mode, in one step, one block per tile.
    SIMPLEST = {'mode': {'cutile': 'default'}, 'vmode': 'default', 'mode2': 'default', 'then': 'none',
                'sched': 'direct', 'pad': 'zero', 'bounds': 1, 'lat': 0, 'tma': 'auto'}

    def space(self, backend):
        if backend == 'cutile':
            space = {'src': CUTILE_SRC, 'dst': CUTILE_DST, 'via': CUTILE_VIA, 'vmode': CUTILE_MODES,
                     'mix': ('ties', 'wide', 'edges'), 'rows': (1, 2, 4), 'tail': ('none', 'last'), 'pair': (0, 1),
                     'mode': CUTILE_MODES, 'then': CUTILE_THEN, 'mode2': CUTILE_MODES, 'block': CUTILE_BLOCKS,
                     'sched': ('direct', 'stride'), 'pad': CUTILE_PADS, 'bounds': (1, 0), 'lat': CUTILE_LATENCY,
                     'tma': ('auto', 'off'), 'opt': CUTILE_OPT_LEVELS, 'opt2': CUTILE_OPT_LEVELS}
            space.update(self.config_space(backend))
            return space
        space = {'src': FLOATS + INTEGERS, 'dst': FLOATS[1:] + INTEGERS, 'via': ('none', 'f32', 'f64'),
                 'mix': ('ties', 'wide', 'edges'), 'rows': (1, 2, 4), 'tail': ('none', 'last'), 'pair': (0, 1)}
        if backend == 'triton':
            space.update(mode=('rtne', 'rtz'), block=TRITON_BLOCKS, warps=(1, 2, 4, 8), warps2=(1, 2, 4, 8))
        else:
            space.update(block=TILELANG_BLOCKS, stage=('global', 'fragment', 'shared'),
                         threads=(32, 64, 128, 256), threads2=(32, 64, 128, 256))
        space.update(self.config_space(backend))
        return space

    def sample(self, rng, backend):
        params = super().sample(rng, backend)
        if backend == 'cutile' and rng.random() < 0.35:
            # float sources feed most of the rounding modes: lean toward them
            params['src'] = rng.choice(FLOATS)
        return params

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
        src, dst = params['src'], params['dst']
        if src == dst or (src in INTEGERS and dst in INTEGERS):
            params['dst'] = dst = 'f16' if src != 'f16' else 'bf16'
        # Neither front end converts between integers and fp8.
        if (src in INTEGERS and DTYPES[dst].is_fp8) or (dst in INTEGERS and DTYPES[src].is_fp8):
            params['dst'] = dst = 'f32'
        if src in INTEGERS and dst in INTEGERS:
            params['dst'] = dst = 'f32'
        if params['via'] != 'none' and (not wider(params['via'], src) or params['via'] == dst):
            params['via'] = 'none'
        rounding = src in FLOATS and dst in FLOATS and WIDTH[dst] < WIDTH[src if params['via'] == 'none'
                                                                         else params['via']]
        if backend == 'triton' and (params['mode'] == 'rtz') and not rounding:
            params['mode'] = 'rtne'
        if dst in INTEGERS:
            params['mix'] = 'wide'
        if backend == 'tilelang':
            for knob in ('threads', 'threads2'):
                params[knob] = min(params[knob], params['block'])
        if not params['pair']:
            params['warps2' if backend == 'triton' else 'threads2'] = params['warps' if backend == 'triton' else 'threads']
        rows = params['rows']
        n = rows * params['block'] - (params['block'] // 4 + 1 if params['tail'] == 'last' else 0)
        return {'backend': backend, 'n': n, 'mode': params.get('mode', 'rtne')}

    def legalize_cutile(self, params):
        """Repair a cuTile program: the formats its target has, a conversion that exists, a rounding
        mode ct.astype accepts for each float conversion, a second format whose range keeps the
        values finite, and the knobs that need a ragged tail or a plain load."""
        space = self.space('cutile')
        for knob, values in space.items():
            if params.get(knob) not in values:
                params[knob] = values[0]
        for knob in list(params):
            if knob not in space:
                del params[knob]
        arch = CUTILE_ARCH[params['cfg_target']]

        def usable(fmt):
            return CUTILE_MIN_SM.get(fmt, 0) <= arch
        src, via, dst, then = params['src'], params['via'], params['dst'], params['then']
        if not usable(src):
            src = CUTILE_FALLBACK[src]
        if not usable(dst):
            dst = CUTILE_FALLBACK[dst]
        if src == dst:
            dst = 'f16' if src != 'f16' else 'bf16'
        if is_integer(src) and not is_integer(dst):
            # a narrow float format takes only integers its first conversion holds exactly: the
            # path through float16 or float32 would otherwise round twice
            limit = {'f8e4': 8, 'f8e5': 8, 'f4e2': 8, 'tf32': 16}.get(dst, 64)
            if int_bits(src) > limit:
                dst = 'f32'
        if via != 'none' and (is_integer(dst) or not exact_via(via, src) or via == dst):
            via = 'none'
        params['src'], params['dst'], params['via'] = src, dst, via
        # the rounding mode of each float to float conversion
        origin = via if via != 'none' else src
        if via != 'none':
            modes = cutile_legal_modes(src, via)
            if params['vmode'] not in modes:
                params['vmode'] = fallback_mode(params['vmode'], modes)
        else:
            params['vmode'] = 'default'
        modes = cutile_legal_modes(origin, dst)
        if params['mode'] not in modes:
            params['mode'] = fallback_mode(params['mode'], modes)
        # a second conversion: a float format the target has, whose values the first one keeps
        # (float8_e8m0fnu has no sign and no zero, so only a wide-exponent format feeds it)
        if is_integer(dst) or then == dst or not usable(then) or (then == 'f8e8' and dst not in ('f32', 'bf16', 'tf32')):
            then = 'none'
        params['then'] = then
        modes = cutile_legal_modes(dst, then) if then != 'none' else ('default',)
        if params['mode2'] not in modes:
            params['mode2'] = fallback_mode(params['mode2'], modes)
        if is_integer(src) or is_integer(dst):
            params['pad'] = 'zero'
        if params['tail'] != 'none':
            params['bounds'] = 1
        if not params['bounds']:
            params['pad'] = 'zero'  # an unchecked load has no padding
        if is_integer(dst):
            params['mix'] = 'wide'
        if not params['pair']:
            params['opt2'] = params['opt']
        legalize_cutile_configs(params)
        steps = [(dst, params['mode'])] + ([(then, params['mode2'])] if then != 'none' else [])
        last = steps[-1][0]
        rows, block = params['rows'], params['block']
        n = rows * block - (block // 4 + 1 if params['tail'] == 'last' else 0)
        grid = rows if params['sched'] == 'direct' else max(1, rows // 2)
        return {'backend': 'cutile', 'n': n, 'mode': params['mode'], 'via': via, 'steps': steps,
                'store': last if last in CUTILE_TORCH else 'f32', 'grid': grid}

    def plan_data(self, params, plan):
        return {}

    def is_plain(self, params, plan):
        """Does a cuTile program compute what the Triton and TileLang programs of the same knobs
        compute? Then its harness is theirs word for word (cross-DSL twins): one conversion in
        nearest-even or toward-zero rounding between formats they have."""
        return (len(plan['steps']) == 1 and params['src'] in FLOATS + INTEGERS and params['dst'] in FLOATS[1:] + INTEGERS
                and params['via'] in ('none', 'f32', 'f64') and params['mode'] in ('default', 'rtne', 'rtz')
                and not (params['src'] in INTEGERS and params['dst'] in INTEGERS)
                and not (params['mode'] == 'rtz' and not (params['src'] in FLOATS and params['dst'] in FLOATS))
                and not (params['src'] in INTEGERS and DTYPES[params['dst']].is_fp8)
                and not (params['dst'] in INTEGERS and DTYPES[params['src']].is_fp8))

    def emit(self, program, config):
        params = dict(program.params)
        plan = self.legalize(params, program.backend)
        if params != program.params:
            raise ValueError('slice program parameters are not legalized')
        seed = config.input_seed if config is not None else 0
        backend = program.backend
        src, dst, n = params['src'], params['dst'], plan['n']
        if backend == 'cutile':
            kernel = self.cutile_kernel(params, plan)
        else:
            kernel = self.triton_kernel(params, plan) if backend == 'triton' else self.tilelang_kernel(params, plan)
        imports = ('import triton\nimport triton.language as tl' if backend == 'triton'
                   else CUTILE_IMPORT if backend == 'cutile'
                   else 'import tilelang\nimport tilelang.language as T')
        extended = backend == 'cutile' and not self.is_plain(params, plan)
        seed_text = f'{seed!r} * 7919 + {zlib.crc32((src + dst).encode()) % 7919}'
        if extended:
            steps = tuple((fmt, CUTILE_INTERNAL[mode]) for fmt, mode in plan['steps'])
            generate = f'_slice_round_values_ct({src!r}, {steps!r}, {n}, {seed_text}, {params["mix"]!r})'
            expected = f'_slice_convert_chain(x, {steps!r})'
        else:
            generate = f'_slice_round_values({src!r}, {dst!r}, {n}, {seed_text}, {params["mix"]!r})'
            if dst in INTEGERS:
                expected = 'torch.trunc(x)'
            else:
                mode = {'default': 'rtne', 'rtne': 'rtne', 'rtz': 'rtz'}[plan['mode']] if backend == 'cutile' else plan['mode']
                expected = f"_slice_round(x, {dst!r}, {mode!r})"
        in_torch = CUTILE_TORCH[src] if backend == 'cutile' else DTYPES[src].torch
        out_torch = CUTILE_TORCH[plan['store']] if backend == 'cutile' else DTYPES[dst].torch
        lines = [
            'import sys', 'import torch', imports, '', SOURCES, '',
        ] + ([CUTILE_ROUND_SOURCES, ''] if extended else []) + [
            kernel, '',
            'def main():',
            f"    compile_only = _slice_target({params.get('cfg_target', 'native')!r}, {backend!r}, {params.get('cfg_amd', 'none')!r})",
            f'    x = {generate}',
            "    print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
            f'    expected = {expected}',
            f'    X = _slice_storage(x, {in_torch!r})',
            f'    for label, options in {self.variants(params, backend)!r}:',
            '        previous = None',
            '        for run in range(2):',
            f'            storage, out = _slice_output(({n},), {out_torch!r}, {GUARD})',
            "            print(f'TILESMITH_STAGE=execute:{label}:{run}', file=sys.stderr, flush=True)",
            '            try:',
            '                launch(X, out, options)',
            '                torch.cuda.synchronize()',
            '            except Exception as exc:',
            '                _slice_reject(exc)',
            '                raise',
            '            if compile_only:',
            '                break',
            f'            guard = torch.cat([storage[:{GUARD}].float(), storage[-{GUARD}:].float()])',
            '            if not bool((guard == 7).all()):',
            "                raise RuntimeError(f'WRONG RESULT: output canary modified by slice=round variant={label}')",
            '            if previous is not None and not torch.equal(_slice_bits(previous), _slice_bits(out)):',
            "                raise RuntimeError(f'WRONG RESULT: repeat determinism of slice=round variant={label}')",
            "            _slice_compare(out, expected, f'slice=round variant={label}')",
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

    def triton_kernel(self, params, plan):
        block, src, dst, via = params['block'], params['src'], params['dst'], params['via']
        convert = 'x'
        if via != 'none':
            convert = f'{convert}.to({DTYPES[via].triton})'
        rounding = ", fp_downcast_rounding='rtz'" if params['mode'] == 'rtz' else ''
        convert = f'{convert}.to({DTYPES[dst].triton}{rounding})'
        other = '0.0' if src in FLOATS else '0'
        return f'''@triton.jit
def kernel(X, OUT, n):
    offs = tl.program_id(0) * {block} + tl.arange(0, {block})
    mask = offs < n
    x = tl.load(X + offs, mask=mask, other={other})
    tl.store(OUT + offs, {convert}, mask=mask)


def launch(X, out, options):
    kernel[({params['rows']},)](X, out, {plan['n']}, **options)'''

    def tilelang_kernel(self, params, plan):
        block, src, dst, via, n = params['block'], params['src'], params['dst'], params['via'], plan['n']
        s_t, d_t = DTYPES[src].tilelang, DTYPES[dst].tilelang
        value = 'X[bx * %d + i]' % block if params['stage'] == 'global' else 'xs[i]'
        if via != 'none':
            value = f'T.cast({value}, "{DTYPES[via].tilelang}")'
        value = f'T.cast({value}, "{d_t}")'
        guard = f'bx * {block} + i < {n}'
        if params['stage'] == 'global':
            body = [f'for i in T.Parallel({block}):', f'    if {guard}:', f'        O[bx * {block} + i] = {value}']
        else:
            alloc = 'T.alloc_fragment' if params['stage'] == 'fragment' else 'T.alloc_shared'
            body = [f'xs = {alloc}(({block},), "{s_t}")', f'of = T.alloc_fragment(({block},), "{d_t}")',
                    f'for i in T.Parallel({block}):',
                    f'    xs[i] = T.if_then_else({guard}, X[T.min(bx * {block} + i, {n - 1})], T.cast(0, "{s_t}"))',
                    f'for i in T.Parallel({block}):', f'    of[i] = {value}',
                    f'for i in T.Parallel({block}):', f'    if {guard}:', f'        O[bx * {block} + i] = of[i]']
        text = '\n'.join('                ' + line for line in body)
        return f'''def build(threads, configs):
    @tilelang.jit(pass_configs=configs)
    def kern():
        @T.prim_func
        def main(X: T.Tensor(({n},), "{s_t}"), O: T.Tensor(({n},), "{d_t}")):
            with T.Kernel({params['rows']}, threads=threads) as bx:
{text}
        return main
    return kern()


_KERNELS = {{}}


def launch(X, out, options):
    key = (options['threads'], repr(sorted(options.get('pass_configs', {{}}).items())))
    if key not in _KERNELS:
        _KERNELS[key] = build(options['threads'], options.get('pass_configs'))
    _KERNELS[key](X, out)'''

    def cutile_kernel(self, params, plan):
        """One tile per block (`ct.bid`), or a grid-stride loop over the tile space (`ct.num_tiles`,
        `ct.num_blocks`) with fewer blocks than tiles; the conversions follow in order, every
        `rounding_mode` spelled out, and the load and store carry the program's hints."""
        block = params['block']
        checked = bool(params['bounds'])
        hints = (f', latency={params["lat"]}' if params['lat'] else '') + (', allow_tma=False' if params['tma'] == 'off' else '')
        padding = f', padding_mode=ct.PaddingMode.{CUTILE_PAD_MODES[params["pad"]]}' if checked else ', check_bounds=False'
        steps = []
        if plan['via'] != 'none':
            steps.append(f'v = ct.astype(v, {CUTILE_TYPE[plan["via"]]}{self.cutile_rounding(params["vmode"])})')
        for fmt, mode in plan['steps']:
            steps.append(f'v = ct.astype(v, {CUTILE_TYPE[fmt]}{self.cutile_rounding(mode)})')
        if plan['store'] != plan['steps'][-1][0]:
            steps.append(f'v = ct.astype(v, {CUTILE_TYPE[plan["store"]]})')
        store = (f'ct.store(OUT, index=(t,), tile=v{"" if checked else ", check_bounds=False"}'
                 f'{", allow_tma=False" if params["tma"] == "off" else ""})')
        body = [f'v = ct.load(X, index=(t,), shape=({block},){padding}{hints})'] + steps + [store]
        if params['sched'] == 'direct':
            lines = ['    t = ct.bid(0)'] + ['    ' + line for line in body]
        else:
            lines = [f'    for t in range(ct.bid(0), ct.num_tiles(X, 0, shape=({block},)), ct.num_blocks(0)):'
                     ] + ['        ' + line for line in body]
        return '\n'.join(['@ct.kernel', 'def kernel(X, OUT):'] + lines + [
            '', '', 'def launch(X, out, options):',
            f'    _slice_cutile_launch(kernel, ({plan["grid"]}, 1, 1), (X, out), options)'])

    @staticmethod
    def cutile_rounding(mode):
        return '' if mode == 'default' else f', rounding_mode=ct.RoundingMode.{CUTILE_ROUNDING[mode]}'
