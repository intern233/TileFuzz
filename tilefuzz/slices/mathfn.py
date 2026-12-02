"""Library math over full-precision values, with exact references.

The cast slice keeps every value small and exact; the round slice covers
conversions only. This slice calls the math libraries of each DSL directly:
Triton's tl.* math and libdevice (rounding-mode arithmetic, float/int
conversions, bit manipulation, exact float functions, approximations) and
TileLang's T.ieee_* arithmetic, rounding functions, bit operations,
reinterpretation and packed x2 arithmetic. Inputs are full-precision values
(random significands, integer bit patterns, grid midpoints, special values);
the reference evaluates each element exactly with rationals and rounds once
in the requested mode, so a correctly rounded operation is checked bit for
bit, while approximations get a tolerance of a few units in the last place.

Each catalog entry lists only the operand dtypes the front end accepts
(probed on Triton 3.8 / TileLang 0.1.14): a dtype the front end rejects is
noise, one it accepts and then miscompiles is the target.

cuTile (cuda.tile 1.7.0) has its own catalog: the correctly rounded float
operations in each rounding mode `ct.add/sub/mul/truediv/sqrt(..,
rounding_mode=)` takes, with `flush_to_zero` on float32; the approximations
(`ct.exp`, `ct.tanh` with FULL or APPROX, `ct.sin`, `ct.pow`, ...); integer
arithmetic, bit operations and shifts; comparisons, `ct.where`, `ct.isnan`;
`ct.bitcast`; and multiply-adds, fused and not. Rounding mode, flush-to-zero,
NaN propagation, the grid form (one block per tile or a grid-stride loop) and
the bitcast target are knobs.
"""
import copy
import functools
import inspect
import math
import re
import zlib

from .base import (CUTILE_OPT_LEVELS, GUARD, HIP_TARGETS, Slice, TILELANG_SHAPES, TRITON_SHAPES, legalize_cutile_configs,
                   parse_shape, triton_offsets, valid_extents)
from .cast import cutile_axis_index
from .dtypes import DTYPES
from .runtime import CUTILE_IMPORT, SOURCES

FLOAT = ('f16', 'bf16', 'f32', 'f64')
F32_64 = ('f32', 'f64')
SIGNED = ('i8', 'i16', 'i32', 'i64')
UNSIGNED = ('u8', 'u16', 'u32', 'u64')
INTEGER = SIGNED + UNSIGNED
TRITON_TYPE = {'f16': 'tl.float16', 'bf16': 'tl.bfloat16', 'f32': 'tl.float32', 'f64': 'tl.float64',
               'f8e4': 'tl.float8e4nv', 'f8e5': 'tl.float8e5', 'i8': 'tl.int8', 'i16': 'tl.int16',
               'i32': 'tl.int32', 'i64': 'tl.int64', 'u8': 'tl.uint8', 'u16': 'tl.uint16',
               'u32': 'tl.uint32', 'u64': 'tl.uint64'}
TILELANG_TYPE = {'f16': 'float16', 'bf16': 'bfloat16', 'f32': 'float32', 'f64': 'float64',
                 'f8e4': 'float8_e4m3', 'f8e5': 'float8_e5m2', 'i8': 'int8', 'i16': 'int16', 'i32': 'int32',
                 'i64': 'int64', 'u8': 'uint8', 'u16': 'uint16', 'u32': 'uint32', 'u64': 'uint64'}
TORCH_TYPE = {'f16': 'float16', 'bf16': 'bfloat16', 'f32': 'float32', 'f64': 'float64',
              'f8e4': 'float8_e4m3fn', 'f8e5': 'float8_e5m2', 'i8': 'int8', 'i16': 'int16', 'i32': 'int32',
              'i64': 'int64', 'u8': 'uint8', 'u16': 'uint16', 'u32': 'uint32', 'u64': 'uint64'}
# Same-width twins for reinterpretation.
TWIN = {'f16': 'i16', 'bf16': 'i16', 'f32': 'i32', 'f64': 'i64', 'f8e4': 'i8', 'f8e5': 'u8',
        'i16': 'f16', 'u16': 'bf16', 'i32': 'f32', 'u32': 'f32', 'i64': 'f64', 'u64': 'f64', 'i8': 'f8e4',
        'u8': 'f8e5'}
WIDE = {'f16': 'f64', 'bf16': 'f64', 'f32': 'f64', 'i8': 'i64', 'i16': 'i64', 'i32': 'i64', 'u8': 'i64',
        'u16': 'i64', 'u32': 'i64'}
FLOAT_REGIMES = ('small', 'wide', 'specials')
INT_REGIMES = ('small', 'bits', 'edges')


def is_float(dt):
    return dt[0] in 'fb'


@functools.lru_cache(maxsize=None)
def hip_libdevice():
    """Functions of Triton's HIP libdevice (empty without Triton installed)."""
    try:
        from triton.language.extra.hip import libdevice
    except Exception:
        return frozenset()
    return frozenset(name for name in dir(libdevice) if not name.startswith('_'))


def hip_supports(fn):
    """Whether an entry lowers for AMD: no PTX inline assembly, and every
    libdevice function it calls exists in the HIP libdevice."""
    if 'inline_asm' in fn.template:
        return False
    names = re.findall(r'libdevice\.(\w+)', fn.template)
    return all(name in hip_libdevice() for name in names)


class Fn:
    """One catalog entry. template names its operands {x}, {y}, {z};
    types are per operand ('$' is the entry's input dtype), out is the
    result dtype ('$' likewise), domains constrain each operand, ulps is 0
    for an exact result and the tolerance of an approximation otherwise."""

    def __init__(self, template, dtypes, sem, mode='rn', out='$', types=('$', '$', '$'),
                 domains=('any', 'any', 'any'), regimes=None, ulps=0, signed=False, const=None, packed=False,
                 helper='', wraps=None):
        self.template, self.dtypes, self.sem, self.mode = template, tuple(dtypes), sem, mode
        self.helper = helper
        # wraps: the type the reference computes in when the DSL declares the
        # result as out (the bits of a u32 result typed int32); ftz: Triton
        # links libdevice with flush-to-zero, so f32 subnormals are unchecked
        self.wraps = wraps
        self.ftz = template.startswith('libdevice.') or '(libdevice.' in template
        self.out, self.types, self.domains, self.ulps = out, types, domains, ulps
        self.regimes, self.signed, self.const, self.packed = regimes, signed, const, packed
        self.arity = sum(f'{{{v}}}' in template for v in 'xyz')

    def operand_types(self, dt):
        return [dt if t == '$' else t for t in self.types[:self.arity]]

    def out_type(self, dt):
        if self.out == '$':
            return dt
        if self.out == 'twin':
            return TWIN[dt]
        return self.out

    def allowed_regimes(self, dt):
        if self.regimes is not None:
            return self.regimes
        return FLOAT_REGIMES if is_float(dt) else INT_REGIMES


def rounding(prefix, sem, dtypes, arity, extra=None):
    """libdevice entries prefix_rn/_rz/_rd/_ru of one correctly rounded op.
    Triton links libdevice with flush-to-zero, so the operands avoid the
    range edges where results become subnormal."""
    operands = ', '.join('{' + v + '}' for v in 'xyz'[:arity])
    entries = {}
    for mode in ('rn', 'rz', 'rd', 'ru'):
        entries[f'{prefix}_{mode}'] = Fn(f'libdevice.{prefix}_{mode}({operands})', dtypes, sem, mode,
                                         regimes=('small', 'wide'), **(extra or {}))
    return entries


def conversions(name, src, dst, modes=('rn', 'rz', 'rd', 'ru'), regimes=None, domain='any', declared=None):
    """libdevice conversions name_rn/_rz/_rd/_ru; declared is the result type
    of the libdevice table when it differs from the conversion's target."""
    return {f'{name}_{m}': Fn(f'libdevice.{name}_{m}({{x}})', (src,), 'convert', m, out=declared or dst,
                              regimes=regimes or (f'ties:{dst}', 'wide', 'small'), domains=(domain,),
                              wraps=dst if declared else None)
            for m in modes}


def approximation(name, dtypes, sem, domain, ulps, template=None):
    return Fn(template or f'libdevice.{name}({{x}})', dtypes, sem, regimes=(f'range:{domain[0]}:{domain[1]}',),
              ulps=ulps)


# libdevice wrappers that Triton main removed, and the tl op that replaces each (same semantics):
# triton-lang/triton#12558 dropped libdevice.fma / fma_rn as redundant with tl.fma (round to nearest).
LIBDEVICE_REPLACED = {'fma_rn': 'tl.fma({x}, {y}, {z})'}


def _installed_libdevice():
    """The libdevice module of the installed Triton, or None (no Triton in this environment)."""
    try:
        from triton.language.extra.cuda import libdevice
        return libdevice
    except Exception:
        return None


def replace_removed_libdevice(catalog, libdevice):
    """Keep the catalog keys (scheduler knob values) stable; emit the tl replacement for a
    libdevice wrapper the installed Triton no longer has."""
    if libdevice is None:
        return catalog
    for name, template in LIBDEVICE_REPLACED.items():
        fn = catalog.get(name)
        if fn is not None and not hasattr(libdevice, name):
            fn = copy.copy(fn)
            fn.template = template
            catalog[name] = fn
    return catalog


def triton_catalog():
    c = {}
    # native tl operations
    for name, symbol, sem in (('add', '+', 'add'), ('sub', '-', 'sub'), ('mul', '*', 'mul')):
        c[name] = Fn(f'{{x}} {symbol} {{y}}', FLOAT + INTEGER, sem, const=3)
    c['div'] = Fn('{x} / {y}', FLOAT, 'div_approx', domains=('any', 'nonzero'), ulps=2, const=0.75)
    c['div_f64'] = Fn('{x} / {y}', ('f64',), 'div', domains=('any', 'nonzero'), const=0.75)
    c['div_rn'] = Fn('tl.div_rn({x}, {y})', ('f32',), 'div', domains=('any', 'nonzero'))
    c['fdiv'] = Fn('tl.fdiv({x}, {y})', FLOAT, 'div_approx', domains=('any', 'nonzero'), ulps=2)
    c['fdiv_ieee'] = Fn('tl.fdiv({x}, {y}, ieee_rounding=True)', FLOAT, 'div', domains=('any', 'nonzero'))
    c['sqrt'] = Fn('tl.sqrt({x})', F32_64, 'sqrt_approx', domains=('nonneg',), ulps=2)
    c['sqrt_rn'] = Fn('tl.sqrt_rn({x})', ('f32',), 'sqrt', domains=('nonneg',))
    c['rsqrt'] = Fn('tl.rsqrt({x})', F32_64, 'rsqrt_approx', domains=('pos',), ulps=4)
    c['fma'] = Fn('tl.fma({x}, {y}, {z})', F32_64, 'fma')
    c['fma_half'] = Fn('tl.fma({x}, {y}, {z})', ('f16', 'bf16'), 'fma', ulps=1)
    for name in ('exp', 'exp2', 'log', 'log2', 'sin', 'cos', 'erf', 'sigmoid'):
        domain = (1 / 64, 64) if name.startswith('log') else (-8, 8)
        c[name] = approximation(name, F32_64, name, domain, 16, template=f'tl.{name}({{x}})')
    c['floor'] = Fn('tl.floor({x})', F32_64, 'floor', regimes=('ties:i32', 'wide', 'specials'), signed=True)
    c['ceil'] = Fn('tl.ceil({x})', F32_64, 'ceil', regimes=('ties:i32', 'wide', 'specials'), signed=True)
    c['abs'] = Fn('tl.abs({x})', FLOAT + INTEGER, 'abs', signed=True)
    c['neg'] = Fn('-{x}', FLOAT + INTEGER, 'neg', signed=True)
    c['maximum'] = Fn('tl.maximum({x}, {y})', FLOAT + INTEGER, 'max', regimes=('small', 'wide', 'bits', 'edges'),
                      const=3)
    c['minimum'] = Fn('tl.minimum({x}, {y})', FLOAT + INTEGER, 'min', regimes=('small', 'wide', 'bits', 'edges'),
                      const=3)
    c['maximum_nan'] = Fn('tl.maximum({x}, {y}, propagate_nan=tl.PropagateNan.ALL)', FLOAT, 'pmax',
                          regimes=('specials',))
    c['minimum_nan'] = Fn('tl.minimum({x}, {y}, propagate_nan=tl.PropagateNan.ALL)', FLOAT, 'pmin',
                          regimes=('specials',))
    c['clamp'] = Fn('tl.clamp({x}, {y}, {z})', FLOAT, 'clamp', regimes=('small', 'wide'))
    # LLVM's NVPTX lowering of frem is x - trunc(x / y) * y: exact only for
    # small quotients and it drops the sign of a zero result (known)
    c['mod'] = Fn('{x} % {y}', FLOAT, 'fmod', domains=('any', 'nonzero'), const=0.75, regimes=('small',))
    c['imod'] = Fn('{x} % {y}', INTEGER, 'imod', domains=('any', 'nonzero'), const=3)
    c['idiv'] = Fn('{x} // {y}', INTEGER, 'idiv', domains=('any', 'nonzero'), const=3)
    c['cdiv'] = Fn('tl.cdiv({x}, {y})', INTEGER, 'cdiv', domains=('nonneg', 'small_pos'), regimes=('small',))
    c['umulhi'] = Fn('tl.umulhi({x}, {y})', ('i32', 'u32', 'i64', 'u64'), 'umulhi')
    c['not'] = Fn('~{x}', INTEGER, 'not')
    for name, symbol in (('and', '&'), ('or', '|'), ('xor', '^')):
        c[name] = Fn(f'{{x}} {symbol} {{y}}', INTEGER, name, const=3)
    for name, symbol in (('shl', '<<'), ('shr', '>>')):
        for dt in INTEGER:
            c[f'{name}_{dt}'] = Fn(f'{{x}} {symbol} {{y}}', (dt,), name, domains=('any', f'shift:{dt}'), const=3)
    c['bitcast'] = Fn('{x}.to({twin}, bitcast=True)', FLOAT + ('f8e4', 'f8e5', 'i16', 'u16', 'i32', 'u32', 'i64',
                                                               'u64', 'i8', 'u8'),
                      'bitcast', out='twin', regimes=('wide', 'specials', 'bits', 'edges'), signed=True)
    # libdevice: correctly rounded arithmetic in four rounding modes
    for prefix, sem, arity, extra in (('add', 'add', 2, None), ('sub', 'sub', 2, None), ('mul', 'mul', 2, None),
                                      ('div', 'div', 2, {'domains': ('any', 'nonzero')}),
                                      ('fma', 'fma', 3, None), ('rcp', 'rcp', 1, {'domains': ('nonzero',)}),
                                      ('sqrt', 'sqrt', 1, {'domains': ('nonneg',)})):
        c.update(rounding(prefix, sem, F32_64, arity, extra))
    c['rsqrt_rn'] = Fn('libdevice.rsqrt_rn({x})', ('f32',), 'rsqrt', domains=('pos',))
    # libdevice conversions
    c.update(conversions('double2float', 'f64', 'f32'))
    c.update(conversions('double2int', 'f64', 'i32'))
    # Triton's libdevice table declares the unsigned conversions as int32
    c.update(conversions('double2uint', 'f64', 'u32', domain='nonneg', declared='i32'))
    c.update(conversions('double2ll', 'f64', 'i64'))
    c.update(conversions('float2int', 'f32', 'i32'))
    c.update(conversions('float2uint', 'f32', 'u32', domain='nonneg', declared='i32'))
    c.update(conversions('float2ll', 'f32', 'i64'))
    for name, src, dst in (('int2float', 'i32', 'f32'), ('uint2float', 'u32', 'f32'), ('ll2float', 'i64', 'f32'),
                           ('ull2float', 'u64', 'f32'), ('ll2double', 'i64', 'f64'), ('ull2double', 'u64', 'f64')):
        c.update(conversions(name, src, dst, regimes=(f'ties:{dst}', 'bits', 'edges')))
    c['int2double_rn'] = Fn('libdevice.int2double_rn({x})', ('i32',), 'convert', out='f64', regimes=INT_REGIMES)
    c['uint2double_rn'] = Fn('libdevice.uint2double_rn({x})', ('u32',), 'convert', out='f64', regimes=INT_REGIMES)
    # libdevice exact float functions
    rounding_regimes = ('ties:i32', 'wide', 'specials')
    for name, sem in (('rint', 'rint'), ('nearbyint', 'rint'), ('round', 'round'), ('trunc', 'trunc'),
                      ('floor', 'floor'), ('ceil', 'ceil')):
        c[f'ld_{name}'] = Fn(f'libdevice.{name}({{x}})', F32_64, sem, regimes=rounding_regimes, signed=True)
    c['llrint'] = Fn('libdevice.llrint({x})', F32_64, 'convert', out='i64', regimes=('ties:i64', 'small'))
    c['llround'] = Fn('libdevice.llround({x})', F32_64, 'round', out='i64', regimes=('ties:i64', 'small'))
    c['ld_abs'] = Fn('libdevice.abs({x})', F32_64 + ('i32', 'i64'), 'cabs', signed=True)
    c['copysign'] = Fn('libdevice.copysign({x}, {y})', F32_64, 'copysign', signed=True)
    c['fmod'] = Fn('libdevice.fmod({x}, {y})', F32_64, 'fmod', domains=('any', 'nonzero'), signed=True,
                   regimes=('small', 'wide'))
    c['remainder'] = Fn('libdevice.remainder({x}, {y})', F32_64, 'remainder', domains=('any', 'nonzero'),
                        signed=True, regimes=('small', 'wide'))
    c['fdim'] = Fn('libdevice.fdim({x}, {y})', F32_64, 'fdim', regimes=('small', 'wide'))
    c['nextafter'] = Fn('libdevice.nextafter({x}, {y})', F32_64, 'nextafter', regimes=('small', 'wide'))
    c['ldexp'] = Fn('libdevice.ldexp({x}, {y})', F32_64, 'ldexp', types=('$', 'i32'), domains=('any', 'exp'),
                    regimes=('small', 'wide'))
    c['scalbn'] = Fn('libdevice.scalbn({x}, {y})', F32_64, 'ldexp', types=('$', 'i32'), domains=('any', 'exp'),
                     regimes=('small', 'wide'))
    c['ilogb'] = Fn('libdevice.ilogb({x})', F32_64, 'ilogb', out='i32', regimes=('small', 'wide'))
    c['logb'] = Fn('libdevice.logb({x})', F32_64, 'logb', regimes=('small', 'wide'))
    c['signbit'] = Fn('(libdevice.signbit({x}) != 0).to(tl.int32)', F32_64, 'signbit', out='i32',
                      regimes=('specials', 'wide'))
    c['isnan'] = Fn('libdevice.isnan({x}).to(tl.int32)', F32_64, 'isnan', out='i32', regimes=('specials',))
    c['isinf'] = Fn('libdevice.isinf({x}).to(tl.int32)', F32_64, 'isinf', out='i32', regimes=('specials',))
    c['finitef'] = Fn('(libdevice.finitef({x}) != 0).to(tl.int32)', ('f32',), 'isfinite', out='i32',
                      regimes=('specials',))
    c['isfinited'] = Fn('(libdevice.isfinited({x}) != 0).to(tl.int32)', ('f64',), 'isfinite', out='i32',
                        regimes=('specials',))
    c['saturatef'] = Fn('libdevice.saturatef({x})', ('f32',), 'saturate', regimes=('small', 'wide'))
    # libdevice integer and bit functions
    c['popc'] = Fn('libdevice.popc({x})', ('i32', 'i64'), 'popc', out='i32')
    c['clz'] = Fn('libdevice.clz({x})', ('i32', 'i64'), 'clz', out='i32')
    c['ffs'] = Fn('libdevice.ffs({x})', ('i32', 'i64'), 'ffs', out='i32')
    c['brev'] = Fn('libdevice.brev({x})', ('i32', 'i64'), 'brev')
    c['byte_perm'] = Fn('libdevice.byte_perm({x}, {y}, {z})', ('i32',), 'byte_perm',
                        domains=('any', 'any', 'selector'), regimes=('bits',))
    c['mulhi'] = Fn('libdevice.mulhi({x}, {y})', ('i32', 'u32', 'i64', 'u64'), 'mulhi', regimes=('bits', 'edges'))
    c['mul24'] = Fn('libdevice.mul24({x}, {y})', ('i32', 'u32'), 'mul24', regimes=('bits', 'small'))
    c['hadd'] = Fn('libdevice.hadd({x}, {y})', ('i32', 'u32'), 'hadd', regimes=('bits', 'edges'))
    c['rhadd'] = Fn('libdevice.rhadd({x}, {y})', ('i32', 'u32'), 'rhadd', regimes=('bits', 'edges'))
    c['sad'] = Fn('libdevice.sad({x}, {y}, {z})', ('i32', 'u32'), 'sad', types=('$', '$', 'u32'),
                  regimes=('small',))
    c['float_as_int'] = Fn('libdevice.float_as_int({x})', ('f32',), 'bitcast', out='i32',
                           regimes=('wide', 'specials'))
    c['int_as_float'] = Fn('libdevice.int_as_float({x})', ('i32',), 'bitcast', out='f32', regimes=('bits',))
    c['double_as_longlong'] = Fn('libdevice.double_as_longlong({x})', ('f64',), 'bitcast', out='i64',
                                 regimes=('wide', 'specials'))
    c['longlong_as_double'] = Fn('libdevice.longlong_as_double({x})', ('i64',), 'bitcast', out='f64',
                                 regimes=('bits',))
    c['double2hiint'] = Fn('libdevice.double2hiint({x})', ('f64',), 'hiint', out='i32', regimes=('wide', 'specials'))
    c['double2loint'] = Fn('libdevice.double2loint({x})', ('f64',), 'loint', out='i32', regimes=('wide',))
    c['hiloint2double'] = Fn('libdevice.hiloint2double({x}, {y})', ('i32',), 'hilo', out='f64', regimes=('bits',))
    # libdevice approximations
    for name, domain in (('exp', (-8, 8)), ('exp2', (-8, 8)), ('exp10', (-4, 4)), ('expm1', (-4, 4)),
                         ('log', (0.01, 100)), ('log2', (0.01, 100)), ('log10', (0.01, 100)), ('log1p', (-0.5, 50)),
                         ('sin', (-6, 6)), ('cos', (-6, 6)), ('tan', (-1.4, 1.4)), ('sinh', (-4, 4)),
                         ('cosh', (-4, 4)), ('tanh', (-4, 4)), ('asin', (-1, 1)), ('acos', (-1, 1)),
                         ('atan', (-8, 8)), ('asinh', (-8, 8)), ('acosh', (1, 8)), ('atanh', (-0.9, 0.9)),
                         ('erf', (-3, 3)), ('erfc', (-3, 3)), ('cbrt', (-8, 8)), ('sinpi', (-2, 2)),
                         ('cospi', (-2, 2)), ('tgamma', (0.5, 6)), ('lgamma', (0.5, 6))):
        c[f'ld_{name}'] = approximation(name, F32_64, name, domain, 16)
    c['atan2'] = Fn('libdevice.atan2({x}, {y})', F32_64, 'atan2', regimes=('range:-4:4',), ulps=16)
    c['hypot'] = Fn('libdevice.hypot({x}, {y})', F32_64, 'hypot', regimes=('range:-8:8',), ulps=16)
    c['pow'] = Fn('libdevice.pow({x}, {y})', F32_64, 'pow', regimes=('range:0.5:3',), ulps=32)
    for name, sem, domain in (('fast_expf', 'exp', (-4, 4)), ('fast_logf', 'log', (0.1, 10)),
                              ('fast_sinf', 'sin', (-3, 3)), ('fast_cosf', 'cos', (-3, 3)),
                              ('fast_log2f', 'log2', (0.1, 10)), ('fast_exp10f', 'exp10', (-2, 2))):
        c[name] = approximation(name, ('f32',), sem, domain, 4096)
    c['fast_dividef'] = Fn('libdevice.fast_dividef({x}, {y})', ('f32',), 'div_approx', regimes=('range:0.5:8',),
                           ulps=8)
    # random numbers (Philox 4x32, exact reference)
    offsets = ('i32', 'u32', 'i64', 'u64')
    for name, seed, rounds in (('randint', 12345, 10), ('randint_seed64', 0x9876543210, 10),
                               ('randint_r7', 3000000000, 7)):
        c[name] = Fn(f'tl.randint({seed}, {{x}}, n_rounds={rounds})', offsets, 'philox', f'{seed}:{rounds}:0',
                     out='u32', regimes=('small', 'bits', 'edges'))
    for k in range(4):
        c[f'randint4x_{k}'] = Fn(f'tl.randint4x(777, {{x}})[{k}]', offsets, 'philox', f'777:10:{k}', out='u32',
                                 regimes=('small', 'bits'))
    c['rand'] = Fn('tl.rand(4242, {x})', offsets, 'rand', '4242:10:0', out='f32', regimes=('small', 'bits'))
    c['rand4x_3'] = Fn('tl.rand4x(99, {x})[3]', offsets, 'rand', '99:10:3', out='f32', regimes=('small', 'bits'))
    # inline PTX: rounding-mode arithmetic, packed lanes, conversions, two outputs
    asm = 'tl.inline_asm_elementwise('
    for name, text, constraints, dtypes, sem, mode, extra in (
            ('asm_add_rz', 'add.rz.f32 $0, $1, $2;', '=f,f,f', ('f32',), 'add', 'rz', {}),
            ('asm_div_rn', 'div.rn.f32 $0, $1, $2;', '=f,f,f', ('f32',), 'div', 'rn', {'domains': ('any', 'nonzero')}),
            ('asm_sqrt_rp', 'sqrt.rp.f32 $0, $1;', '=f,f', ('f32',), 'sqrt', 'ru', {'domains': ('nonneg',)}),
            ('asm_fma_rm', 'fma.rm.f64 $0, $1, $2, $3;', '=d,d,d,d', ('f64',), 'fma', 'rd', {}),
            ('asm_mul_hi', 'mul.hi.s32 $0, $1, $2;', '=r,r,r', ('i32',), 'mulhi', 'rn', {'regimes': ('bits',)}),
            ('asm_mad_lo', 'mad.lo.s64 $0, $1, $2, $3;', '=l,l,l,l', ('i64',), 'mad', 'rn', {'regimes': ('bits',)}),
            ('asm_brev', 'brev.b32 $0, $1;', '=r,r', ('i32',), 'brev', 'rn', {'regimes': ('bits',)})):
        c[name] = Fn(f'{asm}"{text}", "{constraints}", [{", ".join("{" + v + "}" for v in "xyz"[:constraints.count(",")])}], '
                     f'dtype={{tt}}, is_pure=True, pack=1)', dtypes, sem, mode, **extra)
    for name, text, constraints, dtypes, sem, pack, extra in (
            ('asm_f16x2_add', 'add.rn.f16x2 $0, $1, $2;', '=r,r,r', ('f16',), 'add', 2, {}),
            ('asm_f16x2_fma', 'fma.rn.f16x2 $0, $1, $2, $3;', '=r,r,r,r', ('f16',), 'fma', 2, {}),
            ('asm_bf16x2_fma', 'fma.rn.bf16x2 $0, $1, $2, $3;', '=r,r,r,r', ('bf16',), 'fma', 2, {}),
            ('asm_b8x4_and', 'and.b32 $0, $1, $2;', '=r,r,r', ('i8', 'u8'), 'and', 4, {'regimes': ('bits',)}),
            ('asm_b16x2_xor', 'xor.b32 $0, $1, $2;', '=r,r,r', ('i16', 'u16'), 'xor', 2, {'regimes': ('bits',)})):
        operands = ', '.join('{' + v + '}' for v in 'xyz'[:constraints.count(',')])
        c[name] = Fn(f'{asm}"{text}", "{constraints}", [{operands}], dtype={{tt}}, is_pure=True, pack={pack})',
                     dtypes, sem, **extra)
    for name, text, constraints, src, dst, mode in (
            ('asm_cvt_rni', 'cvt.rni.s32.f32 $0, $1;', '=r,f', 'f32', 'i32', 'rn'),
            ('asm_cvt_rzi', 'cvt.rzi.s64.f64 $0, $1;', '=l,d', 'f64', 'i64', 'rz'),
            ('asm_cvt_f16', 'cvt.rn.f16.f32 $0, $1;', '=h,f', 'f32', 'f16', 'rn')):
        c[name] = Fn(f'{asm}"{text}", "{constraints}", [{{x}}], dtype={TRITON_TYPE[dst]}, is_pure=True, pack=1)',
                     (src,), 'convert', mode, out=dst, regimes=(f'ties:{dst}', 'small'))
    c['asm_two_out'] = Fn(f'{asm}"{{{{ mul.lo.s32 $0, $2, $3; mul.hi.s32 $1, $2, $3; }}}}", "=r,=r,r,r", [{{x}}, {{y}}], '
                          'dtype=(tl.int32, tl.int32), is_pure=True, pack=1)[1]', ('i32',), 'mulhi',
                          regimes=('bits',))
    # map_elementwise over a scalar function with control flow
    c['map_pick'] = Fn('tl.map_elementwise(_slice_pick, {x}, {y})', ('f32', 'f16', 'i32', 'i64', 'f64'), 'pick',
                       regimes=('small', 'wide', 'bits'), helper=MAP_PICK)
    return c


MAP_PICK = '''@triton.jit
def _slice_pick(a, b):
    if a > b:
        return a - b
    else:
        return b * 2'''


def tilelang_catalog():
    c = {}
    for name, symbol, sem in (('add', '+', 'add'), ('sub', '-', 'sub'), ('mul', '*', 'mul')):
        c[name] = Fn(f'({{x}} {symbol} {{y}})', FLOAT + INTEGER, sem, const=3)
    c['div'] = Fn('({x} / {y})', FLOAT, 'div', domains=('any', 'nonzero'), const=0.75)
    for op, sem, arity, extra in (('add', 'add', 2, {}), ('sub', 'sub', 2, {}), ('mul', 'mul', 2, {}),
                                  ('fdiv', 'div', 2, {'domains': ('any', 'nonzero')}), ('fmaf', 'fma', 3, {}),
                                  ('fsqrt', 'sqrt', 1, {'domains': ('nonneg',)}),
                                  ('frcp', 'rcp', 1, {'domains': ('nonzero',)})):
        operands = ', '.join('{' + v + '}' for v in 'xyz'[:arity])
        for mode in ('rn', 'rz', 'rd', 'ru'):
            dtypes = F32_64 if mode != 'rn' else FLOAT
            c[f'ieee_{op}_{mode}'] = Fn(f'T.ieee_{op}({operands}, "{mode}")', dtypes, sem, mode, **extra)
    c['ieee_frsqrt'] = Fn('T.ieee_frsqrt({x})', ('f32',), 'rsqrt', domains=('pos',))
    c['sqrt'] = Fn('T.sqrt({x})', F32_64, 'sqrt', domains=('nonneg',))
    c['sqrt_half'] = Fn('T.sqrt({x})', ('f16', 'bf16'), 'sqrt', domains=('nonneg',), ulps=1)
    c['rsqrt'] = Fn('T.rsqrt({x})', FLOAT, 'rsqrt_approx', domains=('pos',), ulps=4)
    for name in ('exp', 'exp2', 'log', 'log2', 'sin', 'cos', 'tanh', 'erf', 'sigmoid'):
        domain = (1 / 64, 64) if name.startswith('log') else (-4, 4)
        c[name] = approximation(name, FLOAT, name, domain, 16, template=f'T.{name}({{x}})')
    # half-precision variants of these lack CUDA intrinsic rules (one
    # representative half type keeps that class reachable)
    HALF = ('f16', 'f32', 'f64')
    c['pow'] = Fn('T.pow({x}, {y})', FLOAT, 'pow', regimes=('range:0.5:3',), ulps=32)
    c['hypot'] = Fn('T.hypot({x}, {y})', HALF, 'hypot', regimes=('range:-8:8',), ulps=16)
    for name, sem in (('round', 'rint'), ('nearbyint', 'rint'), ('trunc', 'trunc'), ('floor', 'floor'),
                      ('ceil', 'ceil')):
        c[name] = Fn(f'T.{name}({{x}})', FLOAT, sem, regimes=('ties:i32', 'wide', 'specials'), signed=True)
    c['fabs'] = Fn('T.fabs({x})', FLOAT, 'abs', signed=True)
    c['abs'] = Fn('T.abs({x})', FLOAT + SIGNED, 'abs', regimes=('small', 'wide', 'specials'), signed=True)
    c['neg'] = Fn('(-{x})', FLOAT + SIGNED, 'neg', regimes=('small', 'wide', 'specials'), signed=True)
    c['copysign'] = Fn('T.copysign({x}, {y})', HALF, 'copysign', signed=True)
    c['fmod'] = Fn('T.fmod({x}, {y})', FLOAT, 'fmod', domains=('any', 'nonzero'), signed=True,
                   regimes=('small', 'wide'))
    c['nextafter'] = Fn('T.nextafter({x}, {y})', HALF, 'nextafter', regimes=('small', 'wide'))
    c['ldexp'] = Fn('T.ldexp({x}, {y})', HALF, 'ldexp', types=('$', 'i32'), domains=('any', 'exp'))
    for name in ('isnan', 'isinf', 'isfinite'):  # bfloat16 is rejected with a clear message
        c[name] = Fn(f'T.cast(T.{name}({{x}}), "int32")', ('f16', 'f32', 'f64'), name, out='i32',
                     regimes=('specials',))
    c['clamp'] = Fn('T.clamp({x}, {y}, {z})', FLOAT + INTEGER, 'clamp', regimes=('small', 'wide', 'bits'))
    c['max'] = Fn('T.max({x}, {y})', FLOAT + INTEGER, 'max', regimes=('small', 'wide', 'bits', 'edges'), const=3)
    c['min'] = Fn('T.min({x}, {y})', FLOAT + INTEGER, 'min', regimes=('small', 'wide', 'bits', 'edges'), const=3)
    c['clz'] = Fn('T.cast(T.clz({x}), "int32")', ('i32', 'i64', 'u32', 'u64'), 'clz', out='i32')
    c['popcount'] = Fn('T.cast(T.popcount({x}), "int32")', ('i32', 'i64', 'u32', 'u64', 'u16', 'u8'), 'popc',
                       out='i32')
    c['not'] = Fn('T.bitwise_not({x})', INTEGER, 'not')
    for name in ('and', 'or', 'xor'):
        c[name] = Fn(f'T.bitwise_{name}({{x}}, {{y}})', INTEGER, name, const=3)
    for name, fn in (('shl', 'shift_left'), ('shr', 'shift_right')):
        for dt in INTEGER:
            c[f'{name}_{dt}'] = Fn(f'T.{fn}({{x}}, {{y}})', (dt,), name, domains=('any', f'shift:{dt}'), const=3)
    for name, sem in (('truncdiv', 'idiv'), ('truncmod', 'imod'), ('floordiv', 'floordiv'),
                      ('floormod', 'floormod')):
        c[name] = Fn(f'T.{name}({{x}}, {{y}})', INTEGER, sem, domains=('any', 'nonzero'), const=3,
                     regimes=('small', 'bits'))
    c['reinterpret'] = Fn('T.reinterpret({x}, "{twin}")', ('f16', 'bf16', 'f32', 'f64', 'i16', 'u16', 'i32', 'u32',
                                                          'i64', 'u64'),
                          'bitcast', out='twin', regimes=('wide', 'specials', 'bits', 'edges'), signed=True)
    for name, sem in (('add2', 'add'), ('sub2', 'sub'), ('mul2', 'mul'), ('max2', 'max'), ('min2', 'min'),
                      ('fma2', 'fma'), ('abs2', 'abs')):
        operands = {'fma2': '{x}, {y}, {z}', 'abs2': '{x}'}.get(name, '{x}, {y}')
        c[name] = Fn(f'T.{name}({operands})', ('f16', 'bf16', 'f32'), sem, packed=True,
                     regimes=('small', 'wide'), signed=name == 'abs2')
    return c


CATALOGS = {'triton': replace_removed_libdevice(triton_catalog(), _installed_libdevice()),
            'tilelang': tilelang_catalog()}


# ---- cuTile -------------------------------------------------------------------
# The mode knob of a cuTile call and the keyword it adds ('default' adds none).
RMODES = ('default', 'rtne', 'rtz', 'rtm', 'rtp', 'full', 'approx', 'nan')
RM_TEXT = {'default': '', 'rtne': ', rounding_mode=ct.RoundingMode.RN', 'rtz': ', rounding_mode=ct.RoundingMode.RZ',
           'rtm': ', rounding_mode=ct.RoundingMode.RM', 'rtp': ', rounding_mode=ct.RoundingMode.RP',
           'full': ', rounding_mode=ct.RoundingMode.FULL', 'approx': ', rounding_mode=ct.RoundingMode.APPROX',
           'nan': ', propagate_nan=True'}
# The rounding-mode name _slice_meval takes for each directed mode.
RM_MODE = {'default': 'rn', 'rtne': 'rn', 'rtz': 'rz', 'rtm': 'rd', 'rtp': 'ru'}
EXACT_MODES = ('default', 'rtne', 'rtz', 'rtm', 'rtp')
CUTILE_ARCH = {'native': 0, 'sm80': 80, 'sm90': 90, 'sm100': 100, 'sm120': 120}
CUTILE_REGIMES = ('small', 'wide', 'specials', 'ties', 'bits', 'edges', 'range', 'tiny')
CUTILE_LATENCY = (0, 1, 5, 10)
# Half-width of the operand range holding the subnormals and the smallest normals of each type.
TINY = {'f16': 2.0 ** -12, 'bf16': 4 * 2.0 ** -126, 'f32': 4 * 2.0 ** -126, 'f64': 4 * 2.0 ** -1022}
# Significand bits of the float types, for deciding whether an integer converts exactly.
PRECISION = {'f16': 11, 'bf16': 8, 'f32': 24, 'f64': 53}
# The same-width types ct.bitcast reinterprets a type as; the `twin` knob picks one.
TWINS = {'f16': ('i16', 'u16', 'bf16'), 'bf16': ('i16', 'u16', 'f16'), 'f32': ('i32', 'u32'), 'f64': ('i64', 'u64'),
         'i8': ('u8', 'f8e4', 'f8e5'), 'u8': ('i8', 'f8e4', 'f8e5'), 'i16': ('f16', 'u16', 'bf16'),
         'u16': ('bf16', 'i16', 'f16'), 'i32': ('f32', 'u32'), 'u32': ('f32', 'i32'), 'i64': ('f64', 'u64'),
         'u64': ('f64', 'i64'), 'f8e4': ('i8', 'u8', 'f8e5'), 'f8e5': ('u8', 'i8', 'f8e4')}
FP8 = ('f8e4', 'f8e5')


def cutile_dtype(dt):
    return DTYPES[dt].cutile


class CFn(Fn):
    """A cuTile catalog entry. template: the call; alt: the same operation spelled the other way
    (operator or function; used when the call adds no keyword); rmodes: the values of the mode knob
    the call takes (rounding_mode=, or propagate_nan=); fkw: it takes flush_to_zero (float32 only);
    safe: operand 1 is an integer divisor, replaced by 1 on the lanes past the array; sems and
    ulps_by: the semantics and the tolerance when the mode is not an exact one; regimes may be a
    dict by kind ('float', 'int'); promote: the operands may differ in type (the `ydt` knob) and the
    call promotes them to a common one."""

    def __init__(self, template, dtypes, sem, rmodes=('default',), fkw=False, safe=False, sems=None, ulps_by=None,
                 regimes=None, promote=False, alt=None, **kw):
        regime_map = regimes if isinstance(regimes, dict) else None
        super().__init__(template, dtypes, sem, regimes=None if regime_map else regimes, **kw)
        self.rmodes, self.fkw, self.safe, self.promote, self.alt = tuple(rmodes), fkw, safe, promote, alt
        self.sems, self.ulps_by, self.regime_map = sems or {}, ulps_by or {}, regime_map

    def allowed_regimes(self, dt):
        if self.regime_map is not None:
            return self.regime_map['float' if is_float(dt) else 'int']
        return super().allowed_regimes(dt)


def promoted(a, b, force_float=False):
    """The common type cuTile promotes operands of types a and b to (cuda.tile 1.7.0's promotion
    table), or None where it refuses (signed with unsigned integers, float16 with bfloat16). Division
    promotes integers to float32."""
    floats = ('f16', 'bf16', 'f32', 'f64')
    if a == b:
        result = a
    elif a in floats and b in floats:
        if {a, b} == {'f16', 'bf16'}:
            return None
        result = 'f64' if 'f64' in (a, b) else 'f32'
    elif a in floats or b in floats:
        result = a if a in floats else b
    elif a[0] != b[0]:
        return None
    else:
        result = a if int(a[1:]) >= int(b[1:]) else b
    return result if result in floats or not force_float else 'f32'


def exact_conversion(src, dst):
    """Does an implicit conversion from src to the common type dst keep every value? An integer
    reaches a float exactly when its magnitude bits fit the significand."""
    if src == dst or dst[0] not in 'fb' or src[0] in 'fb':
        return True
    return int(src[1:]) - (1 if src[0] == 'i' else 0) <= PRECISION[dst]


def cutile_catalog():
    c = {}
    arithmetic = ('small', 'wide', 'specials', 'tiny')
    no_error = {mode: 0 for mode in EXACT_MODES}
    for name, call, sem, symbol, const in (('add', 'ct.add', 'add', '+', 3), ('sub', 'ct.sub', 'sub', '-', 3),
                                           ('mul', 'ct.mul', 'mul', '*', 0.75)):
        c[name] = CFn(f'{call}({{x}}, {{y}}{{rm}}{{ftz}})', FLOAT, sem, rmodes=EXACT_MODES, fkw=True,
                      regimes=arithmetic, const=const, alt=f'{{x}} {symbol} {{y}}')
    # division, square root: exact in the five rounding modes; FULL and APPROX are float32 approximations
    # (their operands avoid zero, infinity, NaN, subnormals and the range edges, which they treat
    # their own way)
    c['div'] = CFn('ct.truediv({x}, {y}{rm}{ftz})', FLOAT, 'div', rmodes=EXACT_MODES + ('full', 'approx'), fkw=True,
                   domains=('any', 'nonzero'), regimes=arithmetic, const=0.75, ulps=4, ulps_by=no_error,
                   sems={'full': 'div_approx', 'approx': 'div_approx'}, alt='{x} / {y}')
    c['sqrt'] = CFn('ct.sqrt({x}{rm}{ftz})', FLOAT, 'sqrt', rmodes=EXACT_MODES + ('approx',), fkw=True,
                    domains=('nonneg',), regimes=arithmetic, ulps=8, ulps_by=no_error, sems={'approx': 'sqrt_approx'})
    c['rsqrt'] = CFn('ct.rsqrt({x}{ftz})', FLOAT, 'rsqrt_approx', fkw=True, domains=('pos',), regimes=('small', 'wide'),
                     ulps=8)
    c['exp'] = CFn('ct.exp({x}{rm})', FLOAT, 'exp', rmodes=('default', 'full', 'approx'), regimes=('range:-8:8',),
                   ulps=16, ulps_by={'approx': 256})
    c['exp2'] = CFn('ct.exp2({x}{ftz})', FLOAT, 'exp2', fkw=True, regimes=('range:-8:8',), ulps=16)
    # tanh.approx.f32 has a relative error of 2**-11: a few thousand units in the last place
    c['tanh'] = CFn('ct.tanh({x}{rm})', FLOAT, 'tanh', rmodes=('default', 'full', 'approx'), regimes=('range:-4:4',),
                    ulps=16, ulps_by={'approx': 16384})
    for name, domain in (('log', (1 / 64, 64)), ('log2', (1 / 64, 64)), ('sin', (-6, 6)), ('cos', (-6, 6)),
                         ('tan', (-1.4, 1.4)), ('sinh', (-4, 4)), ('cosh', (-4, 4))):
        c[name] = CFn(f'ct.{name}({{x}})', FLOAT, name, regimes=(f'range:{domain[0]}:{domain[1]}',), ulps=16)
    c['pow'] = CFn('ct.pow({x}, {y})', FLOAT, 'pow', regimes=('range:0.5:3',), ulps=32, alt='{x} ** {y}')
    # a float to the power of an integer tile is another operation in the compiler (powi)
    for bits in (8, 16, 32):
        c[f'powi_{bits}'] = CFn('ct.pow({x}, {y})', FLOAT, 'pow', types=('$', f'i{bits}'), domains=('any', 'exp'),
                                regimes=('range:0.5:3',), ulps=32, alt='{x} ** {y}')
    # Integer powers pass the front end and fail in code generation ("Missing binary arithmetic
    # implementation for pow, int", cuda.tile 1.7.0): a finding, kept reachable. The reference wraps.
    c['ipow'] = CFn('ct.pow({x}, {y})', INTEGER, 'ipow', domains=('any', 'shift:i8'), regimes=('small',),
                    alt='{x} ** {y}')
    c['atan2'] = CFn('ct.atan2({x}, {y})', FLOAT, 'atan2', regimes=('range:-4:4',), ulps=16)
    rounding_regimes = ('ties:i32', 'wide', 'specials')
    c['floor'] = CFn('ct.floor({x})', FLOAT, 'floor', regimes=rounding_regimes, signed=True)
    c['ceil'] = CFn('ct.ceil({x})', FLOAT, 'ceil', regimes=rounding_regimes, signed=True)
    c['abs'] = CFn('ct.abs({x})', FLOAT + SIGNED, 'cabs', signed=True, alt='abs({x})')
    c['neg'] = CFn('-{x}', FLOAT + INTEGER, 'neg', signed=True, alt='ct.negative({x})')
    for name, sem in (('maximum', 'fmax'), ('minimum', 'fmin')):
        c[name] = CFn(f'ct.{name}({{x}}, {{y}}{{rm}}{{ftz}})', FLOAT + INTEGER, sem, rmodes=('default', 'nan'), fkw=True,
                      sems={'nan': 'p' + sem[1:]},
                      regimes={'float': ('small', 'wide', 'specials', 'tiny'), 'int': ('small', 'bits', 'edges')},
                      const=3, alt='{kind}({{x}}, {{y}})'.format(kind=name[:3]))
    # floor division and modulo of floats: the quotient is rounded to nearest, then floored (modulo: the
    # C remainder, shifted by the divisor when its sign differs). The operands are quarters, whose
    # quotient never lies within rounding of an integer unless it is one, so every plausible
    # implementation agrees.
    c['floordiv_f'] = CFn('{x} // {y}', FLOAT, 'floordiv_f', domains=('any', 'nonzero'), regimes=('small',), const=0.75,
                          alt='ct.floordiv({x}, {y})')
    c['mod_f'] = CFn('{x} % {y}', FLOAT, 'pymod_f', domains=('any', 'nonzero'), regimes=('small',), const=0.75,
                     alt='ct.mod({x}, {y})')
    # A product rounded toward zero and a sum in another mode cannot be fused; a product and a sum in one
    # mode are fused by the compiler into one multiply-add, which changes nothing when the product is
    # exact (quarters).
    c['madd_mixed'] = CFn('ct.add(ct.mul({x}, {y}, rounding_mode=ct.RoundingMode.RZ), {z}{rm})', FLOAT, 'madd_rz',
                          rmodes=('default', 'rtne', 'rtm', 'rtp'), regimes=('small', 'wide'))
    c['fma_exact'] = CFn('ct.add(ct.mul({x}, {y}{rm}), {z}{rm})', F32_64, 'fma', rmodes=EXACT_MODES, regimes=('small',))
    c['fms_exact'] = CFn('ct.sub(ct.mul({x}, {y}{rm}), {z}{rm})', F32_64, 'fms', rmodes=EXACT_MODES, regimes=('small',))
    c['isnan'] = CFn('ct.isnan({x})', FLOAT, 'isnan', out='i8', regimes=('specials',))
    for name, symbol, function in (('eq', '==', 'equal'), ('ne', '!=', 'not_equal'), ('lt', '<', 'less'),
                                   ('le', '<=', 'less_equal'), ('gt', '>', 'greater'), ('ge', '>=', 'greater_equal')):
        c[f'cmp_{name}'] = CFn(f'{{x}} {symbol} {{y}}', FLOAT + INTEGER, f'cmp_{name}', out='i8',
                               alt=f'ct.{function}({{x}}, {{y}})')
    c['where'] = CFn('ct.where({x} > {y}, {x}, {z})', FLOAT + INTEGER, 'select3')
    for name, symbol, function, sem in (('iadd', '+', 'add', 'add'), ('isub', '-', 'sub', 'sub'),
                                        ('imul', '*', 'mul', 'mul')):
        c[name] = CFn(f'{{x}} {symbol} {{y}}', INTEGER, sem, const=3, alt=f'ct.{function}({{x}}, {{y}})')
    # Wrapping integer arithmetic (cuda.tile main): no promotion, the result is taken modulo 2**bits of the
    # operands' type, and a loosely typed constant is converted modulo 2**bits as well (-1 becomes 255 for
    # uint8). The bits/edges regimes overflow on purpose.
    for name, function, sem in (('wadd', 'wrapping_add', 'add'), ('wsub', 'wrapping_sub', 'sub'),
                                ('wmul', 'wrapping_mul', 'mul')):
        c[name] = CFn(f'ct.{function}({{x}}, {{y}})', INTEGER, sem, const=3)
    # Unsigned floor division is a known tileiras defect (cuda_tile.divi with rounding negative_inf and the
    # unsigned flag fails verification, see the cast slice), so only signed operands divide here.
    c['ifloordiv'] = CFn('{x} // {y}', SIGNED, 'floordiv', domains=('any', 'nonzero'), safe=True, const=3,
                         alt='ct.floordiv({x}, {y})')
    c['imod'] = CFn('{x} % {y}', INTEGER, 'floormod', domains=('any', 'nonzero'), safe=True, const=3,
                    alt='ct.mod({x}, {y})')
    c['icdiv'] = CFn('ct.cdiv({x}, {y})', INTEGER, 'cdiv_ceil', domains=('any', 'nonzero'), safe=True, const=3)
    c['idivmod_q'] = CFn('ct.divmod({x}, {y})[0]', SIGNED, 'floordiv', domains=('any', 'nonzero'), safe=True, const=3,
                         alt='divmod({x}, {y})[0]')
    c['idivmod_r'] = CFn('ct.divmod({x}, {y})[1]', INTEGER, 'floormod', domains=('any', 'nonzero'), safe=True, const=3,
                         alt='divmod({x}, {y})[1]')
    for name, symbol, function in (('iand', '&', 'bitwise_and'), ('ior', '|', 'bitwise_or'), ('ixor', '^', 'bitwise_xor')):
        c[name] = CFn(f'{{x}} {symbol} {{y}}', INTEGER, name[1:], const=3, alt=f'ct.{function}({{x}}, {{y}})')
    c['inot'] = CFn('ct.bitwise_not({x})', INTEGER, 'not', alt='~{x}')
    c['ineg'] = CFn('ct.negative({x})', INTEGER, 'neg', alt='-{x}')
    c['iabs'] = CFn('abs({x})', SIGNED, 'cabs', alt='ct.abs({x})')
    for name, symbol, function in (('shl', '<<', 'bitwise_lshift'), ('shr', '>>', 'bitwise_rshift')):
        for dt in INTEGER:
            c[f'{name}_{dt}'] = CFn(f'{{x}} {symbol} {{y}}', (dt,), name, domains=('any', f'shift:{dt}'), const=3,
                                    alt=f'ct.{function}({{x}}, {{y}})')
    c['bitcast'] = CFn('ct.bitcast({x}, {twin})', FLOAT + INTEGER + FP8, 'bitcast', out='twin',
                       regimes=('wide', 'specials', 'bits', 'edges'), signed=True)
    # operands of two types: the call promotes both to a common type first
    mixed = FLOAT + INTEGER
    small = {'float': ('small', 'wide', 'specials'), 'int': ('small', 'bits', 'edges')}
    for name, symbol, function, sem in (('padd', '+', 'add', 'add'), ('psub', '-', 'sub', 'sub'),
                                        ('pmul', '*', 'mul', 'mul')):
        c[name] = CFn(f'{{x}} {symbol} {{y}}', mixed, sem, promote=True, regimes=small, alt=f'ct.{function}({{x}}, {{y}})')
    c['pdiv'] = CFn('ct.truediv({x}, {y})', mixed, 'div', promote=True, domains=('any', 'nonzero'), regimes=small,
                    alt='{x} / {y}')
    c['pmax'] = CFn('ct.maximum({x}, {y})', mixed, 'fmax', promote=True, regimes=small, alt='max({x}, {y})')
    c['plt'] = CFn('{x} < {y}', mixed, 'cmp_lt', out='i8', promote=True, regimes=small, alt='ct.less({x}, {y})')
    return c


CATALOGS['cutile'] = cutile_catalog()


def _slice_meval_ct(sem, mode, args, types, out, ftz=False, common=''):
    """_slice_meval with the semantics only cuTile's catalog needs: comparisons, a three-operand
    select, true ceiling division, float floor division and modulo as the front end builds them
    (the floor of the quotient rounded to nearest; the remainder of fmod shifted by the divisor when
    its sign differs), a multiply-add in one rounding or two, operands of two types (converted to the
    common type first, nearest even) and flush-to-zero of float32 operands and results (an element
    whose result lands in the subnormal range is not checked: whether it flushes before or after
    rounding is not specified)."""
    import math
    from fractions import Fraction
    if common:
        args = [a if (isinstance(a, float) and not math.isfinite(a)) or t == common else
                (_slice_fround(a, common) if common[0] in 'fb' else a) for a, t in zip(args, types)]
        types = [common] * len(args)
    if ftz:
        tiny = 2.0 ** -126
        args = [math.copysign(0.0, a) if isinstance(a, float) and a != 0 and abs(a) < tiny else a for a in args]
    x = args[0]
    y = args[1] if len(args) > 1 else None
    z = args[2] if len(args) > 2 else None
    integer = types[0][0] in 'iu'
    result = ()
    if sem.startswith('cmp_'):
        result = int({'eq': x == y, 'ne': x != y, 'lt': x < y, 'le': x <= y, 'gt': x > y, 'ge': x >= y}[sem[4:]])
    elif sem == 'select3':
        result = x if x > y else z
    elif sem == 'ipow':
        result = _slice_wrap(x ** y, out)
    elif sem in ('floordiv', 'floormod', 'cdiv_ceil') and integer:
        # the minimum divided by -1 overflows (undefined), a zero divisor is undefined
        if y == 0 or (y == -1 and x == _slice_int_range(types[0])[0]):
            result = None
        elif sem == 'cdiv_ceil':
            result = _slice_wrap(-((-x) // y), out)
        else:
            result = _slice_wrap(x // y if sem == 'floordiv' else x % y, out)
    elif sem == 'floordiv_f':
        if not (math.isfinite(x) and math.isfinite(y)) or y == 0:
            result = None
        else:
            q = _slice_meval('div', 'rn', [x, y], types, out)
            result = float(math.floor(q)) if math.isfinite(q) else q
    elif sem == 'pymod_f':
        if not (math.isfinite(x) and math.isfinite(y)) or y == 0:
            result = None
        else:
            result = _slice_meval('fmod', 'rn', [x, y], types, out)
            if result != 0 and (result < 0) != (y < 0):
                result = _slice_fround(Fraction(result) + Fraction(y), out)
    elif sem in ('fma', 'fms'):
        result = _slice_meval('fma', mode, [x, y, z if sem == 'fma' else -z], types, out)
    elif sem == 'madd_rz':
        product = _slice_meval('mul', 'rz', [x, y], types, out)
        result = _slice_meval('add', mode, [product, z], types, out)
    if result == ():
        result = _slice_meval(sem, mode, args, types, out)
    if ftz and isinstance(result, float) and result != 0 and abs(result) < 2.0 ** -126 * (1 + 2.0 ** -22):
        return None
    return result


CUTILE_MATH_SOURCES = inspect.getsource(_slice_meval_ct)


# Constant operands of the clamp entries (lower bound, upper bound).
CLAMP = {'float': (-1.5, 2.25), 'int': (-3, 5), 'uint': (1, 5)}


def clamp_bounds(dt):
    return CLAMP['float' if is_float(dt) else 'uint' if dt[0] == 'u' else 'int']


class MathSlice(Slice):
    name = 'math'
    backends = ('triton', 'tilelang', 'cutile')
    CONFIGS = ('cfg_ftz',)
    SIMPLEST = {'yform': 'tensor', 'widen': 0, 'values': 'small', 'stage': 'global', 'rmode': 'default', 'ftz': 0,
                'blocks': 1, 'sched': 'direct', 'twin': 0, 'ydt': 'same', 'spell': 0, 'lat': 0, 'tma': 'auto'}

    def space(self, backend):
        catalog = CATALOGS[backend]
        dtypes = sorted({dt for fn in catalog.values() for dt in fn.dtypes})
        if backend == 'cutile':
            space = {'fn': tuple(sorted(catalog)), 'in_dt': tuple(dtypes), 'values': CUTILE_REGIMES,
                     'yform': ('tensor', 'const'), 'widen': (0, 1), 'shape': TRITON_SHAPES,
                     'tail': ('none', 'last', 'all'), 'pair': (0, 1), 'rmode': RMODES, 'ftz': (0, 1),
                     'blocks': (1, 2, 4), 'sched': ('direct', 'stride'), 'twin': (0, 1, 2),
                     'ydt': ('same',) + tuple(d for d in dtypes if d not in FP8), 'spell': (0, 1),
                     'lat': CUTILE_LATENCY, 'tma': ('auto', 'off'), 'opt': CUTILE_OPT_LEVELS,
                     'opt2': CUTILE_OPT_LEVELS}
            space.update(self.config_space(backend))
            return space
        shapes = TRITON_SHAPES if backend == 'triton' else TILELANG_SHAPES
        space = {'fn': tuple(sorted(catalog)), 'in_dt': tuple(dtypes),
                 'values': ('small', 'wide', 'specials', 'ties', 'bits', 'edges', 'range'),
                 'yform': ('tensor', 'const'), 'widen': (0, 1), 'shape': shapes, 'tail': ('none', 'last', 'all'),
                 'pair': (0, 1)}
        if backend == 'triton':
            space.update(warps=(1, 2, 4, 8), warps2=(1, 2, 4, 8), dynamic=(0, 1))
        else:
            space.update(threads=(32, 64, 128, 256), threads2=(32, 64, 128, 256),
                         stage=('global', 'fragment', 'shared'))
        space.update(self.config_space(backend))
        return space

    def sample(self, rng, backend):
        params = super().sample(rng, backend)
        fn = CATALOGS[backend][params['fn']]
        params['in_dt'] = rng.choice(fn.dtypes)
        params['values'] = rng.choice(fn.allowed_regimes(params['in_dt'])).split(':')[0]
        if backend == 'cutile':
            # the entries with a rounding mode or flush_to_zero are few: draw them more often, with
            # the modes they take and float32, where the approximations and flush_to_zero apply
            moded = sorted(name for name, entry in CATALOGS[backend].items() if len(entry.rmodes) > 1 or entry.fkw)
            if fn.rmodes == ('default',) and not fn.fkw and rng.random() < 0.3:
                params['fn'] = rng.choice(moded)
                fn = CATALOGS[backend][params['fn']]
                params['in_dt'] = rng.choice(fn.dtypes)
                params['values'] = rng.choice(fn.allowed_regimes(params['in_dt'])).split(':')[0]
            params['rmode'] = rng.choice(fn.rmodes)
            if 'f32' in fn.dtypes and (len(fn.rmodes) > 1 or fn.fkw) and rng.random() < 0.5:
                params['in_dt'] = 'f32'
                params['values'] = rng.choice(fn.allowed_regimes('f32')).split(':')[0]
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
        fn = CATALOGS[backend][params['fn']]
        if backend == 'triton' and params['cfg_target'] in HIP_TARGETS and not hip_supports(fn):
            # PTX inline assembly and CUDA-only libdevice functions have no
            # AMD lowering; such an entry goes to another CUDA architecture.
            params['cfg_target'] = 'sm90'
        if params['in_dt'] not in fn.dtypes:
            params['in_dt'] = fn.dtypes[0]
        dt = params['in_dt']
        regimes = fn.allowed_regimes(dt)
        names = [r.split(':')[0] for r in regimes]
        if params['values'] not in names:
            params['values'] = names[0]
        regime = regimes[names.index(params['values'])]
        if fn.arity < 2 or fn.const is None:
            params['yform'] = 'tensor'
        out = fn.out_type(dt)
        if out not in WIDE or fn.sem == 'bitcast' or fn.packed:
            params['widen'] = 0
        if fn.packed:
            # x2 vector views of a one-dimensional global tensor
            if len(parse_shape(params['shape'])) != 1:
                params['shape'] = '128'
            params['tail'], params['stage'] = 'none', 'global'
        shape = parse_shape(params['shape'])
        if backend == 'tilelang':
            size = math.prod(shape) // (2 if fn.packed else 1)
            for knob in ('threads', 'threads2'):
                if size % params[knob]:
                    params[knob] = max(t for t in (32, 64, 128, 256) if size % t == 0 or t == 32)
        if not params['pair']:
            params['warps2' if backend == 'triton' else 'threads2'] = params['warps' if backend == 'triton'
                                                                            else 'threads']
        store = WIDE[out] if params['widen'] else out
        return {'backend': backend, 'fn': fn, 'in_dt': dt, 'types': fn.operand_types(dt), 'out': out,
                'store': store, 'regime': regime, 'shape': shape, 'valid': valid_extents(shape, params['tail'])}

    def plan_data(self, params, plan):
        return {}

    # ---- harness ------------------------------------------------------------
    def operand_lists(self, params, plan):
        """Harness lines building the operand value lists a0, a1, a2."""
        fn, types = plan['fn'], plan['types']
        n = math.prod(plan['valid'])
        lines = []
        salt = zlib.crc32(params['fn'].encode()) % 7919
        for k, dt in enumerate(types):
            domain = fn.domains[k] if k < len(fn.domains) else 'any'
            regime = plan['regime'] if k == 0 or domain == 'any' or domain in ('nonzero', 'pos', 'nonneg') \
                else 'small'
            if fn.sem == 'clamp' and k > 0:
                lines.append(f'    a{k} = [{clamp_bounds(plan["in_dt"])[k - 1]!r}] * {n}')
                continue
            if dt != plan['in_dt'] and regime.startswith('ties'):
                regime = 'small'
            if plan.get('common') and not exact_conversion(dt, plan['common']):
                regime = 'small'  # an integer that rounds on the way to the common float type
            lines.append(f'    a{k} = _slice_mvalues({dt!r}, {n}, {regime!r}, {domain!r}, seed, {salt + k})')
            if k == 1 and params['yform'] == 'const':
                lines.append(f'    a1 = [{fn.const!r}] * {n}')
        return lines

    def expression(self, params, plan, names):
        fn = plan['fn']
        values = dict(zip('xyz', names))
        if fn.sem == 'clamp':
            lo, hi = clamp_bounds(plan['in_dt'])
            if params['yform'] == 'const' or plan['backend'] == 'tilelang':
                t = (TILELANG_TYPE if plan['backend'] == 'tilelang' else TRITON_TYPE)[plan['in_dt']]
                values['y'], values['z'] = ((f'T.cast({lo!r}, "{t}")', f'T.cast({hi!r}, "{t}")')
                                            if plan['backend'] == 'tilelang' else (repr(lo), repr(hi)))
        elif params['yform'] == 'const':
            values['y'] = repr(fn.const)
            if plan['backend'] == 'tilelang' and isinstance(fn.const, float):
                # a bare Python float promotes a half-precision operation to
                # float32; the typed constant keeps the operand type
                values['y'] = f'T.cast({fn.const!r}, "{TILELANG_TYPE[plan["types"][1]]}")'
        twin = TWIN.get(plan['in_dt'], '')
        types = TRITON_TYPE if plan['backend'] == 'triton' else TILELANG_TYPE
        return fn.template.format(twin=types.get(twin, ''), tt=types[plan['in_dt']], **values)

    def triton_kernel(self, params, plan):
        fn, types = plan['fn'], plan['types']
        shape, valid = plan['shape'], plan['valid']
        offs, mask, names = triton_offsets(shape, valid, params['dynamic'])
        args = ', '.join(f'n{i}' for i in range(len(shape)))
        body = [f'    offs = {offs}', f'    mask = {mask}']
        operands = []
        for k, dt in enumerate(types):
            other = '1.0' if is_float(dt) else '1'
            load = f'tl.load(A{k} + offs, mask=mask, other={other})'
            if dt in ('u16', 'u32', 'u64'):
                load += f'.to({TRITON_TYPE[dt]}, bitcast=True)'
            body.append(f'    a{k} = {load}')
            operands.append(f'a{k}')
        body.append(f'    r = {self.expression(params, plan, operands)}')
        # integer operations with a Python constant may promote (tl.maximum
        # of uint16 and 3 is 32-bit); the catalog declares the result type
        body.append(f'    r = r.to({TRITON_TYPE[plan["out"]]})')
        if plan['store'] != plan['out']:
            body.append(f'    r = r.to({TRITON_TYPE[plan["store"]]})')
        if plan['store'] in ('u16', 'u32', 'u64'):
            body.append(f'    r = r.to({TRITON_TYPE["i" + plan["store"][1:]]}, bitcast=True)')
        body.append('    tl.store(OUT + offs, r, mask=mask)')
        extents = ', '.join(str(v) for v in valid)
        inputs = ', '.join(f'A{k}' for k in range(3))
        helper = [fn.helper, ''] if fn.helper else []
        return '\n'.join(helper + ['@triton.jit', f'def kernel({inputs}, OUT, {args}):'] + body + [
            '', 'def launch(A, out, options):',
            f'    kernel[(1,)](*(A + [A[0]] * (3 - len(A))), out, {extents}, **options)'])

    def tilelang_kernel(self, params, plan):
        from .cast import tilelang_index, tilelang_launch
        fn, types = plan['fn'], plan['types']
        shape, valid = plan['shape'], plan['valid']
        out_t = TILELANG_TYPE[plan['store']]
        lines = []
        if fn.packed:
            vector = TILELANG_TYPE[plan['in_dt']] + 'x2'
            half = shape[0] // 2
            for k in range(len(types)):
                lines.append(f'v{k} = T.view(A{k}, ({half},), "{vector}")')
            lines.append(f'vo = T.view(O, ({half},), "{vector}")')
            expr = self.expression(params, plan, [f'v{k}[i]' for k in range(len(types))])
            lines += [f'for i in T.Parallel({half}):', f'    vo[i] = {expr}']
        else:
            idx = tilelang_index(len(shape))
            at = '[' + ', '.join(idx) + ']'
            origin = '[' + ', '.join('0' for _ in shape) + ']'
            guard = ' and '.join(f'{i} < {v}' for i, v in zip(idx, valid))
            stage = params['stage']
            if stage == 'global':
                names = [f'A{k}{at}' for k in range(len(types))]
            else:
                alloc = 'T.alloc_fragment' if stage == 'fragment' else 'T.alloc_shared'
                for k, dt in enumerate(types):
                    lines += [f's{k} = {alloc}({shape!r}, "{TILELANG_TYPE[dt]}")', f'T.copy(A{k}{origin}, s{k})']
                names = [f's{k}{at}' for k in range(len(types))]
            expr = self.expression(params, plan, names)
            if plan['store'] != plan['out']:
                expr = f'T.cast({expr}, "{out_t}")'
            loop = f'for {", ".join(idx)} in T.Parallel({", ".join(map(str, shape))}):'
            if stage == 'global':
                lines += [loop, f'    if {guard}:', f'        O{at} = {expr}']
            else:
                lines += [f'of = T.alloc_fragment({shape!r}, "{out_t}")', loop, f'    of{at} = {expr}',
                          f'T.copy(of, O{origin})']
        signature = ', '.join(f'A{k}: T.Tensor({valid!r}, "{TILELANG_TYPE[dt]}")' for k, dt in enumerate(types))
        signature += f', O: T.Tensor({valid!r}, "{out_t}")'
        text = tilelang_launch(signature, lines)
        return text.replace('def launch(X, Y, out, options):', 'def launch(A, out, options):').replace(
            '_KERNELS[key](X, Y, out)', '_KERNELS[key](*A, out)')

    # ---- cuTile -------------------------------------------------------------
    def legalize_cutile(self, params):
        """Repair a cuTile program: the types its target has, the knobs the call takes (a mode only
        where the entry and the type allow it, flush_to_zero for float32), the operand regime the mode
        keeps exact, a bitcast target, and a grid of blocks that each hold part of the array."""
        space = self.space('cutile')
        for knob, values in space.items():
            if params.get(knob) not in values:
                params[knob] = values[0]
        for knob in list(params):
            if knob not in space:
                del params[knob]
        fn = CATALOGS['cutile'][params['fn']]
        arch = CUTILE_ARCH[params['cfg_target']]

        def usable(dt):
            return dt not in FP8 or arch >= 90
        dtypes = [dt for dt in fn.dtypes if usable(dt)]
        if params['in_dt'] not in dtypes:
            params['in_dt'] = dtypes[0]
        dt = params['in_dt']
        # the call's mode: FULL and APPROX are float32 only, NaN propagation a float matter
        legal = [m for m in fn.rmodes if (m in ('full', 'approx') and dt == 'f32') or (m == 'nan' and is_float(dt))
                 or m in EXACT_MODES]
        if params['rmode'] not in legal:
            params['rmode'] = 'rtz' if params['rmode'] in ('rtm', 'rtp') and 'rtz' in legal else legal[0]
        if not (fn.fkw and dt == 'f32'):
            params['ftz'] = 0
        if not fn.alt or params['rmode'] != 'default' or params['ftz']:
            params['spell'] = 0  # the other spelling takes no keyword
        regimes = fn.allowed_regimes(dt)
        names = [r.split(':')[0] for r in regimes]
        if params['rmode'] in ('full', 'approx'):
            # the approximations flush subnormals and treat zero, infinity and NaN their own way
            kept = [i for i, n in enumerate(names) if n not in ('specials', 'tiny')]
            regimes, names = [regimes[i] for i in kept] or regimes, [names[i] for i in kept] or names
        if params['values'] not in names:
            params['values'] = names[0]
        regime = regimes[names.index(params['values'])]
        if regime == 'tiny':
            regime = f'range:{-TINY[dt]!r}:{TINY[dt]!r}'
        if fn.arity < 2 or fn.const is None:
            params['yform'] = 'tensor'
        types = fn.operand_types(dt)
        common = ''
        if fn.promote:
            # the second operand's type: any type the first promotes with (not with a constant)
            ydt = dt if params['ydt'] == 'same' else params['ydt']
            force = fn.template.startswith('ct.truediv')
            if params['yform'] == 'const' or promoted(dt, ydt, force) is None:
                ydt = dt
            params['ydt'] = 'same' if ydt == dt else ydt
            types = [dt, ydt]
            common = promoted(dt, ydt, force)
        else:
            params['ydt'] = 'same'
        if fn.sem == 'bitcast':
            options = [t for t in TWINS[dt] if usable(t)]
            params['twin'] = params['twin'] if params['twin'] < len(options) else 0
            out = options[params['twin']]
        else:
            params['twin'] = 0
            out = common if common and fn.out == '$' else fn.out_type(dt)
        if out not in WIDE or fn.sem == 'bitcast':
            params['widen'] = 0
        shape = parse_shape(params['shape'])
        valid = valid_extents(shape, params['tail'])
        # every block holds part of the array: a tile wholly outside it is undefined
        blocks = params['blocks']
        while blocks > 1 and (shape[0] % blocks or (blocks - 1) * (shape[0] // blocks) >= valid[0]):
            blocks //= 2
        params['blocks'] = blocks
        if not params['pair']:
            params['opt2'] = params['opt']
        legalize_cutile_configs(params)
        store = WIDE[out] if params['widen'] else out
        ulps = fn.ulps_by.get(params['rmode'], fn.ulps)
        if dt in ('f16', 'bf16'):
            ulps = min(ulps, 8)  # computed in float32, then rounded
        tile = (shape[0] // blocks,) + shape[1:]
        grid = blocks if params['sched'] == 'direct' else max(1, blocks // 2)
        return {'backend': 'cutile', 'fn': fn, 'in_dt': dt, 'types': types, 'common': common, 'out': out,
                'store': store, 'regime': regime, 'shape': shape, 'valid': valid, 'blocks': blocks, 'tile': tile,
                'grid': grid, 'sem': fn.sems.get(params['rmode'], fn.sem), 'mode': RM_MODE.get(params['rmode'], 'rn'),
                'ulps': ulps, 'ftz': bool(params['ftz'])}

    def cutile_expression(self, params, plan, names):
        fn = plan['fn']
        values = dict(zip('xyz', names))
        if params['yform'] == 'const':
            values['y'] = repr(fn.const)
        template = fn.alt if params['spell'] else fn.template
        return template.format(rm=RM_TEXT[params['rmode']], ftz=', flush_to_zero=True' if params['ftz'] else '',
                               twin=cutile_dtype(plan['out']), **values)

    def cutile_kernel(self, params, plan):
        """One tile per block (`ct.bid`, along the first axis) or a grid-stride loop over the tiles
        (`ct.num_tiles`, `ct.num_blocks`); operands load with zero padding and the program's hints, an
        integer divisor is replaced by 1 past the array so that no lane divides by zero."""
        fn, types = plan['fn'], plan['types']
        shape, valid, tile = plan['shape'], plan['valid'], plan['tile']
        index = '(t' + ', 0' * (len(shape) - 1) + (',)' if len(shape) == 1 else ')')
        hints = (f', latency={params["lat"]}' if params['lat'] else '') + (', allow_tma=False' if params['tma'] == 'off' else '')
        body = [f'a{k} = ct.load(A{k}, index={index}, shape={tile!r}, padding_mode=ct.PaddingMode.ZERO{hints})'
                for k in range(len(types))]
        terms = []
        for axis, extent in enumerate(valid):
            if extent < shape[axis]:
                offset = f't * {tile[0]} + ' if axis == 0 and plan['blocks'] > 1 else ''
                terms.append(f'({offset}{cutile_axis_index(tile, axis)} < {extent})')
        if fn.safe and terms and params['yform'] == 'tensor':
            body.append(f'a1 = ct.where({" & ".join(terms)}, a1, ct.full({tile!r}, 1, {cutile_dtype(types[1])}))')
        body.append(f'r = {self.cutile_expression(params, plan, [f"a{k}" for k in range(len(types))])}')
        body.append(f'r = ct.astype(r, {cutile_dtype(plan["out"])})')
        if plan['store'] != plan['out']:
            body.append(f'r = ct.astype(r, {cutile_dtype(plan["store"])})')
        body.append(f'ct.store(OUT, index={index}, tile=r{", allow_tma=False" if params["tma"] == "off" else ""})')
        if params['sched'] == 'direct':
            lines = ['    t = ct.bid(0)'] + ['    ' + line for line in body]
        else:
            lines = [f'    for t in range(ct.bid(0), ct.num_tiles(A0, 0, shape={tile!r}), ct.num_blocks(0)):'
                     ] + ['        ' + line for line in body]
        arrays = ', '.join(f'A{k}' for k in range(len(types)))
        return '\n'.join(['@ct.kernel', f'def kernel({arrays}, OUT):'] + lines + [
            '', '', 'def launch(A, out, options):',
            f'    _slice_cutile_launch(kernel, ({plan["grid"]}, 1, 1), (*A, out), options)'])

    def emit_cutile(self, params, plan, seed):
        fn = plan['fn']
        kernel = self.cutile_kernel(params, plan)
        valid = tuple(plan['valid'])
        n = math.prod(valid)
        arity = len(plan['types'])
        storage = list(plan['types'])  # cuTile takes torch's unsigned tensors as they are
        store = plan['store']
        if fn.sem == 'bitcast':
            reference = [f"    want = _slice_values_of(_slice_tensor(a0, {storage[0]!r}, 'cpu').view(torch.{TORCH_TYPE[plan['out']]}), "
                         f"{plan['out']!r})"]
        else:
            reference = [f"    want = [_slice_meval_ct({plan['sem']!r}, {plan['mode']!r}, [a[i] for a in args], "
                         f"{plan['types']!r}, {plan['out']!r}, {plan['ftz']!r}, {plan['common']!r}) for i in range({n})]"]
        if store != plan['out']:
            reference.append(f'    want = [None if w is None else (float(w) if {is_float(store)!r} else int(w)) '
                             f'for w in want]')
        label = f"slice=math fn={params['fn']} {plan['in_dt']}"
        lines = [
            'import sys', 'import torch', CUTILE_IMPORT, '', SOURCES, '', CUTILE_MATH_SOURCES, '', kernel, '',
            'def reference_case(seed):',
            '    """Operand values and the expected result values (CPU only)."""',
        ] + self.operand_lists(params, plan) + [
            f'    args = [{", ".join(f"a{k}" for k in range(arity))}]',
        ] + reference + [
            '    return args, want',
            '',
            'def main():',
            f'    seed = {seed!r}',
            f"    compile_only = _slice_target({params.get('cfg_target', 'native')!r}, 'cutile', 'none')",
            "    print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
            '    args, want = reference_case(seed)',
            f'    A = [_slice_tensor(a, s).view({valid!r}) for a, s in zip(args, {storage!r})]',
            f'    for label, options in {self.variants(params, "cutile")!r}:',
            '        previous = None',
            '        for run in range(2):',
            f'            storage = _slice_tensor([7] * {n + 2 * GUARD}, {store!r})',
            f'            out = storage[{GUARD}:{GUARD + n}].view({valid!r})',
            "            print(f'TILESMITH_STAGE=execute:{label}:{run}', file=sys.stderr, flush=True)",
            '            try:',
            '                launch(A, out, options)',
            '                torch.cuda.synchronize()',
            '            except Exception as exc:',
            '                _slice_reject(exc)',
            '                raise',
            '            if compile_only:',
            '                break',
            f'            guard = _slice_values_of(storage[:{GUARD}], {store!r}) + '
            f'_slice_values_of(storage[-{GUARD}:], {store!r})',
            '            if any(g != 7 for g in guard):',
            f"                raise RuntimeError(f'WRONG RESULT: output canary modified by {label} variant={{label}}')",
            '            if previous is not None and not torch.equal(_slice_bits(previous), _slice_bits(out)):',
            f"                raise RuntimeError(f'WRONG RESULT: repeat determinism of {label} variant={{label}}')",
            f'            got = _slice_values_of(out, {store!r})',
            f"            _slice_mcheck(got, want, f'{label} variant={{label}}', {plan['out']!r}, {plan['ulps']!r}, "
            f'{fn.signed!r})',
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

    def emit(self, program, config):
        params = dict(program.params)
        plan = self.legalize(params, program.backend)
        if params != program.params:
            raise ValueError('slice program parameters are not legalized')
        seed = config.input_seed if config is not None else 0
        backend = program.backend
        fn = plan['fn']
        if backend == 'cutile':
            return self.emit_cutile(params, plan, seed)
        kernel = self.triton_kernel(params, plan) if backend == 'triton' else self.tilelang_kernel(params, plan)
        vendor = 'hip' if params.get('cfg_target') in HIP_TARGETS else 'cuda'
        imports = (f'import triton\nimport triton.language as tl\nfrom triton.language.extra.{vendor} import libdevice'
                   if backend == 'triton' else 'import tilelang\nimport tilelang.language as T')
        valid = tuple(plan['valid'])
        n = math.prod(valid)
        arity = len(plan['types'])
        # Triton reads unsigned 16-64 bit operands from signed buffers of the
        # same width; TileLang takes torch's unsigned tensors.
        storage = [('i' + dt[1:] if backend == 'triton' and dt in ('u16', 'u32', 'u64') else dt)
                   for dt in plan['types']]
        store = plan['store']
        store_storage = 'i' + store[1:] if backend == 'triton' and store in ('u16', 'u32', 'u64') else store
        if fn.sem == 'bitcast':
            twin = TORCH_TYPE[storage_twin(plan, backend)]
            reference = [f"    want = _slice_values_of(_slice_tensor(a0, {storage[0]!r}, 'cpu').view(torch.{twin}), "
                         f"{plan['out']!r})"]
        else:
            reference = [f'    want = [_slice_meval({fn.sem!r}, {fn.mode!r}, [a[i] for a in args], '
                         f'{plan["types"]!r}, {fn.wraps or plan["out"]!r}) for i in range({n})]']
            if fn.wraps:
                reference.append(f'    want = [None if w is None else _slice_wrap(w, {plan["out"]!r}) for w in want]')
            if fn.ftz and backend == 'triton' and params['cfg_ftz']:
                reference.append(f'    want = [_slice_ftz(w, [a[i] for a in args], {plan["types"]!r}, '
                                 f'{plan["out"]!r}) for i, w in enumerate(want)]')
        if store != plan['out']:
            reference.append(f'    want = [None if w is None else (float(w) if {is_float(store)!r} else int(w)) '
                             f'for w in want]')
        label = f"slice=math fn={params['fn']} {plan['in_dt']}"
        lines = [
            'import sys', 'import torch', imports, '', SOURCES, '', kernel, '',
            'def reference_case(seed):',
            '    """Operand values and the expected result values (CPU only)."""',
        ] + self.operand_lists(params, plan) + [
            f'    args = [{", ".join(f"a{k}" for k in range(arity))}]',
        ] + reference + [
            '    return args, want',
            '',
            'def main():',
            f'    seed = {seed!r}',
            f"    compile_only = _slice_target({params.get('cfg_target', 'native')!r}, {backend!r}, {params.get('cfg_amd', 'none')!r})",
            "    print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
            '    args, want = reference_case(seed)',
            f'    A = [_slice_tensor(a, s).view({valid!r}) for a, s in zip(args, {storage!r})]',
            f'    for label, options in {self.variants(params, backend)!r}:',
            '        previous = None',
            '        for run in range(2):',
            f'            storage = _slice_tensor([7] * {n + 2 * GUARD}, {store_storage!r})',
            f'            out = storage[{GUARD}:{GUARD + n}].view({valid!r})',
            "            print(f'TILESMITH_STAGE=execute:{label}:{run}', file=sys.stderr, flush=True)",
            '            try:',
            '                launch(A, out, options)',
            '                torch.cuda.synchronize()',
            '            except Exception as exc:',
            '                _slice_reject(exc)',
            '                raise',
            '            if compile_only:',
            '                break',
            f'            guard = _slice_values_of(storage[:{GUARD}], {store_storage!r}) + '
            f'_slice_values_of(storage[-{GUARD}:], {store_storage!r})',
            '            if any(g != 7 for g in guard):',
            f"                raise RuntimeError(f'WRONG RESULT: output canary modified by {label} variant={{label}}')",
            '            if previous is not None and not torch.equal(_slice_bits(previous), _slice_bits(out)):',
            f"                raise RuntimeError(f'WRONG RESULT: repeat determinism of {label} variant={{label}}')",
            f'            got = _slice_values_of(out, {store!r})',
            f"            _slice_mcheck(got, want, f'{label} variant={{label}}', {plan['out']!r}, {fn.ulps!r}, "
            f'{fn.signed!r})',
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


def storage_twin(plan, backend):
    """Torch storage type of a bitcast's result (Triton keeps unsigned bits
    in signed buffers)."""
    out = plan['out']
    if backend == 'triton' and out in ('u16', 'u32', 'u64'):
        return 'i' + out[1:]
    return out
