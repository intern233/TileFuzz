"""Elementwise steps shared by every slice: legalization, lowering, reference.

A step applies one operation in the current dtype and then converts to the
step's dtype. Legalization keeps each knob when the transferred domain stays
exactly representable and falls back to 'none' / no conversion otherwise, so
the stored parameters always describe the executed program.
"""
import importlib.util
import math
import os

from .dtypes import DTYPES, Domain, bit_bound

UNARY = ('abs', 'neg', 'half', 'floor', 'ceil')
COMMON_BINARY = ('add', 'sub', 'mul', 'max', 'min', 'select', 'and', 'or', 'xor', 'shl', 'shr', 'div', 'mod')
# 2026-11-28: binary steps of one front end: Triton's carry-less product tl.clmul (#12756, 2026-11-17) and
# wrapping integer arithmetic, which computes modulo 2**bits instead of requiring the exact result to fit: cuTile's
# ct.wrapping_add / wrapping_sub / wrapping_mul (typed scalars, 2026-10-26) and Triton's plain + - * (wrapping
# arithmetic unless overflow sanitization is on: tl.add's sanitize_overflow; added 2026-11-28 evening after an
# int8 tl.dot + c was found to saturate).
WRAPPING = {'wadd': 'add', 'wsub': 'sub', 'wmul': 'mul'}
BACKEND_BINARY = {'triton': ('clmul',) + tuple(WRAPPING), 'cutile': tuple(WRAPPING)}
BINARY = COMMON_BINARY + ('clmul',) + tuple(WRAPPING)
OPS = ('none',) + UNARY + COMMON_BINARY
FLOAT_ONLY = ('half', 'floor', 'ceil')
INT_ONLY = ('and', 'or', 'xor', 'shl', 'shr', 'div', 'mod', 'clmul') + tuple(WRAPPING)


_CUTILE_WRAPPING = None


def cutile_wrapping():
    """Does the installed cuda.tile define ct.wrapping_add / sub / mul (cutile-python main since 2026-10-26; the 1.7
    and 1.8.1 releases do not)? Read from its _stub.py without importing cuda.tile; True when none is installed (the
    programs are then only emitted)."""
    global _CUTILE_WRAPPING
    if _CUTILE_WRAPPING is None:
        try:
            spec = importlib.util.find_spec('cuda.tile')
        except (ImportError, ValueError):
            spec = None
        if spec is None or not spec.origin:
            _CUTILE_WRAPPING = True
        else:
            try:
                with open(os.path.join(os.path.dirname(spec.origin), '_stub.py'), encoding='utf-8',
                          errors='replace') as f:
                    text = f.read()
                _CUTILE_WRAPPING = all(f'def wrapping_{n}(' in text for n in ('add', 'sub', 'mul'))
            except OSError:
                _CUTILE_WRAPPING = True
    return _CUTILE_WRAPPING


def backend_ops(backend):
    """The step operations a front end's slices draw: the common ones and its own."""
    extra = BACKEND_BINARY.get(backend, ())
    if backend == 'cutile' and not cutile_wrapping():
        extra = tuple(op for op in extra if op not in WRAPPING)
    return OPS + extra
# Per-step constants; the step index picks one so chains vary their operands.
CONSTANTS = {'add': (3, -1, 5), 'sub': (2, -3, 1), 'mul': (2, -1, 3), 'max': (1, -2, 0),
             'min': (-1, 2, 0), 'select': (0, 1, -1), 'and': (7, 6, 12), 'or': (5, 2, 9),
             'xor': (6, 3, 10), 'shl': (1, 2, 1), 'shr': (1, 2, 1), 'div': (3, -2, 4), 'mod': (3, 5, -3),
             'clmul': (3, 5, 6)}


def constant(op, index, dtype):
    if op in WRAPPING:
        # near the end of the type's range (a third of it for a product), so that the small inputs wrap around
        top = int(DTYPES[dtype].maxval)
        c = {'wadd': (top - 2, -(top - 2), 3), 'wsub': (top - 3, -(top - 3), 2),
             'wmul': (top // 3 + 1, -(top // 5 + 1), 5)}[op][index % 3]
        return abs(c) if DTYPES[dtype].kind == 'uint' else c
    c = CONSTANTS[op][index % 3]
    if DTYPES[dtype].kind == 'uint' or op in ('and', 'or', 'xor', 'clmul'):
        c = abs(c)
    if op in ('div', 'mod') and c == 0:
        c = 3
    return c


def op_allowed(op, dtype, backend=None):
    d = DTYPES[dtype]
    if op == 'none':
        return True
    if d.is_fp8:
        return False
    # Triton's tl.floor/tl.ceil are libdevice calls typed for fp32/fp64 only.
    if backend == 'triton' and op in ('floor', 'ceil') and dtype not in ('f32', 'f64'):
        return False
    if op in FLOAT_ONLY and not d.is_float:
        return False
    if op in INT_ONLY and d.is_float:
        return False
    if op in ('abs', 'neg') and d.kind == 'uint':
        return False
    if op == 'clmul' and backend != 'triton':
        return False
    # the reference wraps exactly in float64 only up to 32 bits
    if op in WRAPPING and (backend not in ('cutile', 'triton') or d.bits > 32
                           or (backend == 'cutile' and not cutile_wrapping())):
        return False
    return True


def transfer(op, domain, operand, semantics):
    """Domain of op(x, operand) for x in domain; semantics names the integer
    division rounding of the backend ('trunc' or 'floor')."""
    lo, hi, f = domain.lo, domain.hi, domain.frac
    if op == 'none':
        return domain
    if op == 'abs':
        low = 0 if lo <= 0 <= hi else min(abs(lo), abs(hi))
        return Domain(low, domain.magnitude, f)
    if op == 'neg':
        return Domain(-hi, -lo, f)
    if op == 'half':
        return Domain(lo / 2, hi / 2, f + 1)
    if op == 'floor':
        return Domain(math.floor(lo), math.floor(hi), 0)
    if op == 'ceil':
        return Domain(math.ceil(lo), math.ceil(hi), 0)
    o = operand
    if op == 'add':
        return Domain(lo + o.lo, hi + o.hi, max(f, o.frac))
    if op == 'sub':
        return Domain(lo - o.hi, hi - o.lo, max(f, o.frac))
    if op == 'mul':
        corners = [a * b for a in (lo, hi) for b in (o.lo, o.hi)]
        return Domain(min(corners), max(corners), f + o.frac)
    if op == 'max':
        return Domain(max(lo, o.lo), max(hi, o.hi), max(f, o.frac))
    if op == 'min':
        return Domain(min(lo, o.lo), min(hi, o.hi), max(f, o.frac))
    if op == 'select':
        return domain.join(o)
    if op == 'and':
        if o.lo >= 0 and o.lo == o.hi:
            return Domain(0, o.hi)
        return bit_bound(domain.join(o))
    if op in ('or', 'xor'):
        return bit_bound(domain.join(o))
    if op == 'shl':
        return Domain(lo * 2 ** o.hi, hi * 2 ** o.hi)
    if op == 'shr':
        return Domain(math.floor(lo / 2 ** o.lo), math.floor(hi / 2 ** o.lo))
    if op == 'div':
        bound = math.ceil(domain.magnitude / min(abs(o.lo), abs(o.hi)))
        return Domain(-bound if lo < 0 or o.lo < 0 else 0, bound)
    if op == 'mod':
        m = max(abs(o.lo), abs(o.hi)) - 1
        if semantics == 'trunc':
            return Domain(-m if lo < 0 else 0, m if hi > 0 else 0)
        return Domain(-m if o.lo < 0 else 0, m if o.hi > 0 else 0)
    if op == 'clmul':
        if lo < 0 or o.lo < 0:
            # a negative operand is a bit pattern of the type's width: no exact small result
            return Domain(-2.0 ** 80, 2.0 ** 80)
        # a carry-less product of an a-bit and a b-bit number has at most a + b - 1 bits
        bits = max(1, int(math.floor(hi)).bit_length() + int(math.floor(o.hi)).bit_length() - 1)
        return Domain(0, 2 ** bits - 1)
    raise ValueError('Unknown slice step: ' + op)


def wrapping_domain(op, domain, operand, dtype, semantics):
    """Domain of a wrapping step: the exact result when it fits the type, else the whole type
    (the result is taken modulo 2**bits)."""
    exact = transfer(WRAPPING[op], domain, operand, semantics)
    d = DTYPES[dtype]
    if exact.fits(dtype) and (d.kind != 'uint' or exact.lo >= 0):
        return exact
    return Domain(d.minval, d.maxval)


def cast_domain(domain, dtype):
    """Domain after converting to dtype (float to integer truncates)."""
    if not DTYPES[dtype].is_float and domain.frac:
        return Domain(math.trunc(domain.lo), math.trunc(domain.hi), 0)
    return domain


def cast_allowed(src, dst, backend):
    s, d = DTYPES[src], DTYPES[dst]
    if src == dst:
        return True
    # Both front ends reject integer <-> fp8 conversions outright.
    if (s.is_fp8 and not d.is_float) or (d.is_fp8 and not s.is_float):
        return False
    return True


def cutile_promote(a, b):
    """The dtype cuTile (cuda.tile 1.7) computes `a OP b` in, or None when
    it rejects the implicit promotion (_cext._promote_dtypes): integers mixed
    with any float take the float type, even int64 with bfloat16; signed
    with unsigned, float16 with bfloat16, and fp8 with anything else are
    rejected; otherwise the wider of the two."""
    if a == b:
        return a
    da, db = DTYPES[a], DTYPES[b]
    if da.is_fp8 or db.is_fp8:
        return None
    if da.is_float and db.is_float:
        if {a, b} == {'f16', 'bf16'}:
            return None
        return a if da.bits > db.bits else b
    if da.is_float or db.is_float:
        return a if da.is_float else b
    if da.kind != db.kind:
        return None
    return a if da.bits > db.bits else b


def legalize_steps(params, prefix, count, dtype, domain, backend, operand=None, semantics='trunc',
                   operand_dt=None):
    """Legalize steps prefix1..prefix{count}; returns (dtype, domain, steps).

    operand is the domain of the second input buffer (stored in operand_dt,
    the input dtype) or None when binary steps use constants only; a step
    reads it converted to its own dtype, so that conversion must be legal."""
    steps = []
    for i in range(1, count + 1):
        op_key, dt_key = f'{prefix}{i}_op', f'{prefix}{i}_dt'
        op = params.get(op_key, 'none')
        source = 'const'
        if op != 'none' and not op_allowed(op, dtype, backend):
            op = 'none'
        if op in BINARY:
            if operand is not None and op not in ('shl', 'shr', 'div', 'mod') and operand.fits(dtype) \
                    and (DTYPES[dtype].kind != 'uint' or operand.lo >= 0) \
                    and (operand_dt is None or cast_allowed(operand_dt, dtype, backend)):
                other, source = operand, 'input'
            else:
                c = constant(op, i - 1, dtype)
                other = Domain(c, c)
        else:
            other = None
        if op in WRAPPING:
            result = wrapping_domain(op, domain, other, dtype, semantics)
        else:
            result = transfer(op, domain, other, semantics) if op != 'none' else domain
        if op != 'none' and (not result.fits(dtype) or (DTYPES[dtype].kind == 'uint' and result.lo < 0)):
            op, result, source = 'none', domain, 'const'
        if (source == 'input' and backend == 'cutile' and params.get('promote') and operand_dt is not None
                and operand_dt != dtype):
            # cuTile computes `v OP w` in the promoted dtype; the step's
            # conversion then rounds nothing when every value involved is
            # exact there, so the reference stays that of the explicit form.
            # cuTile promotes arithmetic and comparisons; bitwise operands
            # must already share one dtype.
            promoted = cutile_promote(dtype, operand_dt)
            if (promoted is not None and op in ('add', 'sub', 'mul', 'max', 'min', 'select')
                    and domain.fits(promoted) and operand.fits(promoted) and result.fits(promoted)
                    and (DTYPES[promoted].kind != 'uint' or min(domain.lo, operand.lo, result.lo) >= 0)):
                source = 'implicit'
        target = params.get(dt_key, dtype)
        converted = cast_domain(result, target)
        if (target != dtype and (not cast_allowed(dtype, target, backend) or not converted.fits(target)
                                 or (DTYPES[target].kind == 'uint' and result.lo < 0))):
            target, converted = dtype, result
        params[op_key], params[dt_key] = op, target
        steps.append((op, dtype, target, source, constant(op, i - 1, dtype) if op in BINARY else None))
        dtype, domain = target, converted
    return dtype, domain, steps


# ---- Triton lowering --------------------------------------------------------

def triton_step(value, step, shape, operand_expr):
    """Triton statements applying one legalized step to `value`."""
    op, dtype, target, source, c = step
    t = DTYPES[dtype].triton
    lines = []
    if op != 'none':
        if op in BINARY:
            other = f'{operand_expr}.to({t})' if source == 'input' else f'tl.full({shape}, {c}, {t})'
        if op in ('add', 'sub', 'mul', 'and', 'or', 'xor', 'shl', 'shr', 'div', 'mod'):
            symbol = {'add': '+', 'sub': '-', 'mul': '*', 'and': '&', 'or': '|', 'xor': '^',
                      'shl': '<<', 'shr': '>>', 'div': '//', 'mod': '%'}[op]
            expr = f'{value} {symbol} {other}'
        elif op == 'max':
            expr = f'tl.maximum({value}, {other})'
        elif op == 'min':
            expr = f'tl.minimum({value}, {other})'
        elif op == 'select':
            expr = f'tl.where({value} > {other}, {value}, {other})'
        elif op == 'clmul':
            expr = f'tl.clmul({value}, {other})'
        elif op in WRAPPING:   # Triton's integer + - * wrap around (no overflow sanitization in the harness)
            expr = f'{value} {dict(add="+", sub="-", mul="*")[WRAPPING[op]]} {other}'
        elif op == 'abs':
            expr = f'tl.abs({value})'
        elif op == 'neg':
            expr = f'-{value}'
        elif op == 'half':
            expr = f'{value} * tl.full({shape}, 0.5, {t})'
        else:
            expr = f'tl.{op}({value})'
        lines.append(f'{value} = ({expr}).to({t})')
    if target != dtype:
        lines.append(f'{value} = {value}.to({DTYPES[target].triton})')
    return lines


# ---- TileLang lowering ------------------------------------------------------

def tilelang_step(expr, step, operand_expr):
    """A TIR expression applying one legalized step to expression `expr`."""
    op, dtype, target, source, c = step
    t = DTYPES[dtype].tilelang
    if op != 'none':
        if op in BINARY:
            other = f'T.cast({operand_expr}, "{t}")' if source == 'input' else f'T.cast({c}, "{t}")'
        if op in ('add', 'sub', 'mul', 'and', 'or', 'xor', 'shl', 'shr'):
            symbol = {'add': '+', 'sub': '-', 'mul': '*', 'and': '&', 'or': '|', 'xor': '^',
                      'shl': '<<', 'shr': '>>'}[op]
            expr = f'({expr} {symbol} {other})'
        elif op == 'div':
            expr = f'T.floordiv({expr}, {other})'
        elif op == 'mod':
            expr = f'T.floormod({expr}, {other})'
        elif op == 'max':
            expr = f'T.max({expr}, {other})'
        elif op == 'min':
            expr = f'T.min({expr}, {other})'
        elif op == 'select':
            expr = f'T.if_then_else({expr} > {other}, {expr}, {other})'
        elif op == 'abs':
            expr = f'T.abs({expr})'
        elif op == 'neg':
            expr = f'(-{expr})'
        elif op == 'half':
            expr = f'({expr} * T.cast(0.5, "{t}"))'
        else:
            expr = f'T.{op}({expr})'
    if target != dtype:
        expr = f'T.cast({expr}, "{DTYPES[target].tilelang}")'
    return expr


# ---- cuTile lowering --------------------------------------------------------

def cutile_step(value, step, shape, operand_expr, scalars=False):
    """cuda.tile statements applying one legalized step to `value`.

    cuTile's `//` and `%` round toward negative infinity (Python semantics),
    as TileLang's floordiv/floormod do, so its programs are legalized with
    the 'floor' division semantics. The result of every step is converted
    to the step's dtype explicitly. An 'implicit' input operand is used as
    loaded, so cuTile promotes it (legalization admits that only where every
    value is exact in the promoted dtype); with `scalars`, constants are
    Python scalars, which cuTile types loosely, instead of ct.full tiles."""
    op, dtype, target, source, c = step
    t = DTYPES[dtype].cutile
    lines = []
    if op != 'none':
        if op in BINARY:
            if source == 'input':
                other = f'ct.astype({operand_expr}, {t})'
            elif source == 'implicit':
                other = operand_expr
            else:
                other = repr(c) if scalars else f'ct.full({shape!r}, {c}, {t})'
        if op in ('add', 'sub', 'mul', 'and', 'or', 'xor', 'shl', 'shr', 'div', 'mod'):
            symbol = {'add': '+', 'sub': '-', 'mul': '*', 'and': '&', 'or': '|', 'xor': '^',
                      'shl': '<<', 'shr': '>>', 'div': '//', 'mod': '%'}[op]
            expr = f'{value} {symbol} {other}'
        elif op in WRAPPING:
            expr = f'ct.wrapping_{WRAPPING[op]}({value}, {other})'
        elif op == 'max':
            expr = f'ct.maximum({value}, {other})'
        elif op == 'min':
            expr = f'ct.minimum({value}, {other})'
        elif op == 'select':
            # ct.where takes two tiles of one dtype: the comparison may mix
            # dtypes or use a scalar, the selected values may not.
            chosen = (other if source == 'input' or (source == 'const' and not scalars)
                      else f'ct.astype({operand_expr}, {t})' if source == 'implicit'
                      else f'ct.full({shape!r}, {c}, {t})')
            expr = f'ct.where({value} > {other}, {value}, {chosen})'
        elif op == 'abs':
            expr = f'ct.abs({value})'
        elif op == 'neg':
            expr = f'-{value}'
        elif op == 'half':
            expr = f'{value} * 0.5' if scalars else f'{value} * ct.full({shape!r}, 0.5, {t})'
        else:
            expr = f'ct.{op}({value})'
        lines.append(f'{value} = ct.astype({expr}, {t})')
    if target != dtype:
        lines.append(f'{value} = ct.astype({value}, {DTYPES[target].cutile})')
    return lines


# ---- exact reference (embedded in the harness as data) -----------------------

def reference_steps(steps):
    """JSON-serializable step list interpreted by the harness reference."""
    return [list(step) for step in steps]
