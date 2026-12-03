"""Standalone helpers embedded into every slice harness.

The emitter copies these functions' source at import time (see
SOURCES below), so the generated scripts stay self-contained and never read
this file while a campaign runs.
"""
import inspect


def _slice_values(shape, lo, hi, frac, seed, salt):
    """Exact inputs on the grid k * 2**-frac within [lo, hi], as float64."""
    import torch
    g = torch.Generator().manual_seed(seed * 1000003 + salt)
    scale = 2 ** frac
    k = torch.randint(int(round(lo * scale)), int(round(hi * scale)) + 1, tuple(shape), generator=g)
    return k.double() / scale


def _slice_sparse(shape, nnz, seed, salt):
    """Rows with min(nnz, columns) entries of +-1 at random columns and zeros
    elsewhere, as float64: the dot of two such rows is a small integer."""
    import torch
    g = torch.Generator().manual_seed(seed * 1000003 + salt)
    rows, cols = shape
    out = torch.zeros(rows, cols, dtype=torch.float64)
    for r in range(rows):
        index = torch.randperm(cols, generator=g)[:nnz]
        out[r, index] = torch.randint(0, 2, (len(index),), generator=g).double() * 2 - 1
    return out


def _slice_storage(values, name):
    """Convert exact float64 values to a torch storage dtype on the GPU."""
    import torch
    dtype = getattr(torch, name)
    if dtype.is_floating_point:
        return values.to(dtype).cuda()
    return values.to(torch.int64).to(dtype).cuda()


def _slice_cast(values, dtype):
    """Reference conversion of exact values: integer targets truncate."""
    import torch
    if dtype.startswith('f') or dtype == 'bf16':
        return values
    return torch.trunc(values)


def _slice_step(values, step, operand, semantics):
    """Apply one legalized step (op, dtype, target, source, constant)."""
    import torch
    op, dtype, target, source, c = step
    x = values
    if op != 'none':
        y = operand if source in ('input', 'implicit') else torch.full_like(x, float(c) if c is not None else 0.0)
        if op == 'add':
            x = x + y
        elif op == 'sub':
            x = x - y
        elif op == 'mul':
            x = x * y
        elif op == 'max':
            x = torch.maximum(x, y)
        elif op == 'min':
            x = torch.minimum(x, y)
        elif op == 'select':
            x = torch.where(x > y, x, y)
        elif op == 'abs':
            x = x.abs()
        elif op == 'neg':
            x = -x
        elif op == 'half':
            x = x * 0.5
        elif op == 'floor':
            x = torch.floor(x)
        elif op == 'ceil':
            x = torch.ceil(x)
        elif op in ('and', 'or', 'xor'):
            a, b = x.to(torch.int64), y.to(torch.int64)
            x = (a & b if op == 'and' else a | b if op == 'or' else a ^ b).double()
        elif op == 'shl':
            x = x * 2.0 ** c
        elif op == 'shr':
            x = torch.floor(x / 2.0 ** c)
        elif op == 'div':
            x = torch.div(x, y, rounding_mode=semantics)
        elif op == 'mod':
            x = torch.fmod(x, y) if semantics == 'trunc' else torch.remainder(x, y)
        elif op == 'clmul':
            # carry-less product (XOR instead of addition); legalization keeps both operands non-negative and the
            # product within the type
            a, b = x.to(torch.int64), y.to(torch.int64)
            r = torch.zeros_like(a)
            for k in range(int(b.max().item()).bit_length() if b.numel() else 0):
                r = r ^ ((a << k) * ((b >> k) & 1))
            x = r.double()
        elif op in ('wadd', 'wsub', 'wmul'):
            # wrapping integer arithmetic of the step's type (at most 32 bits): modulo 2**bits, then signed
            a, b = x.to(torch.int64), y.to(torch.int64)
            r = a + b if op == 'wadd' else a - b if op == 'wsub' else a * b
            bits = int(dtype[1:])
            r = r & ((1 << bits) - 1)
            if dtype.startswith('i'):
                r = torch.where(r >= (1 << (bits - 1)), r - (1 << bits), r)
            x = r.double()
        else:
            raise ValueError('unknown slice step ' + op)
    if target != dtype:
        x = _slice_cast(x, target)
    return x


def _slice_output(shape, name, guard):
    """A guarded output allocation filled with 7 and the view a kernel writes."""
    import math
    import torch
    size = math.prod(shape)
    storage = torch.full((size + 2 * guard,), 7.0, dtype=torch.float32, device='cuda').to(getattr(torch, name))
    return storage, storage[guard:guard + size].view(tuple(shape))


def _slice_bits(tensor):
    """An integer view of a tensor for bitwise run-to-run comparison."""
    import torch
    width = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[tensor.element_size()]
    return tensor.contiguous().view(width)


def _slice_compare(actual, expected, label):
    """Bit-exact value comparison; NaNs match NaNs."""
    import torch
    got = actual.detach().cpu()
    got = got.double() if got.dtype.is_floating_point else got.to(torch.int64).double()
    want = expected.detach().cpu().double()
    if tuple(got.shape) != tuple(want.shape):
        raise RuntimeError(f'WRONG RESULT: {label} shape {tuple(got.shape)} != {tuple(want.shape)}')
    same = (got == want) | (torch.isnan(got) & torch.isnan(want))
    if not bool(same.all()):
        bad = (~same).nonzero()
        first = tuple(int(v) for v in bad[0])
        raise RuntimeError(
            f'WRONG RESULT: {label} differs at {bad.shape[0]}/{same.numel()} elements; '
            f'first index {first}: got {got[first].item()!r}, expected {want[first].item()!r}')


# (significand bits, minimum normal exponent, largest finite, has infinities)
_SLICE_FORMATS = {'f64': (53, -1022, 1.7976931348623157e308, True), 'f32': (24, -126, 3.4028234663852886e38, True),
                  'f16': (11, -14, 65504.0, True), 'bf16': (8, -126, 3.3895313892515355e38, True),
                  'f8e4': (4, -6, 448.0, False), 'f8e5': (3, -14, 57344.0, True)}


def _slice_round(x, fmt, mode='rtne'):
    """Correctly rounded conversion of float64 values to a binary format,
    subnormals included (one rounding; numpy agrees, torch's float64
    conversions round twice through float32)."""
    import torch
    mant, emin, largest, has_inf = _SLICE_FORMATS[fmt]
    a = x.abs()
    _, exponent = torch.frexp(a)
    e = torch.clamp(exponent.to(torch.float64) - 1, min=emin)
    quantum = torch.pow(torch.full_like(a, 2.0), e - (mant - 1))
    q = a / quantum
    out = (torch.round(q) if mode == 'rtne' else torch.trunc(q)) * quantum
    over = out > largest
    if mode == 'rtne':
        out = torch.where(over, torch.full_like(out, float('inf') if has_inf else float('nan')), out)
    else:
        out = torch.where(over, torch.full_like(out, largest), out)
    out = torch.where(a == 0, a, out)
    out = torch.where(torch.isinf(a), a if has_inf else torch.full_like(a, float('nan')), out)
    out = torch.where(torch.isnan(a), a, out)
    return torch.copysign(out, x)


def _slice_round_values(src, dst, n, seed, mix):
    """Exact values of format/integer type src that stress a conversion to
    dst: ties and near-ties of the dst grid, a log-uniform spread over the
    dst range including subnormals, or its edges (largest values, smallest
    normals, signed zeros). Integer types are 'i<bits>' or 'u<bits>'."""
    import torch
    g = torch.Generator().manual_seed(seed)

    def integer(t):
        return t[0] in 'iu' and t[1:].isdigit()

    def bounds(t):
        if integer(t):
            bits = int(t[1:])
            return (0, 2 ** bits - 1) if t[0] == 'u' else (-2 ** (bits - 1), 2 ** (bits - 1) - 1)
        largest = _SLICE_FORMATS[t][2]
        return -largest, largest
    lo, hi = bounds(src)
    dlo, dhi = bounds(dst)
    lo, hi = max(lo, dlo, -2.0 ** 53), min(hi, dhi, 2.0 ** 53)
    if integer(dst):
        # float -> integer truncates; keep away from the integer's ends
        lo, hi = lo + 1, hi - 1
    sign = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0).double()
    if lo >= 0:
        sign = torch.ones(n, dtype=torch.float64)
    if integer(dst) or integer(src) and not integer(dst) and mix != 'ties':
        top = max(abs(lo), abs(hi))
        mag = torch.pow(2.0, torch.rand(n, generator=g).double() * torch.log2(torch.tensor(top + 1.0)).item())
        values = sign * mag
    else:
        mant, emin, largest, _ = _SLICE_FORMATS[dst if not integer(dst) else 'f64']
        top = min(largest, max(abs(lo), abs(hi)))
        etop = int(torch.floor(torch.log2(torch.tensor(top))).item())
        low = emin if not integer(src) else max(emin, mant - 1)
        if mix == 'ties' and low > etop:
            mix = 'wide'
        if mix == 'ties':
            e = torch.randint(low, etop + 1, (n,), generator=g).double()
            quantum = torch.pow(2.0, e - (mant - 1))
            k = torch.randint(2 ** (mant - 1), 2 ** mant, (n,), generator=g).double()
            k = torch.where(e == emin, torch.randint(0, 2 ** mant, (n,), generator=g).double(), k)
            nudge = torch.randint(-2, 3, (n,), generator=g).double() * 2.0 ** -12
            values = sign * (k + 0.5 + nudge) * quantum
        elif mix == 'edges':
            picks = torch.tensor([0.0, 2.0 ** emin, 2.0 ** (emin - mant + 1), top, top * (1 - 2.0 ** -mant),
                                  2.0 ** emin * 1.5, 1.0, 2.0 ** etop], dtype=torch.float64)
            values = sign * picks[torch.randint(0, len(picks), (n,), generator=g)]
            values = values * torch.pow(2.0, torch.randint(-1, 1, (n,), generator=g).double())
        else:
            e = torch.rand(n, generator=g).double() * (etop - emin + mant) + emin - mant
            values = sign * torch.pow(2.0, e)
    values = torch.clamp(values, lo, hi)
    values = torch.trunc(values) if integer(src) else _slice_round(values, src)
    # Rounding to src may leave the common range (2**31 - 1 rounds up in f32).
    inside = torch.isfinite(values) & (values >= lo) & (values <= hi)
    return torch.where(inside, values, torch.zeros_like(values))


def _slice_fround(value, fmt, mode='rn'):
    """The correctly rounded value of an exact rational (int, float or
    Fraction) in a binary format, subnormals included: to nearest even (rn),
    toward zero (rz), up (ru) or down (rd). Returns a Python float."""
    from fractions import Fraction
    mant, emin, largest, has_inf = _SLICE_FORMATS[fmt]
    v = Fraction(value)
    if v == 0:
        return 0.0
    negative = v < 0
    a = -v if negative else v
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if a < Fraction(2) ** e:
        e -= 1
    quantum = Fraction(2) ** (max(e, emin) - mant + 1)
    q = a / quantum
    n, rem = divmod(q.numerator, q.denominator)
    if mode == 'rn':
        up = 2 * rem > q.denominator or (2 * rem == q.denominator and n % 2 == 1)
    else:
        up = rem > 0 and ((mode == 'ru' and not negative) or (mode == 'rd' and negative))
    result = (n + up) * quantum
    if result > largest:
        away = mode == 'rn' or (mode == 'ru' and not negative) or (mode == 'rd' and negative)
        result = (float('inf') if has_inf else float('nan')) if away else largest
    result = float(result)
    return -result if negative else result


def _slice_fsqrt(value, fmt, mode='rn'):
    """Correctly rounded square root of an exact non-negative rational."""
    import math
    from fractions import Fraction
    a = Fraction(value)
    if a == 0:
        return float(value)
    if a < 0:
        return float('nan')
    e = a.numerator.bit_length() - a.denominator.bit_length()
    k = 200 + max(0, -e)
    scaled = a * (1 << (2 * k))
    n = scaled.numerator // scaled.denominator
    s = math.isqrt(n)
    exact = scaled.denominator == 1 and s * s == n
    # An inexact root lies strictly inside (s, s + 1) / 2**k, an interval no
    # rounding boundary of the format splits; its midpoint rounds the same.
    root = Fraction(s, 1 << k) if exact else Fraction(2 * s + 1, 1 << (k + 1))
    return _slice_fround(root, fmt, mode)


def _slice_fnext(x, toward, fmt):
    """nextafter(x, toward) on the grid of a binary format."""
    import math
    from fractions import Fraction
    mant, emin, largest, _ = _SLICE_FORMATS[fmt]
    if math.isnan(x) or math.isnan(toward):
        return float('nan')
    if x == toward:
        return toward
    up = toward > x
    if x == 0:
        tiny = 2.0 ** (emin - mant + 1)
        return tiny if up else -tiny
    if math.isinf(x):
        return math.copysign(largest, x)
    a = abs(Fraction(x))
    away = up == (x > 0)
    e = math.frexp(abs(x))[1] - 1
    q = Fraction(2) ** (max(e, emin) - mant + 1)
    if not away and a == Fraction(2) ** e and e > emin:
        q /= 2
    r = a + q if away else a - q
    return math.copysign(float(r) if r <= largest else float('inf'), x)


def _slice_int_range(dt):
    bits = int(dt[1:])
    return (0, (1 << bits) - 1) if dt[0] == 'u' else (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)


def _slice_wrap(value, dt):
    """Two's complement wrap of a Python int into integer type dt."""
    bits = int(dt[1:])
    value &= (1 << bits) - 1
    if dt[0] == 'i' and value >= 1 << (bits - 1):
        value -= 1 << bits
    return value


def _slice_mvalues(dt, n, regime, domain, seed, salt):
    """Python values of type dt for one math operand. regime: small, wide,
    specials, ties:<target> (midpoints of the target's grid), bits, edges or
    range:<lo>:<hi>; domain: any, pos, nonneg, nonzero, unit, shift (0 to
    bits - 1 of the type named after it, e.g. shift:i32), exp (-8..8)."""
    import math
    import random
    rng = random.Random(seed * 1000003 + salt)
    if domain.startswith('shift'):
        bits = int(domain.split(':')[1][1:])
        return [rng.randint(0, bits - 1) for _ in range(n)]
    if domain == 'exp':
        return [rng.randint(-8, 8) for _ in range(n)]
    if domain == 'selector':
        return [rng.randint(0, 0x7777) for _ in range(n)]
    integer = dt[0] in 'iu'
    if integer:
        lo, hi = _slice_int_range(dt)
        if domain in ('pos', 'nonneg') and lo < 0:
            lo = 0
        if domain == 'small_pos':
            lo, hi = 1, min(hi, 60)
        if regime.startswith('ties:') and regime[5] in 'fb':
            mant = _SLICE_FORMATS[regime[5:]][0]
            top = max(lo, hi).bit_length()
        values = []
        for _ in range(n):
            if regime == 'bits':
                v = rng.randint(lo, hi)
            elif regime == 'edges':
                v = rng.choice([lo, hi, 0, 1, lo + 1, hi - 1, rng.randint(lo, hi), rng.randint(lo, hi)])
            elif regime.startswith('ties:') and regime[5] in 'fb' and top > mant + 1:
                # an integer halfway between two values of the float grid
                e = rng.randint(mant + 1, top - 1)
                v = (2 * rng.randint(1 << (mant - 1), (1 << mant) - 1) + 1) << (e - mant - 1)
                v = v if lo == 0 or rng.random() < 0.5 else -v
                v = v if lo <= v <= hi else rng.randint(lo, hi)
            else:
                v = rng.randint(max(lo, -50), min(hi, 100 if lo >= 0 else 50))
            if domain in ('pos', 'nonzero', 'small_pos') and v == 0:
                v = 1
            values.append(v)
        return values
    mant, emin, largest, has_inf = _SLICE_FORMATS[dt]
    span = {'f64': 40, 'f32': 30, 'bf16': 30, 'f16': 6, 'f8e4': 3, 'f8e5': 6}[dt]
    values = []
    for _ in range(n):
        if regime.startswith('range:'):
            lo, hi = (float(t) for t in regime.split(':')[1:])
            v = _slice_fround(rng.uniform(lo, hi), dt)
        elif regime == 'small':
            v = rng.randint(-32, 32) / 4
        elif regime.startswith('ties:'):
            target = regime[5:]
            if target[0] in 'iu':
                v = rng.randint(-60, 60) + rng.choice((0.5, 0.5, 0.25, 0.75, 0.0))
            else:
                tm, temin = _SLICE_FORMATS[target][:2]
                top = min(span, 20)
                e = rng.randint(max(-top, temin), top)
                k = rng.randint(1 << (tm - 1), (1 << tm) - 1)
                nudge = rng.choice((0, 0, 1, -1))
                v = (2 * k + 1 + nudge * 2.0 ** -6) * 2.0 ** (e - tm)
                v = _slice_fround(v, dt) * rng.choice((-1, 1))
        elif regime == 'specials' and rng.random() < 0.4:
            v = rng.choice([0.0, -0.0, math.inf, -math.inf, math.nan, 1.0, -1.0, largest, -largest,
                            2.0 ** emin, -2.0 ** emin, 0.5])
            if not has_inf and math.isinf(v):
                v = math.nan
        else:
            m = rng.randint(1 << (mant - 1), (1 << mant) - 1)
            v = rng.choice((-1, 1)) * m * 2.0 ** (rng.randint(-span, span) - mant + 1)
        if domain in ('pos', 'nonneg') and not math.isnan(v):
            v = abs(v)
        if domain in ('pos', 'nonzero') and v == 0:
            v = 1.0
        if domain == 'unit' and not abs(v) <= 1:
            v = math.copysign(1.0, v) / 2 ** rng.randint(1, 4) if not math.isnan(v) else 0.5
        values.append(v)
    return values


def _slice_meval(sem, mode, args, types, out):
    """Exact (or float64) reference of one element of a math slice program.
    args are Python values of the operand types; returns the result as a
    Python value of type out, or None when the result is undefined for these
    arguments (the element is not checked)."""
    import math
    from fractions import Fraction
    x = args[0]
    y = args[1] if len(args) > 1 else None
    z = args[2] if len(args) > 2 else None
    t = types[0]
    integer = t[0] in 'iu'
    finite = all(not isinstance(a, float) or math.isfinite(a) for a in args)

    def rnd(value):
        return _slice_fround(value, out, mode)
    if sem == 'cabs':
        # C abs (libdevice __nv_abs calls nvvm.abs.i, which LLVM upgrades to
        # llvm.abs(x, true)): undefined for the integer minimum
        if integer and x == _slice_int_range(t)[0]:
            return None
        sem = 'abs'
    if sem == 'fma' and not integer and not finite:
        # IEEE fma of special values: the product is exact, so a finite
        # x * y never overflows into the sum with an infinite z
        if any(math.isnan(v) for v in (x, y, z)) or (math.isinf(x) and y == 0) or (math.isinf(y) and x == 0):
            return math.nan
        if math.isinf(x) or math.isinf(y):
            p = math.copysign(math.inf, math.copysign(1, x) * math.copysign(1, y))
            return math.nan if math.isinf(z) and z != p else p
        return z
    if sem in ('add', 'sub', 'mul', 'div', 'fma', 'rcp') and not integer:
        if not finite or (sem == 'div' and y == 0) or (sem == 'rcp' and x == 0):
            a = float(x)
            r = {'add': lambda: a + y, 'sub': lambda: a - y, 'mul': lambda: a * y,
                 'div': lambda: a / y if y else math.copysign(math.inf, a) * math.copysign(1, y) if a else math.nan,
                 'fma': lambda: a * y + z, 'rcp': lambda: 1 / a if a else math.copysign(math.inf, a)}[sem]()
            return r
        X = Fraction(x)
        exact = {'add': lambda: X + Fraction(y), 'sub': lambda: X - Fraction(y), 'mul': lambda: X * Fraction(y),
                 'div': lambda: X / Fraction(y), 'fma': lambda: X * Fraction(y) + Fraction(z),
                 'rcp': lambda: 1 / X}[sem]()
        return rnd(exact)
    if sem in ('add', 'sub', 'mul', 'neg', 'abs') and integer:
        r = {'add': lambda: x + y, 'sub': lambda: x - y, 'mul': lambda: x * y, 'neg': lambda: -x,
             'abs': lambda: abs(x)}[sem]()
        return _slice_wrap(r, out)
    if sem == 'sqrt':
        return _slice_fsqrt(x, out, mode) if math.isfinite(x) else (x if x > 0 else math.nan)
    if sem == 'rsqrt':
        return _slice_fsqrt(1 / Fraction(x), out, mode) if x > 0 and math.isfinite(x) else None
    if sem == 'neg':
        return -x
    if sem == 'abs':
        return abs(x)
    if sem in ('max', 'min', 'fmax', 'fmin', 'pmax', 'pmin'):
        if isinstance(x, float) and (math.isnan(x) or math.isnan(y)):
            if sem[0] == 'f':
                return y if math.isnan(x) else x
            return math.nan if sem[0] == 'p' else None
        return max(x, y) if sem.endswith('max') else min(x, y)
    if sem == 'clamp':
        if isinstance(x, float) and math.isnan(x):
            return None
        return min(max(x, y), z)
    if sem in ('floor', 'ceil', 'trunc', 'rint', 'round'):
        if not math.isfinite(x):
            return x
        X = Fraction(x)
        f = X.numerator // X.denominator
        r = {'floor': f, 'ceil': -((-X.numerator) // X.denominator), 'trunc': int(X),
             'rint': round(X), 'round': int(abs(X) + Fraction(1, 2)) * (1 if X >= 0 else -1)}[sem]
        if out[0] in 'iu':
            return r
        return math.copysign(float(r), x) if r == 0 else float(r)
    if sem == 'fmod' and not integer:
        if not finite or y == 0:
            return math.fmod(x, y) if y != 0 and not math.isnan(x) and not math.isnan(y) and not math.isinf(x) else math.nan
        X, Y = Fraction(x), Fraction(y)
        r = X - int(X / Y) * Y
        return math.copysign(float(r), x) if r == 0 else float(r)
    if sem == 'remainder':
        if not finite or y == 0:
            return None
        X, Y = Fraction(x), Fraction(y)
        r = X - round(X / Y) * Y
        return math.copysign(float(r), x) if r == 0 else float(r)
    if sem == 'copysign':
        return math.copysign(x, y)
    if sem == 'fdim':
        if not finite:
            return None
        return rnd(Fraction(x) - Fraction(y)) if x > y else 0.0
    if sem == 'nextafter':
        return _slice_fnext(x, y, out)
    if sem == 'ldexp':
        return rnd(Fraction(x) * Fraction(2) ** y) if math.isfinite(x) else x
    if sem in ('ilogb', 'logb'):
        if not math.isfinite(x) or x == 0:
            return None
        e = math.frexp(abs(x))[1] - 1
        return e if sem == 'ilogb' else float(e)
    if sem == 'signbit':
        return int(math.copysign(1, x) < 0)
    if sem == 'isnan':
        return int(math.isnan(x))
    if sem == 'isinf':
        return int(math.isinf(x))
    if sem == 'isfinite':
        return int(math.isfinite(x))
    if sem == 'saturate':
        return 0.0 if math.isnan(x) else min(max(x, 0.0), 1.0)
    if sem == 'convert':
        # float/int -> float/int with a rounding mode; float -> int is
        # undefined outside the integer's range
        if out[0] in 'iu':
            if not math.isfinite(x):
                return None
            X = Fraction(x)
            r = {'rn': round(X), 'rz': int(X), 'rd': X.numerator // X.denominator,
                 'ru': -((-X.numerator) // X.denominator)}[mode]
            lo, hi = _slice_int_range(out)
            return r if lo <= r <= hi else None
        return rnd(x) if not isinstance(x, float) or math.isfinite(x) else x
    # ---- integers --------------------------------------------------------------
    if sem in ('idiv', 'imod'):
        if y == 0 or (y == -1 and x == _slice_int_range(t)[0]):
            return None
        q = abs(x) // abs(y)
        q = q if (x >= 0) == (y > 0) else -q
        r = q if sem == 'idiv' else x - q * y
        return _slice_wrap(r, out)
    if sem in ('floordiv', 'floormod'):
        if y == 0:
            return None
        return _slice_wrap(x // y if sem == 'floordiv' else x % y, out)
    if sem == 'cdiv':
        # tl.cdiv is (x + (y - 1)) // y in the operand type: the sum wraps and
        # the division truncates
        if y <= 0:
            return None
        s = _slice_wrap(x + (y - 1), t)
        q = abs(s) // y
        return _slice_wrap(q if s >= 0 else -q, out)
    if sem in ('and', 'or', 'xor'):
        return _slice_wrap(x & y if sem == 'and' else x | y if sem == 'or' else x ^ y, out)
    if sem == 'not':
        return _slice_wrap(~x, out)
    if sem == 'shl':
        return _slice_wrap(x << y, out)
    if sem == 'shr':
        return _slice_wrap(x >> y, out)
    bits = int(t[1:]) if integer else 0
    mask = (1 << bits) - 1
    if sem == 'popc':
        return bin(x & mask).count('1')
    if sem == 'clz':
        return bits - (x & mask).bit_length()
    if sem == 'ffs':
        u = x & mask
        return (u & -u).bit_length()
    if sem == 'brev':
        return _slice_wrap(int(format(x & mask, f'0{bits}b')[::-1], 2), out)
    if sem == 'mulhi':
        return _slice_wrap((x * y) >> bits, out)
    if sem == 'umulhi':
        return _slice_wrap(((x & mask) * (y & mask)) >> bits, out)
    if sem == 'mul24':
        def s24(v):
            v &= 0xffffff
            return v - (1 << 24) if t[0] == 'i' and v >= 1 << 23 else v
        return _slice_wrap(s24(x) * s24(y), out)
    if sem == 'hadd':
        return _slice_wrap((x + y) >> 1, out)
    if sem == 'rhadd':
        return _slice_wrap((x + y + 1) >> 1, out)
    if sem == 'sad':
        return _slice_wrap(abs(x - y) + (z & 0xffffffff), out)
    if sem == 'byte_perm':
        data = ((y & 0xffffffff) << 32) | (x & 0xffffffff)
        r = 0
        for i in range(4):
            r |= ((data >> (8 * ((z >> (4 * i)) & 7))) & 0xff) << (8 * i)
        return _slice_wrap(r, out)
    if sem == 'bitcast':
        import struct
        codes = {'f16': 'e', 'f32': 'f', 'f64': 'd', 'i16': 'h', 'i32': 'i', 'i64': 'q', 'u16': 'H',
                 'u32': 'I', 'u64': 'Q', 'i8': 'b', 'u8': 'B'}
        if t in ('bf16', 'f8e4', 'f8e5') or out in ('bf16', 'f8e4', 'f8e5'):
            return None  # checked bit-for-bit by the harness instead
        value = struct.unpack(codes[out], struct.pack(codes[t], x))[0]
        return value
    if sem == 'hiint':
        import struct
        return struct.unpack('<ii', struct.pack('<d', x))[1]
    if sem == 'loint':
        import struct
        return struct.unpack('<ii', struct.pack('<d', x))[0]
    if sem == 'hilo':
        import struct
        return struct.unpack('<d', struct.pack('<ii', y, x))[0]
    if sem == 'mad':
        return _slice_wrap(x * y + z, out)
    if sem == 'pick':
        if integer:
            return _slice_wrap(x - y if x > y else 2 * y, out)
        if not finite:
            return None
        return rnd(Fraction(x) - Fraction(y)) if x > y else rnd(2 * Fraction(y))
    if sem in ('philox', 'rand'):
        # Triton's Philox 4x32 (random.py): mode is 'seed:rounds:output'
        seed, rounds, which = (int(v) for v in mode.split(':'))
        m32 = 0xffffffff
        seed &= (1 << 64) - 1
        c = [x & m32, (x >> 32) & m32 if int(t[1:]) > 32 else 0, 0, 0]
        k0, k1 = seed & m32, (seed >> 32) & m32
        for _ in range(rounds):
            a0, a2 = c[0], c[2]
            c[0] = ((0xCD9E8D57 * a2) >> 32) ^ c[1] ^ k0
            c[2] = ((0xD2511F53 * a0) >> 32) ^ c[3] ^ k1
            c[1] = (0xCD9E8D57 * a2) & m32
            c[3] = (0xD2511F53 * a0) & m32
            k0, k1 = (k0 + 0x9E3779B9) & m32, (k1 + 0xBB67AE85) & m32
        r = c[which]
        if sem == 'philox':
            return r if out == 'u32' else _slice_wrap(r, out)
        r = _slice_wrap(r, 'i32')
        r = ~r if r < 0 else r
        scale = Fraction(_slice_fround(4.6566127342e-10, 'f32'))
        return _slice_fround(Fraction(_slice_fround(r, 'f32')) * scale, 'f32')
    # ---- approximations (float64 reference, compared with a tolerance) ----------
    approx = {'exp': math.exp, 'exp2': lambda v: 2.0 ** v, 'exp10': lambda v: 10.0 ** v, 'expm1': math.expm1,
              'log': math.log, 'log2': math.log2, 'log10': math.log10, 'log1p': math.log1p,
              'sin': math.sin, 'cos': math.cos, 'tan': math.tan, 'sinh': math.sinh, 'cosh': math.cosh,
              'tanh': math.tanh, 'asin': math.asin, 'acos': math.acos, 'atan': math.atan,
              'asinh': math.asinh, 'acosh': math.acosh, 'atanh': math.atanh, 'erf': math.erf,
              'erfc': math.erfc, 'cbrt': lambda v: math.copysign(abs(v) ** (1 / 3), v),
              'sigmoid': lambda v: 1 / (1 + math.exp(-v)), 'sinpi': lambda v: math.sin(math.pi * v),
              'cospi': lambda v: math.cos(math.pi * v), 'tgamma': math.gamma, 'lgamma': math.lgamma,
              'rsqrt_approx': lambda v: 1 / math.sqrt(v), 'sqrt_approx': math.sqrt,
              'div_approx': None, 'atan2': None, 'hypot': None, 'pow': None}
    if sem in approx:
        if sem == 'div_approx':
            return x / y
        if sem == 'atan2':
            return math.atan2(x, y)
        if sem == 'hypot':
            return math.hypot(x, y)
        if sem == 'pow':
            return math.pow(x, y)
        return approx[sem](x)
    raise ValueError('unknown math semantics ' + sem)


def _slice_tensor(values, dt, device='cuda'):
    """A tensor of Python values (exact in dt); unsigned 16/32/64-bit types
    use torch's unsigned dtypes, fp8 goes through float64."""
    import torch
    names = {'f16': torch.float16, 'bf16': torch.bfloat16, 'f32': torch.float32, 'f64': torch.float64,
             'f8e4': torch.float8_e4m3fn, 'f8e5': torch.float8_e5m2, 'i8': torch.int8, 'i16': torch.int16,
             'i32': torch.int32, 'i64': torch.int64, 'u8': torch.uint8, 'u16': torch.uint16,
             'u32': torch.uint32, 'u64': torch.uint64}
    if dt[0] in 'iu':
        if dt == 'u64':
            signed = [_slice_wrap(v, 'i64') for v in values]
            return torch.tensor(signed, dtype=torch.int64).view(torch.uint64).to(device)
        if dt[0] == 'i':
            values = [_slice_wrap(v, dt) for v in values]
        return torch.tensor(values, dtype=torch.int64).to(names[dt]).to(device)
    return torch.tensor(values, dtype=torch.float64).to(names[dt]).to(device)


def _slice_values_of(tensor, dt):
    """Python values of a result tensor of type dt (unsigned types read
    unsigned, whatever torch dtype holds their bits)."""
    import torch
    t = tensor.detach().cpu().contiguous().view(-1)
    if dt[0] in 'iu':
        bits = int(dt[1:])
        signed = t.view({8: torch.int8, 16: torch.int16, 32: torch.int32, 64: torch.int64}[bits]) \
            if t.element_size() * 8 == bits else t.to(torch.int64)
        values = signed.to(torch.int64).tolist()
        return [v & ((1 << bits) - 1) for v in values] if dt[0] == 'u' else values
    return t.double().tolist()


def _slice_ftz(want, args, types, out):
    """None when flush-to-zero may decide a single-precision element (an f32
    operand or result in the subnormal range), else want unchanged."""
    tiny = 2.0 ** -126
    for value, dt in list(zip(args, types)) + [(want, out)]:
        if dt == 'f32' and isinstance(value, float) and value != 0 and abs(value) <= tiny:
            return None
    return want


def _slice_mcheck(got, want, label, fmt, ulps, signed_zero):
    """Compare result values with the reference: exactly (NaN matches NaN,
    the sign of zero when signed_zero), or within ulps units in the last
    place of fmt for approximations; None in want is not checked."""
    import math
    bad = []
    for i, (g, w) in enumerate(zip(got, want)):
        if w is None:
            continue
        if isinstance(w, float) and math.isnan(w):
            ok = isinstance(g, float) and math.isnan(g)
        elif isinstance(g, float) and math.isnan(g):
            ok = False
        elif ulps and fmt in _SLICE_FORMATS and math.isfinite(w):
            mant, emin, largest = _SLICE_FORMATS[fmt][:3]
            # the float64 reference of an approximation carries its own
            # error (sin(pi * x) near an integer), so f64 checks ~40 bits
            mant = min(mant, 40)
            e = math.frexp(abs(w))[1] - 1 if w else emin
            tolerance = ulps * 2.0 ** (max(e, emin) - mant + 1) + ulps * 2.0 ** (-mant - 6)
            if isinstance(g, float) and math.isinf(g):
                # the float64 reference is not saturated: a result within the
                # tolerance of the format's range may round to infinity
                ok = math.copysign(1, g) == math.copysign(1, w) and abs(w) + tolerance > largest
            else:
                ok = abs(g - w) <= tolerance
        else:
            ok = g == w and (not signed_zero or g != 0 or math.copysign(1, g) == math.copysign(1, w))
        if not ok:
            bad.append(i)
    if bad:
        i = bad[0]
        raise RuntimeError(f'WRONG RESULT: {label} differs at {len(bad)}/{len(want)} elements; '
                           f'first index {i}: got {got[i]!r}, expected {want[i]!r}')


def _slice_lowering(namespace):
    """Print the lowering features of every kernel compiled so far, for the
    scheduler's coverage feedback: PTX opcodes, TTGIR operations, layout
    encodings and layout conversions (Triton), or the intrinsics called,
    vector casts, inline PTX and pragmas of the generated CUDA (TileLang)."""
    import re
    features = set()

    def kind(text, aliases):
        found = re.search(r'#([\w.]+)', text)
        name = aliases.get(found.group(1), found.group(1)) if found else 'none'
        return name.split('.')[-1]
    try:
        for value in list(namespace.values()):
            caches = getattr(value, 'device_caches', None)
            if not isinstance(caches, dict):
                continue
            for cache in list(caches.values()):
                for compiled in list(cache[0].values()):
                    asm = getattr(compiled, 'asm', None) or {}
                    for line in str(asm.get('ptx', '')).splitlines():
                        line = line.strip()
                        if line.startswith('@'):
                            line = line.partition(' ')[2].strip()
                        if line[:1].isalpha() and not line.endswith(':'):
                            features.add('ptx:' + line.split()[0].rstrip(';'))
                    for line in str(asm.get('amdgcn', '')).splitlines():
                        line = line.strip()
                        if line[:1].isalpha() and not line.endswith(':'):
                            features.add('gcn:' + line.split()[0])
                    ttgir = str(asm.get('ttgir', ''))
                    aliases = dict(re.findall(r'^#(\w+) = #([\w.]+)', ttgir, re.M))
                    features.update('layout:' + kind('#' + a, aliases) for a in aliases)
                    for line in ttgir.splitlines():
                        op = re.match(r'\s*(?:%[\w#:, ]+ = )?"?([a-z_]+\.[\w.]+)', line)
                        if op:
                            features.add('ttgir:' + op.group(1))
                        if 'ttg.convert_layout' in line and ' -> ' in line:
                            source, target = line.split(' -> ', 1)
                            features.add(f"convert:{kind(source.split(' : ', 1)[-1], aliases)}>"
                                         f"{kind(target, aliases)}")
        for compiled in list(namespace.get('_KERNELS', {}).values()):
            source = compiled.get_kernel_source()
            for name, args, member in re.findall(r'((?:\b[A-Za-z_]\w*::)*\b[A-Za-z_]\w*)(<[^;(){}]*?>)?(::\w+)?\s*\(',
                                                 source):
                if name in ('if', 'for', 'while', 'switch', 'return', 'sizeof', 'asm', 'volatile',
                            '__launch_bounds__') or name.endswith('_kernel'):
                    continue
                # thread counts in template arguments are not lowering choices
                args = re.sub(r'\b(?:[3-9]\d|\d{3,})\b', 'N', re.sub(r'\s+', '', args)).replace(',', '/')
                features.add('call:' + name + args + member)
            features.update('cast:' + t for t in re.findall(r'\(\(?\s*([\w:]+)\s*\*\s*\)', source))
            features.update('asm:' + t for t in re.findall(r'asm\s+(?:volatile\s*)?\(\s*"\s*\{?\s*([a-z][\w.]*)', source))
            features.update('pragma:' + t for t in re.findall(r'#pragma\s+(\w+)', source))
    except Exception:
        return
    features.update(namespace.get('_SLICE_CUTILE_FEATURES') or ())
    if features:
        print('TILESMITH_LOWERING=' + ','.join(sorted(features)), flush=True)


_SLICE_REJECTIONS = ('not supported', 'does not support', 'unsupported dtype', 'cannot cast',
                     'expected dtype', 'only supports', 'only support', 'is not supported',
                     'got an unexpected keyword argument', 'not implemented for')
# A failed tileiras run (cuTile's CompilerExecutionError) is never a clean
# rejection, even when its diagnostic says "not supported": the front end
# accepted the program and the back end refused what it was given.
_SLICE_INTERNAL = ('passmanager', 'llvm error', "error: '", 'assert', 'check failed',
                   'internalerror', 'segmentation', 'core dumped', 'tvm_kernels.cu', 'ptxas',
                   'illegal', 'mlir', 'compilerexecutionerror')
# ptxas refusing a kernel under the register cap the program asked for
# (cfg_maxnreg: "Insufficient registers (32) to compile instruction") is
# an unsatisfiable configuration, not a defect. TileLang main refuses
# nan_propagate fp16/bf16 max/min/absmax reductions on HIP from the lowering
# ("... is only supported on CUDA targets (requires __hmax_nan/__hmin_nan
# intrinsics)"), raised as a TVM InternalError: a deliberate target check.
_SLICE_TARGET_REJECTIONS = ('not supported in this architecture', 'needs at least one full wavefront',
                            'insufficient registers (', 'is only supported on cuda targets',
                            'requires a cuda target with fp8 mma.sync atoms')
# Compilation targets besides the GPU in use: (vendor, architecture, warp
# size). Hopper and Blackwell reach wgmma, TMA and tcgen05 lowering, Turing
# the pre-cp.async paths, and the AMD targets an entire second backend
# (CDNA wave64 MFMA, RDNA wave32 WMMA).
_SLICE_TARGETS = {'sm75': ('cuda', 75, 32), 'sm80': ('cuda', 80, 32), 'sm90': ('cuda', 90, 32),
                  'sm100': ('cuda', 100, 32), 'sm120': ('cuda', 120, 32), 'gfx90a': ('hip', 'gfx90a', 64),
                  'gfx942': ('hip', 'gfx942', 64), 'gfx950': ('hip', 'gfx950', 64),
                  'gfx1100': ('hip', 'gfx1100', 32)}
# Triton's AMD lowering choices, applied only with an AMD target: buffer
# loads/stores/atomics and their range analysis, block ping-pong, in-thread
# transpose, async copies, the two alternative schedulers, scalarized packed
# float ops, and the occupancy and MFMA shape options. (knobs, options)
_SLICE_AMD = {'none': ({}, {}), 'nobuffer': ({'use_buffer_ops': False}, {}),
              'noatomics': ({'use_buffer_atomics': False}, {}),
              'smallrange': ({'buffer_ops_analyze_small_tensor_range': True}, {}),
              'pingpong': ({'use_block_pingpong': True}, {}), 'transpose': ({'use_in_thread_transpose': True}, {}),
              'async': ({'use_async_copy': True}, {}), 'coexec': ({'use_coexec_scheduler': True}, {}),
              'expert': ({'use_expert_scheduling': True}, {}), 'scalarize': ({'scalarize_packed_fops': True}, {}),
              'waves2': ({}, {'waves_per_eu': 2}), 'nonk16': ({}, {'matrix_instr_nonkdim': 16}),
              'nonk32': ({}, {'matrix_instr_nonkdim': 32}), 'kpack2': ({}, {'kpack': 2})}


def _slice_reject(exc):
    """Mark a clean front-end rejection of an unsupported feature."""
    import sys
    texts, seen = [], exc
    while seen is not None and len(texts) < 4:
        texts.append(f'{type(seen).__name__}: {seen}')
        seen = seen.__cause__ or seen.__context__
    text = '\n'.join(texts).lower()
    # Triton's front end rejects a dtype the target lacks with an assert
    # whose message names the architecture: a clean rejection all the same.
    reason = next((p for p in _SLICE_TARGET_REJECTIONS if p in text), None)
    if reason is None and any(p in text for p in _SLICE_REJECTIONS) and not any(p in text for p in _SLICE_INTERNAL):
        reason = next(p for p in _SLICE_REJECTIONS if p in text)
    if reason is not None:
        print(f'TILESMITH_REJECTED={reason}', file=sys.stderr, flush=True)


def _slice_target(name, backend, amd='none'):
    """Compile every kernel of the harness for target `name` instead of the
    GPU in use. A CUDA target of the GPU's major architecture and no newer
    minor one still executes (an sm_80 binary runs on sm_89); any other
    target is compiled only, through every compiler stage that needs no
    device: Triton to cubin or hsaco, TileLang to CUDA source and an nvcc
    cubin, or to HIP source. `amd` names Triton's AMD lowering choices
    (_SLICE_AMD) for an AMD target. Returns True when kernels are compiled
    only. A cuTile kernel is launched only for the GPU in use and with a
    CUDA 13 driver (r580 and newer); otherwise it is compiled by tileiras to
    a cubin of the target architecture (_slice_cutile_launch)."""
    import sys
    if backend == 'cutile':
        import ctypes
        import torch
        _slice_cutile_toolkit()
        _slice_cutile_features()
        major, minor = torch.cuda.get_device_capability()
        arch = f'sm_{major}{minor}' if name == 'native' else f'sm_{_SLICE_TARGETS[name][1]}'
        version = ctypes.c_int(0)
        try:
            ctypes.CDLL('libcuda.so.1').cuDriverGetVersion(ctypes.byref(version))
        except (OSError, AttributeError):
            pass
        # the GPU in use launches with a CUDA 13 driver, or with an older one
        # through the loader the harness installed before importing cuda.tile
        runs = name == 'native' and (version.value >= 13000 or bool(globals().get('_SLICE_CUTILE_COMPAT')))
        globals()['_SLICE_CUTILE'] = {'arch': arch, 'compile_only': not runs}
        if not runs:
            reason = '' if name != 'native' else f' (driver {version.value // 1000}.{version.value % 1000 // 10})'
            print(f'TILESMITH_TARGET={name}:compile-only{reason}', file=sys.stderr, flush=True)
        return not runs
    if name == 'native':
        return False
    import torch
    kind, arch, warp = _SLICE_TARGETS[name]
    major, minor = torch.cuda.get_device_capability()
    runs = kind == 'cuda' and arch // 10 == major and arch % 10 <= minor
    print(f'TILESMITH_TARGET={name}' + ('' if runs else ':compile-only'), file=sys.stderr, flush=True)
    if kind == 'hip' and arch != 'gfx950':
        # Only gfx950 has OCP fp8; elsewhere the AMD backend lacks most fp8
        # conversions and says so while legalizing tt.fp_to_fp.
        globals()['_SLICE_TARGET_REJECTIONS'] = _SLICE_TARGET_REJECTIONS + ('unsupported conversion from',)
    if backend == 'triton':
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import make_backend
        from triton.runtime.jit import JITFunction
        target = GPUTarget(kind, arch, warp)
        triton.runtime.driver.active.get_current_target = lambda: target
        # Options another vendor's backend lacks (maxnreg on HIP) are dropped.
        known = set(make_backend(target).parse_options({}).__dict__)
        knobs, options = _SLICE_AMD[amd] if kind == 'hip' else ({}, {})
        for knob, value in knobs.items():
            setattr(triton.knobs.amd, knob, value)
        run = JITFunction.run

        def redirected(self, *args, grid, warmup, **kwargs):
            kwargs = {k: v for k, v in dict(kwargs, **options).items() if k in known or k in self.arg_names}
            return run(self, *args, grid=grid, warmup=warmup or not runs, **kwargs)
        JITFunction.run = redirected
        return not runs
    import tilelang
    from tilelang import tvm
    if kind == 'cuda':
        target = {'kind': 'cuda', 'arch': f'sm_{arch}' + ('a' if arch in (90, 100) else '')}
        # nvcc builds sm_90a from CUDA 12.0 and Blackwell from 12.8; with an
        # older toolkit the kernel is lowered only.
        from tilelang.contrib.nvcc import get_cuda_version
        build = tuple(get_cuda_version()[:2]) >= {90: (12, 0), 100: (12, 8), 120: (12, 8)}.get(arch, (11, 0))
    else:
        target = {'kind': 'hip', 'mcpu': arch}
        build = False
    jit = tilelang.jit

    class Lowered:
        """A kernel lowered (and for CUDA, built by nvcc) but never run."""
        def __init__(self, func, configs):
            with tvm.transform.PassContext(opt_level=3, config=configs), tvm.target.Target(target):
                self.artifact = tilelang.lower(func, target=target)
            if build:
                from tilelang.cuda.backend import tilelang_callback_cuda_compile
                tilelang_callback_cuda_compile(self.artifact.kernel_source, self.artifact.target, configs)

        def __call__(self, *args):
            return None

        def get_kernel_source(self):
            return self.artifact.kernel_source

    # a localization probe's jit wrapper merges its pass configurations into
    # every build; lowering for a compile-only target bypasses jit, so it
    # merges through the wrapper's tilesmith_merge instead
    merge = getattr(jit, 'tilesmith_merge', lambda configs: dict(configs or {}))

    def redirected(*args, pass_configs=None, **kwargs):
        if runs:
            return jit(*args, pass_configs=pass_configs, target=target, **kwargs)

        def decorate(fn):
            return lambda *a, **k: Lowered(fn(*a, **k), merge(pass_configs))
        return decorate
    tilelang.jit = redirected
    return not runs


def _slice_cutile_image(cubin):
    """(CUDA 12 image, {kernel: required block}, {kernel: shared bytes moved
    to dynamic shared memory}) of a CUDA 13 cubin for _slice_cutile_compat:
    the ELF header gets the CUDA 12 OSABI (0x33), ABI version (7) and e_flags
    ((sm << 16) | 0x500 | sm for e_flags 0x0600..04 with sm in bits 8-15),
    and every static shared section above 48 KiB is emptied."""
    import struct
    data = bytearray(cubin)
    if data[:4] != b'\x7fELF' or data[7] != 0x41 or data[8] != 8:
        return bytes(data), {}, {}  # not a CUDA 13 cubin: nothing to rewrite
    shoff, = struct.unpack_from('<Q', data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from('<HHH', data, 0x3a)
    names = struct.unpack_from('<IIQQQQIIQQ', data, shoff + shstrndx * shentsize)
    blocks, shared = {}, {}
    for index in range(shnum):
        at = shoff + index * shentsize
        header = struct.unpack_from('<IIQQQQIIQQ', data, at)
        start = names[4] + header[0]
        name = bytes(data[start:data.index(b'\0', start)]).decode(errors='replace')
        if name.startswith('.nv.info.'):
            body, i = bytes(data[header[4]:header[4] + header[5]]), 0
            while i + 4 <= len(body):
                fmt, attr = body[i], body[i + 1]
                if fmt != 4:  # EIFMT_NVAL / BVAL / HVAL: four bytes
                    i += 4
                    continue
                length, = struct.unpack_from('<H', body, i + 2)
                if attr == 0x10 and length == 12:  # EIATTR_REQNTID
                    blocks[name[len('.nv.info.'):]] = struct.unpack_from('<III', body, i + 4)
                i += 4 + length
        elif name.startswith('.nv.shared.') and header[5] > 48 * 1024:
            shared[name[len('.nv.shared.'):]] = header[5]
            struct.pack_into('<Q', data, at + 32, 0)
    sm = (struct.unpack_from('<I', data, 0x30)[0] >> 8) & 0xFF
    data[7], data[8] = 0x33, 7
    struct.pack_into('<I', data, 0x30, (sm << 16) | 0x500 | sm)
    return bytes(data), blocks, shared


def _slice_cutile_compat():
    """Launch cuTile kernels on a CUDA 12 driver (r525-r575), before cuda.tile
    is imported. Returns True when the loader is installed.

    cuTile needs a CUDA 13 driver (r580): its version check refuses older
    ones, and they reject the cubins tileiras writes (CUDA_ERROR_INVALID_IMAGE).
    The CUDA 13 cubin of a supported GPU differs from a CUDA 12 one only where
    this loader rewrites it, inside this process; the driver is unchanged:
      - the ELF header: OSABI 0x41 / ABI version 8 / e_flags 0x0600xx04
        become 0x33 / 7 / 0xxx05xx, xx the SM version;
      - static shared memory: CUDA 13 allocates more than 48 KiB statically;
        such a section is emptied and the same bytes are requested as dynamic
        shared memory at launch, which starts at the same address;
      - the block: cuTile launches with block (1, 1, 1), which a CUDA 13
        driver replaces with the kernel's required block (EIATTR_REQNTID);
        the loader does the replacement.
    cuTile's C extension resolves every driver function through the
    cuGetProcAddress_v2 pointer of cuda.tile._load_libcuda; this function
    installs that module with a resolver that reports a CUDA 13 driver and
    wraps cuLibraryLoadData, cuLibraryGetKernel, cuKernelGetFunction, cuLaunchKernelEx
    and cuLaunchKernel, keeping what it rewrote per library and kernel handle. Set
    TILESMITH_CUTILE_COMPAT=0 to keep cuTile compile-only."""
    import ctypes
    import os
    import struct
    import sys
    import types
    if os.environ.get('TILESMITH_CUTILE_COMPAT', '1') == '0' or 'cuda.tile' in sys.modules:
        return False
    try:
        lib = ctypes.CDLL('libcuda.so.1')
        version = ctypes.c_int(0)
        lib.cuDriverGetVersion(ctypes.byref(version))
        # cuLibraryLoadData needs 12.0, cuFuncGetName 12.3; 13.0 needs nothing
        if not 12030 <= version.value < 13000:
            return False
        real_resolve = lib['cuGetProcAddress_v2']
    except (OSError, AttributeError):
        return False
    real_resolve.restype = ctypes.c_int
    real_resolve.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_uint64,
                             ctypes.c_void_p]
    lib.cuFuncGetName.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_void_p]
    lib.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.cuKernelSetAttribute.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    # What a CUDA 13 driver would launch each kernel with: per loaded library
    # and per kernel handle (one program can load the same kernel name twice,
    # e.g. at two optimization levels, with different shared memory), and by
    # name for handles not seen created (the latest image of the name wins)
    state = {'driver': version.value, 'images': 0, 'block': {}, 'smem': {}, 'libraries': {}, 'handles': {},
             'keep': [], 'real': {}}

    def rewrite(address):
        head = ctypes.string_at(address, 64)
        if head[:4] != b'\x7fELF' or head[7] != 0x41 or head[8] != 8:
            return None
        phoff, shoff = struct.unpack_from('<QQ', head, 0x20)
        phentsize, phnum, shentsize, shnum = struct.unpack_from('<HHHH', head, 0x36)
        size = max(64, phoff + phentsize * phnum, shoff + shentsize * shnum)
        data, blocks, shared = _slice_cutile_image(ctypes.string_at(address, size))
        for name, block in blocks.items():
            state['block'][name] = block
            state['smem'][name] = shared.get(name, 0)
        image = ctypes.create_string_buffer(data, len(data))
        state['keep'].append(image)
        state['images'] += 1
        return ctypes.addressof(image), blocks, shared

    def prepare(function, block, smem):
        """(block, dynamic shared bytes) a CUDA 13 driver would launch with."""
        required, moved = state['handles'].get(function, (None, None))
        if moved is None:
            name = ctypes.c_char_p()
            if lib.cuFuncGetName(ctypes.byref(name), ctypes.c_void_p(function)) != 0 or not name.value:
                return block, smem, 0
            kernel = name.value.decode(errors='replace')
            required, moved = state['block'].get(kernel), state['smem'].get(kernel, 0)
        if tuple(block) == (1, 1, 1) and required is not None:
            block = required
        if moved:
            smem += moved
            rc = lib.cuFuncSetAttribute(ctypes.c_void_p(function), 8, smem)  # MAX_DYNAMIC_SHARED_SIZE_BYTES
            if rc == 400:  # a CUkernel of cuLibraryGetKernel rather than a CUfunction
                device = ctypes.c_int()
                lib.cuCtxGetDevice(ctypes.byref(device))
                rc = lib.cuKernelSetAttribute(8, smem, ctypes.c_void_p(function), device)
            if rc:
                return block, smem, rc
        return block, smem, 0

    class Config(ctypes.Structure):
        _fields_ = [('gx', ctypes.c_uint), ('gy', ctypes.c_uint), ('gz', ctypes.c_uint), ('bx', ctypes.c_uint),
                    ('by', ctypes.c_uint), ('bz', ctypes.c_uint), ('smem', ctypes.c_uint),
                    ('stream', ctypes.c_void_p), ('attrs', ctypes.c_void_p), ('nattrs', ctypes.c_uint)]
    resolve_t = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int,
                                 ctypes.c_uint64, ctypes.c_void_p)
    version_t = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_int))
    load_t = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_void_p,
                              ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint)
    launch_ex_t = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(Config), ctypes.c_void_p,
                                   ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p))
    launch_t = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p,
                                ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p))
    get_kernel_t = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p)
    get_function_t = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p)

    @version_t
    def hooked_driver_version(out):
        out[0] = 13040  # the CUDA release of the cuda-tile[tileiras] toolkit
        return 0

    @load_t
    def hooked_library_load(library, code, jit_options, jit_values, njit, options, values, count):
        rewritten = rewrite(code)
        if rewritten is not None:
            code = rewritten[0]
        rc = state['real'][b'cuLibraryLoadData'](library, code, jit_options, jit_values, njit, options, values,
                                                 count)
        if rc == 0 and rewritten is not None and library and library[0]:
            state['libraries'][library[0]] = rewritten[1:]
        return rc

    @get_kernel_t
    def hooked_get_kernel(kernel, library, name):
        rc = state['real'][b'cuLibraryGetKernel'](kernel, library, name)
        if rc == 0 and library in state['libraries'] and kernel and kernel[0]:
            blocks, shared = state['libraries'][library]
            key = (name or b'').decode(errors='replace')
            state['handles'][kernel[0]] = (blocks.get(key), shared.get(key, 0))
        return rc

    @get_function_t
    def hooked_get_function(function, kernel):
        rc = state['real'][b'cuKernelGetFunction'](function, kernel)
        if rc == 0 and kernel in state['handles'] and function and function[0]:
            state['handles'][function[0]] = state['handles'][kernel]
        return rc

    @launch_ex_t
    def hooked_launch_ex(config, function, params, extra):
        c = config[0]
        block, smem, rc = prepare(function, (c.bx, c.by, c.bz), c.smem)
        if rc:
            return rc
        (c.bx, c.by, c.bz), c.smem = block, smem
        return state['real'][b'cuLaunchKernelEx'](config, function, params, extra)

    @launch_t
    def hooked_launch(function, gx, gy, gz, bx, by, bz, smem, stream, params, extra):
        (bx, by, bz), smem, rc = prepare(function, (bx, by, bz), smem)
        if rc:
            return rc
        return state['real'][b'cuLaunchKernel'](function, gx, gy, gz, bx, by, bz, smem, stream, params, extra)
    hooks = {b'cuDriverGetVersion': (hooked_driver_version, None), b'cuLibraryLoadData': (hooked_library_load, load_t),
             b'cuLibraryGetKernel': (hooked_get_kernel, get_kernel_t),
             b'cuKernelGetFunction': (hooked_get_function, get_function_t),
             b'cuLaunchKernelEx': (hooked_launch_ex, launch_ex_t), b'cuLaunchKernel': (hooked_launch, launch_t)}

    @resolve_t
    def hooked_resolve(symbol, pointer, cuda_version, flags, status):
        rc = real_resolve(symbol, pointer, min(cuda_version, version.value), flags, status)
        if rc == 0 and symbol in hooks:
            hook, prototype = hooks[symbol]
            if prototype is not None:
                state['real'][symbol] = prototype(pointer[0])
            pointer[0] = ctypes.cast(hook, ctypes.c_void_p)
        return rc
    state['hooks'] = (hooked_resolve, hooks, Config)
    module = types.ModuleType('cuda.tile._load_libcuda')
    module.cuGetProcAddress_v2_ptrptr = ctypes.addressof(hooked_resolve)
    module._tilesmith_state = state
    sys.modules['cuda.tile._load_libcuda'] = module
    globals()['_SLICE_CUTILE_COMPAT'] = state
    print(f'TILESMITH_CUTILE_COMPAT=driver {version.value}', file=sys.stderr, flush=True)
    return True


def _slice_cutile_toolkit():
    """Let cuTile find the tileiras of cuda-tile[tileiras] (the nvidia.cu13
    pip packages). In a venv that inherits a site whose `nvidia` is a regular
    package (it has an __init__.py), `import nvidia.cu13` searches only that
    site, so cuTile reports tileiras missing; extending nvidia.__path__ with
    every sys.path entry that holds nvidia/cu13 fixes the lookup. A namespace
    `nvidia` already spans every entry and is left alone."""
    import os
    import sys
    try:
        import nvidia
    except ImportError:
        return
    path = getattr(nvidia, '__path__', None)
    if not isinstance(path, list):
        return
    for entry in sys.path:
        candidate = os.path.join(entry or '.', 'nvidia')
        if os.path.isdir(os.path.join(candidate, 'cu13')) and candidate not in path:
            path.append(candidate)


def _slice_cutile_features():
    """Record what cuTile's compilation of every kernel did, as lowering
    features for the scheduler's coverage feedback (cuTile has no PTX or
    TTGIR to read): the Tile IR operations, their element types and the
    memory, padding, rounding and hint attributes the front end emitted
    (disassembled from the bytecode tileiras compiles), and tileiras's
    optimization remarks (TMA selected or why not, the load and store
    instructions chosen, tensor cores or FMA, default hints). Wraps
    cuda.tile._compile.compile_cubin; a failure to read either source never
    affects the compilation. cuTile itself asks for the remarks whenever its
    disk cache is on, so the tileiras command line stays the same."""
    import re
    import sys
    from pathlib import Path
    try:
        from cuda.tile import _compile
    except Exception:
        return
    features = globals().setdefault('_SLICE_CUTILE_FEATURES', set())
    if getattr(_compile.compile_cubin, '_tilesmith', False):
        return
    original = _compile.compile_cubin
    op_line = re.compile(r'^\s*(?:%[%\w#:, ]*=\s*)?([a-z_][a-z0-9_]*)\b')
    attributes = re.compile(r'\b(padding_value = \w+|rounding<\w+>|rounding_mode = \w+|flush_to_zero|'
                            r'latency = \d+|allow_tma = \w+|div_by<\d+>|bounded<[^>]*>|'
                            r'(?<=load_view_tko )\w+|(?<=store_view_tko )\w+|'
                            r'(?:weak|relaxed|acquire|release|acq_rel)(?= )|(?:device|sys|block)(?=\b scope))')
    element = re.compile(r'tile<(?:[\dx?]+x)?((?:ptr<)?[a-z]+\d*[a-z0-9]*)')

    def record_ir(text):
        for line in text.splitlines():
            found = op_line.match(line)
            if not found or found.group(1) in ('entry', 'return'):
                continue
            op = found.group(1)
            features.add('tileir:' + op)
            signature = line.split(' : ', 1)[1] if ' : ' in line else ''
            results = element.findall(signature.rsplit('->', 1)[-1]) if '->' in signature else []
            types = results or element.findall(signature.rsplit('->', 1)[0])
            if types and op not in ('constant', 'assume', 'make_tensor_view', 'make_partition_view', 'reshape',
                                    'broadcast', 'make_token'):
                features.add(f'tileir:{op}:{results[-1] if results else types[0]}')
            for attribute in attributes.findall(line):
                features.add(f'tileir:{op}:' + re.sub(r'\d+', '#', attribute.replace(' ', '').replace(',', '/')))

    def record_remarks(text):
        for block in text.split('--- !')[1:]:
            kind = block.split('\n', 1)[0].strip()
            name = re.search(r'^Name:\s*(\S+)', block, re.M)
            if not name:
                continue
            detail = re.search(r"^\s*- (?:Instruction|Shape):\s*'?([^'\n]+)", block, re.M)
            reason = re.search(r"^\s*- Reason:\s*'?(?:loc\([^)]*\):\s*)?([^'\n]+)", block, re.M)
            text_ = (detail or reason)
            features.add(f'remark:{kind}:{name.group(1)}' + (':' + re.sub(r'\d+', '#', text_.group(1).strip())
                                                             .replace(',', '/') if text_ else ''))

    disassembled = set()

    def disassemble(data, preview_features):
        data = bytes(data)
        if hash(data) in disassembled:
            return
        disassembled.add(hash(data))
        try:
            record_ir(_compile._bytecode_to_mlir_text(data, preview_features=preview_features))
        except Exception as exc:
            features.add('tileir:unavailable')
            print(f'TILESMITH_TILEIR_UNAVAILABLE={type(exc).__name__}', file=sys.stderr, flush=True)

    key_original = getattr(_compile, 'cache_key', None)
    if callable(key_original):
        def cache_key(*args, **kwargs):
            # cuTile looks its disk cache up before running tileiras, and a
            # hit skips compile_cubin: read the Tile IR from the key's bytecode
            data = next((a for a in args if isinstance(a, (bytes, bytearray, memoryview))), None)
            if data is not None:
                disassemble(data, kwargs.get('preview_features') or ())
            return key_original(*args, **kwargs)
        _compile.cache_key = cache_key

    def compile_cubin(fname_bytecode, compiler_options, sm_arch, timeout_sec=None, remarks_output_file=None,
                      preview_features=(), linker_inputs=()):
        try:
            disassemble(Path(fname_bytecode).read_bytes(), preview_features)
        except Exception as exc:
            features.add('tileir:unavailable')
            print(f'TILESMITH_TILEIR_UNAVAILABLE={type(exc).__name__}', file=sys.stderr, flush=True)
        result = original(fname_bytecode, compiler_options, sm_arch, timeout_sec,
                          remarks_output_file, preview_features, linker_inputs)
        try:
            if remarks_output_file is not None:
                record_remarks(Path(remarks_output_file).read_text(errors='replace'))
        except Exception:
            pass
        return result
    compile_cubin._tilesmith = True
    _compile.compile_cubin = compile_cubin


def _slice_edge(kernel, grid, args, options, case):
    """Compile a boundary-case kernel of the edge slice. A clean front-end
    rejection (a cuda.tile TileError that is not an internal error) or a
    compilation passes and is recorded as a feature; an internal error, a
    tileiras failure or any other exception propagates as a failure."""
    import sys
    import cuda.tile as ct
    features = globals().setdefault('_SLICE_CUTILE_FEATURES', set())
    try:
        _slice_cutile_launch(kernel, grid, args, dict(options, compile_only=1))
    except ct.TileError as exc:
        if isinstance(exc, ct.TileInternalError):
            raise
        first = (str(exc).strip().splitlines() or [''])[0][:200]
        features.add(f'edge:{case}:rejected:{type(exc).__name__}')
        print(f'TILESMITH_EDGE={case}:rejected:{type(exc).__name__}: {first}', file=sys.stderr, flush=True)
        return
    features.add(f'edge:{case}:compiled')
    print(f'TILESMITH_EDGE={case}:compiled', file=sys.stderr, flush=True)


def _slice_cutile_launch(kernel, grid, args, options):
    """Launch a cuTile kernel, or compile it only (an older driver or a
    foreign target, see _slice_target): tileiras builds a cubin for the
    target architecture from a signature of the actual arguments. The
    `static` option makes their shapes and strides compile-time constants;
    otherwise they are runtime values, as for a launch. A localization
    probe may force the optimization level (TILESMITH_CUTILE_OPT_LEVEL)."""
    import os
    import sys
    import cuda.tile as ct
    state = globals().get('_SLICE_CUTILE') or {}
    hints = {k: options[k] for k in ('opt_level', 'occupancy', 'num_ctas', 'num_worker_warps') if k in options}
    if os.environ.get('TILESMITH_CUTILE_OPT_LEVEL'):
        hints['opt_level'] = int(os.environ['TILESMITH_CUTILE_OPT_LEVEL'])
    try:
        _slice_cutile_build(kernel, grid, args, options, hints, state)
    except Exception as exc:
        # A Python exception escaping cuTile's own code (not one of its
        # TileErrors) is a front-end crash, whatever its type.
        import traceback
        frames = traceback.extract_tb(exc.__traceback__)
        if (not isinstance(exc, getattr(ct, 'TileError', ())) and frames
                and '/cuda/tile/' in frames[-1].filename.replace('\\', '/')):
            print(f'TILESMITH_CUTILE_CRASH={type(exc).__name__}', file=sys.stderr, flush=True)
        raise


def _slice_cutile_build(kernel, grid, args, options, hints, state):
    """Launch the kernel with ct.launch, or compile it for the target only
    (see _slice_cutile_launch)."""
    import io
    import torch
    import cuda.tile as ct
    kern = kernel.replace_hints(**hints) if hints else kernel
    if not state.get('compile_only') and not options.get('compile_only'):
        ct.launch(torch.cuda.current_stream(), grid, kern, tuple(args))
        return
    from cuda.tile.compilation import ArrayConstraint, CallingConvention, KernelSignature, export_kernel
    try:
        from cuda.tile.compilation import ScalarConstraint
    except ImportError:   # a scalar is then exported as its constant value
        ScalarConstraint = None
    import inspect
    names = {'bool': 'bool_'}
    static = bool(options.get('static'))
    parameters = []
    # an array annotated ct.IndexedWithInt64 is exported with 64-bit indices
    function = getattr(kernel, '_pyfunc', None)
    annotations = getattr(function, '__annotations__', None) or {}
    try:
        argument_names = list(inspect.signature(function).parameters) if function is not None else []
    except (TypeError, ValueError):
        argument_names = []
    for position, arg in enumerate(args):
        wide = (position < len(argument_names)
                and annotations.get(argument_names[position]) is getattr(ct, 'IndexedWithInt64', object()))
        if isinstance(arg, torch.Tensor):
            align = 16
            while align > 1 and arg.data_ptr() % align:
                align //= 2
            dtype = str(arg.dtype).replace('torch.', '')
            parameters.append(ArrayConstraint(
                getattr(ct, names.get(dtype, dtype)), arg.dim(), index_dtype=ct.int64 if wide else ct.int32,
                stride_lower_bound_incl=0,
                alias_groups=(), may_alias_internally=False,
                stride_constant=list(arg.stride()) if static else None,
                shape_constant=list(arg.shape) if static else None, base_addr_divisible_by=align))
        elif (ScalarConstraint is not None and isinstance(arg, (bool, int, float))
              and position < len(argument_names) and argument_names[position] not in annotations):
            # An unannotated scalar is a runtime parameter of ct.launch (pyfront's N): export it
            # as one, not as the constant its value would fold into (ct.Constant ones stay constants).
            parameters.append(ScalarConstraint(ct.bool_ if isinstance(arg, bool)
                                               else ct.int32 if isinstance(arg, int) else ct.float32))
        else:
            parameters.append(arg)
    signature = KernelSignature(parameters, CallingConvention.cutile_python_v2())
    export_kernel(kern, [signature], io.BytesIO(), gpu_code=state.get('arch', 'sm_89'), output_format='cubin')


HELPERS = (_slice_values, _slice_sparse, _slice_storage, _slice_cast, _slice_step, _slice_output, _slice_bits,
           _slice_compare, _slice_reject, _slice_round, _slice_round_values, _slice_fround, _slice_fsqrt,
           _slice_fnext, _slice_int_range, _slice_wrap, _slice_mvalues, _slice_meval, _slice_tensor,
           _slice_values_of, _slice_ftz, _slice_mcheck, _slice_lowering, _slice_target, _slice_cutile_toolkit,
           _slice_cutile_features, _slice_edge, _slice_cutile_launch, _slice_cutile_build)
# The first lines of a cuTile harness: the compatibility loader must be in
# place before cuda.tile is imported (see _slice_cutile_compat).
CUTILE_IMPORT = '\n'.join([inspect.getsource(_slice_cutile_image), '', inspect.getsource(_slice_cutile_compat),
                            '', '_slice_cutile_compat()',
                            'import cuda.tile as ct'])
SOURCES = '\n\n'.join([f'_SLICE_REJECTIONS = {_SLICE_REJECTIONS!r}', f'_SLICE_INTERNAL = {_SLICE_INTERNAL!r}',
                        f'_SLICE_TARGET_REJECTIONS = {_SLICE_TARGET_REJECTIONS!r}',
                        f'_SLICE_TARGETS = {_SLICE_TARGETS!r}', f'_SLICE_AMD = {_SLICE_AMD!r}', f'_SLICE_FORMATS = {_SLICE_FORMATS!r}']
                       + [inspect.getsource(fn) for fn in HELPERS])
