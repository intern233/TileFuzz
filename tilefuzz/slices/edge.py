"""Edge: programs at the boundary of cuTile's front-end rules (cuTile only).

Every other slice legalizes away what a DSL rejects, so its front end only
ever sees valid programs and its error paths go untested. This slice does
the opposite: each case is a small kernel that breaks one documented rule
or sits right at it (non-power-of-two or empty tiles, mismatched shapes,
ranks and axes, implicit promotions cuTile refuses, bitwise operations on
floats or on mixed widths, fp8 below sm_90, rounding modes a conversion
does not take, mma operand and accumulator mismatches, out-of-range tile
indices and block axes, extreme hints).

The oracle is robustness, not values: the kernel is only compiled. A clean
rejection -- a cuda.tile TileError that is not an internal error -- or a
successful compilation passes. An internal error, a tileiras failure, a
Python exception escaping cuTile's own code, or a crash is a failure: a
compiler should report an invalid program, not break on it (cf. the
robustness oracles of Csmith-style compiler fuzzing). The outcome of every
case (compiled, or the rejecting exception's class) is a lowering feature,
so the scheduler sees which rules a target enforces.
"""
from .base import CUTILE_OPT_LEVELS, Slice, legalize_cutile_configs, pair_variants
from .dtypes import DTYPES

# dtypes of the arrays a case loads (when the case uses the dt knob)
EDGE_DTYPES = ('f32', 'f16', 'bf16', 'f64', 'i32', 'i16', 'i8', 'i64', 'u8')

# case -> (arrays as (name, shape, dtype or 'dt'), kernel body). Shapes and
# bodies may use {n} (32 or 64), {h} (n // 2) and {t} (the dt's ct dtype).
CASES = {
    'tile_npow2': ([('X', ('{n}',), 'dt'), ('OUT', ('{n}',), 'dt')], [
        'v = ct.load(X, index=(0,), shape=({n} + {h},), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0,), tile=v)']),
    'tile_empty': ([('X', ('{n}',), 'dt'), ('OUT', ('{n}',), 'dt')], [
        'v = ct.load(X, index=(0,), shape=(0,), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0,), tile=v)']),
    'full_npow2': ([('OUT', ('{n}',), 'dt')], [
        'ct.store(OUT, index=(0,), tile=ct.full(({n} + 1,), 0, {t}))']),
    'broadcast_mismatch': ([('X', ('{n}',), 'dt'), ('Y', ('{n}',), 'dt'), ('OUT', ('{n}',), 'dt')], [
        'v = ct.load(X, index=(0,), shape=({n},), padding_mode=ct.PaddingMode.ZERO)',
        'w = ct.load(Y, index=(0,), shape=({h},), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0,), tile=v + w)']),
    'reshape_size': ([('X', ('{n}',), 'dt'), ('OUT', ('3', '{n}'), 'dt')], [
        'v = ct.load(X, index=(0,), shape=({n},), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0, 0), tile=ct.reshape(v, (3, {n})))']),
    'permute_repeat': ([('X', ('16', '{n}'), 'dt'), ('OUT', ('16', '{n}'), 'dt')], [
        'v = ct.load(X, index=(0, 0), shape=(16, {n}), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0, 0), tile=ct.permute(v, (0, 0)))']),
    'reduce_axis_oob': ([('X', ('{n}',), 'dt'), ('OUT', ('1',), 'dt')], [
        'v = ct.load(X, index=(0,), shape=({n},), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0,), tile=ct.reshape(ct.sum(v, axis=2), (1,)))']),
    'scan_axis_oob': ([('X', ('{n}',), 'dt'), ('OUT', ('{n}',), 'dt')], [
        'v = ct.load(X, index=(0,), shape=({n},), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0,), tile=ct.cumsum(v, axis=-2))']),
    'index_rank': ([('X', ('{n}',), 'dt'), ('OUT', ('{n}',), 'dt')], [
        'v = ct.load(X, index=(0, 0), shape=({n},), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0,), tile=v)']),
    'shape_rank': ([('X', ('16', '{n}'), 'dt'), ('OUT', ('16', '{n}'), 'dt')], [
        'v = ct.load(X, index=(0, 0), shape=({n},), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0, 0), tile=v)']),
    'store_rank': ([('X', ('{n}',), 'dt'), ('OUT', ('16', '{n}'), 'dt')], [
        'v = ct.load(X, index=(0,), shape=({n},), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0,), tile=v)']),
    'index_negative': ([('X', ('{n}',), 'dt'), ('OUT', ('{n}',), 'dt')], [
        'v = ct.load(X, index=(-1,), shape=({n},), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0,), tile=v)']),
    'bid_axis_oob': ([('X', ('{n}',), 'dt'), ('OUT', ('{n}',), 'dt')], [
        'v = ct.load(X, index=(ct.bid(3),), shape=({n},), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0,), tile=v)']),
    'cat_mismatch': ([('X', ('16', '{n}'), 'dt'), ('OUT', ('32', '{n}'), 'dt')], [
        'a = ct.load(X, index=(0, 0), shape=(16, {n}), padding_mode=ct.PaddingMode.ZERO)',
        'b = ct.load(X, index=(0, 0), shape=(16, {h}), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0, 0), tile=ct.cat((a, b), 0))']),
    'extract_oob': ([('X', ('{n}',), 'dt'), ('OUT', ('4',), 'dt')], [
        'v = ct.load(X, index=(0,), shape=({n},), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0,), tile=ct.extract(v, ({n},), (4,)))']),
    'latency_extreme': ([('X', ('{n}',), 'dt'), ('OUT', ('{n}',), 'dt')], [
        'v = ct.load(X, index=(0,), shape=({n},), padding_mode=ct.PaddingMode.ZERO, latency=-3)',
        'ct.store(OUT, index=(0,), tile=v)']),
    'mix_signed_unsigned': ([('X', ('{n}',), 'i8'), ('Y', ('{n}',), 'u8'), ('OUT', ('{n}',), 'i16')], [
        'v = ct.load(X, index=(0,), shape=({n},), padding_mode=ct.PaddingMode.ZERO)',
        'w = ct.load(Y, index=(0,), shape=({n},), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0,), tile=ct.astype(v + w, ct.int16))']),
    'mix_f16_bf16': ([('X', ('{n}',), 'f16'), ('Y', ('{n}',), 'bf16'), ('OUT', ('{n}',), 'f32')], [
        'v = ct.load(X, index=(0,), shape=({n},), padding_mode=ct.PaddingMode.ZERO)',
        'w = ct.load(Y, index=(0,), shape=({n},), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0,), tile=ct.astype(v * w, ct.float32))']),
    'bitwise_float': ([('X', ('{n}',), 'f32'), ('OUT', ('{n}',), 'f32')], [
        'v = ct.load(X, index=(0,), shape=({n},), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0,), tile=v & v)']),
    'bitwise_widths': ([('X', ('{n}',), 'i32'), ('Y', ('{n}',), 'i64'), ('OUT', ('{n}',), 'i64')], [
        'v = ct.load(X, index=(0,), shape=({n},), padding_mode=ct.PaddingMode.ZERO)',
        'w = ct.load(Y, index=(0,), shape=({n},), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0,), tile=ct.astype(v ^ w, ct.int64))']),
    'shift_width': ([('X', ('{n}',), 'i32'), ('OUT', ('{n}',), 'i32')], [
        'v = ct.load(X, index=(0,), shape=({n},), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0,), tile=v << 40)']),
    'where_dtypes': ([('X', ('{n}',), 'f32'), ('OUT', ('{n}',), 'f32')], [
        'v = ct.load(X, index=(0,), shape=({n},), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0,), tile=ct.where(v > 0, v, ct.astype(v, ct.float16)))']),
    'fp8_convert': ([('X', ('{n}',), 'f32'), ('OUT', ('{n}',), 'f32')], [
        'v = ct.load(X, index=(0,), shape=({n},), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0,), tile=ct.astype(ct.astype(v, ct.float8_e4m3fn), ct.float32))']),
    'round_float_to_int_ra': ([('X', ('{n}',), 'f32'), ('OUT', ('{n}',), 'i32')], [
        'v = ct.load(X, index=(0,), shape=({n},), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0,), tile=ct.astype(v, ct.int32, rounding_mode=ct.RoundingMode.RA))']),
    'round_int_to_int': ([('X', ('{n}',), 'i64'), ('OUT', ('{n}',), 'i8')], [
        'v = ct.load(X, index=(0,), shape=({n},), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0,), tile=ct.astype(v, ct.int8, rounding_mode=ct.RoundingMode.RZ))']),
    'truediv_int_rn': ([('X', ('{n}',), 'i32'), ('Y', ('{n}',), 'i32'), ('OUT', ('{n}',), 'f32')], [
        'v = ct.load(X, index=(0,), shape=({n},), padding_mode=ct.PaddingMode.ZERO)',
        'w = ct.load(Y, index=(0,), shape=({n},), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0,), tile=ct.astype(ct.truediv(v, w, rounding_mode=ct.RoundingMode.RN), ct.float32))']),
    'arange_float': ([('OUT', ('{n}',), 'f32')], [
        'ct.store(OUT, index=(0,), tile=ct.arange({n}, dtype=ct.float32))']),
    'gather_float_index': ([('X', ('{n}',), 'dt'), ('OUT', ('{n}',), 'dt')], [
        'ct.store(OUT, index=(0,), tile=ct.gather(X, ct.full(({n},), 1.5, ct.float32)))']),
    'mma_dtype_mix': ([('A', ('16', '16'), 'f16'), ('B', ('16', '16'), 'bf16'), ('OUT', ('16', '16'), 'f32')], [
        'a = ct.load(A, index=(0, 0), shape=(16, 16), padding_mode=ct.PaddingMode.ZERO)',
        'b = ct.load(B, index=(0, 0), shape=(16, 16), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0, 0), tile=ct.mma(a, b, ct.full((16, 16), 0, ct.float32)))']),
    'mma_shape_mismatch': ([('A', ('16', '32'), 'dt'), ('B', ('16', '16'), 'dt'), ('OUT', ('16', '16'), 'f32')], [
        'a = ct.load(A, index=(0, 0), shape=(16, 32), padding_mode=ct.PaddingMode.ZERO)',
        'b = ct.load(B, index=(0, 0), shape=(16, 16), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0, 0), tile=ct.mma(a, b, ct.full((16, 16), 0, ct.float32)))']),
    'mma_accumulator': ([('A', ('16', '16'), 'dt'), ('B', ('16', '16'), 'dt'), ('OUT', ('16', '16'), 'f32')], [
        'a = ct.load(A, index=(0, 0), shape=(16, 16), padding_mode=ct.PaddingMode.ZERO)',
        'b = ct.load(B, index=(0, 0), shape=(16, 16), padding_mode=ct.PaddingMode.ZERO)',
        'ct.store(OUT, index=(0, 0), tile=ct.astype(ct.mma(a, b, ct.full((16, 16), 0, ct.int32)), ct.float32))']),
    'mma_fp8': ([('A', ('16', '32'), 'f16'), ('B', ('32', '16'), 'f16'), ('OUT', ('16', '16'), 'f32')], [
        'a = ct.astype(ct.load(A, index=(0, 0), shape=(16, 32), padding_mode=ct.PaddingMode.ZERO), ct.float8_e4m3fn)',
        'b = ct.astype(ct.load(B, index=(0, 0), shape=(32, 16), padding_mode=ct.PaddingMode.ZERO), ct.float8_e4m3fn)',
        'ct.store(OUT, index=(0, 0), tile=ct.mma(a, b, ct.full((16, 16), 0, ct.float32)))']),
}
# cases whose arrays take the dt knob (the others fix their dtypes)
USES_DT = tuple(case for case, (arrays, _) in CASES.items() if any(dt == 'dt' for _, _, dt in arrays))


class EdgeSlice(Slice):
    name = 'edge'
    backends = ('cutile',)

    def space(self, backend):
        space = {'case': tuple(CASES), 'dt': EDGE_DTYPES, 'n': (32, 64), 'pair': (0, 1),
                 'opt': CUTILE_OPT_LEVELS, 'opt2': CUTILE_OPT_LEVELS}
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
        if params['case'] not in USES_DT:
            params['dt'] = EDGE_DTYPES[0]
        legalize_cutile_configs(params)
        pair_variants(params, backend)
        return {'backend': backend}

    def arrays(self, params):
        n = params['n']
        arrays, _ = CASES[params['case']]
        result = []
        for name, shape, dtype in arrays:
            dims = tuple(int(d.format(n=n, h=n // 2)) for d in shape)
            result.append((name, dims, params['dt'] if dtype == 'dt' else dtype))
        return result

    def kernel_text(self, params):
        n = params['n']
        _, body = CASES[params['case']]
        names = ', '.join(name for name, _, _ in self.arrays(params))
        t = DTYPES[params['dt']].cutile
        return '\n'.join(['@ct.kernel', f'def kernel({names}):']
                         + ['    ' + line.format(n=n, h=n // 2, t=t) for line in body])

    def emit(self, program, config):
        params = dict(program.params)
        self.legalize(params, program.backend)
        if params != program.params:
            raise ValueError('slice program parameters are not legalized')
        from .base import IMPORTS
        from .runtime import SOURCES
        arrays = ', '.join(f'torch.zeros({shape!r}, dtype=torch.{DTYPES[dt].torch}, device="cuda")'
                           for _, shape, dt in self.arrays(params))
        lines = [
            'import sys', 'import torch', IMPORTS['cutile'], '', SOURCES, '',
            f'CASE = {params["case"]!r}', '', self.kernel_text(params), '',
            'def main():',
            f"    _slice_target({params.get('cfg_target', 'native')!r}, 'cutile', 'none')",
            f'    arrays = ({arrays},)',
            f'    for label, options in {self.variants(params, program.backend)!r}:',
            "        print(f'TILESMITH_STAGE=compile:{label}', file=sys.stderr, flush=True)",
            '        _slice_edge(kernel, (1, 1, 1), arrays, options, CASE)',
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
        return self.kernel_text(params)

    def reference(self, params, plan):
        return ''
