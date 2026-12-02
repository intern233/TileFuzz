"""Block-scaled matrix multiplication: tl.dot_scaled (Triton only).

Microscaling (MX) formats store a matrix in a narrow element type (fp8
e4m3/e5m2, or fp4 e2m1 packed two per byte along K) with one e8m0 scale
(a power of two, biased by 127) per 32 consecutive K elements of a row of
A or a column of B. Triton main lowers tl.dot_scaled natively on Blackwell
(tcgen05 MX MMA) and gfx950, and elsewhere decomposes it into an upcast,
the scaling and a plain dot; the 2026 main branch keeps changing both paths
(dot-scaled decomposition, warp-specialized MX pipelines), and no other
slice reaches them.

A program multiplies an (m x K) by a (K x n) operand, K = k * kloop, in a
K loop that accumulates in float32, one program per m-row block. Element
values are small integers and scale exponents lie in [-2, 2], so every
product and partial sum is a multiple of 1/16 below 2**14: the float64
reference is exact in float32 and outputs are compared bit for bit.
bf16/fp16 operands take no scale (Triton accepts none for them).
"""
from .base import GUARD, IMPORTS, Slice, launch_options

FORMATS = ('e4m3', 'e5m2', 'e2m1', 'bf16', 'fp16')
TORCH = {'e4m3': 'float8_e4m3fn', 'e5m2': 'float8_e5m2', 'bf16': 'bfloat16', 'fp16': 'float16', 'e2m1': 'uint8'}
SCALED = ('e4m3', 'e5m2', 'e2m1')
GROUP = 32  # K elements per e8m0 scale
NO_E4M3 = ('sm80',)  # CUDA targets below sm_89 in the slice target pool


class ScaledSlice(Slice):
    name = 'scaled'
    backends = ('triton',)
    SIMPLEST = {'fa': 'e4m3', 'fb': 'e4m3', 'kloop': 1, 'acc': 'arg', 'fast': 0, 'sa': 1, 'sb': 1}

    def space(self, backend):
        space = {'fa': FORMATS, 'fb': FORMATS, 'm': (32, 64, 16, 128), 'n': (32, 64, 16, 128),
                 'k': (64, 32, 128), 'kloop': (1, 2, 4), 'blocks': (1, 2), 'sa': (1, 0), 'sb': (1, 0),
                 'values': ('small', 'unit'), 'acc': ('arg', 'plus'), 'fast': (0, 1),
                 'warps': (4, 1, 2, 8), 'stages': (1, 2, 3)}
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
        if params.get('cfg_target') in NO_E4M3:
            # Triton rejects fp8e4nv up front below sm_89 ("type fp8e4nv not
            # supported in this architecture"); keep the slot fp8 with e5m2
            for fmt in ('fa', 'fb'):
                if params[fmt] == 'e4m3':
                    params[fmt] = 'e5m2'
        if params['fa'] not in SCALED:
            params['sa'] = 0
        if params['fb'] not in SCALED:
            params['sb'] = 0
        mag = 1 if params['values'] == 'unit' else 2
        ktot = params['k'] * params['kloop']
        # |sum| <= K * mag**2 * 4 * 4 with exponents in [-2, 2]: below 2**14 for K <= 512
        bound = ktot * mag * mag * 16
        return {'backend': backend, 'm': params['m'] * params['blocks'], 'n': params['n'], 'k': ktot,
                'bound': bound, 'mag': mag, 'out_dt': 'f32', 'pre': [], 'post': [], 'semantics': 'floor'}

    def variants(self, params, backend):
        return [(f"w{params['warps']}", {'num_warps': params['warps'], **launch_options(params, backend)})]

    def plan_data(self, params, plan):
        return {'fa': params['fa'], 'fb': params['fb'], 'sa': params['sa'], 'sb': params['sb'],
                'm': plan['m'], 'n': plan['n'], 'k': plan['k']}

    def kernel_source(self, params, plan, backend):
        return self.triton_kernel(params, plan)

    def triton_kernel(self, params, plan):
        m, n, k, kloop = params['m'], params['n'], params['k'], params['kloop']
        ktot = plan['k']
        fa, fb = params['fa'], params['fb']
        ka = k // 2 if fa == 'e2m1' else k   # stored K extent of one chunk (e2m1: two per byte)
        kb = k // 2 if fb == 'e2m1' else k
        sa_cols, groups = ktot // GROUP, k // GROUP
        fast = ', fast_math=True' if params['fast'] else ''
        body = [f'rows = tl.program_id(0) * {m} + tl.arange(0, {m})', f'rn = tl.arange(0, {n})',
                f'acc = tl.zeros(({m}, {n}), dtype=tl.float32)',
                f'for kk in tl.range(0, {kloop}, num_stages={params["stages"]}):',
                f'    ka = kk * {ka} + tl.arange(0, {ka})',
                f'    kb = kk * {kb} + tl.arange(0, {kb})',
                f'    a = tl.load(A + rows[:, None] * {ktot * ka // k} + ka[None, :])',
                f'    b = tl.load(B + kb[:, None] * {n} + rn[None, :])']
        if params['sa']:
            body.append(f'    sa = tl.load(SA + rows[:, None] * {sa_cols} + kk * {groups} + tl.arange(0, {groups})[None, :])')
        else:
            body.append('    sa = None')
        if params['sb']:
            body.append(f'    sb = tl.load(SB + rn[:, None] * {sa_cols} + kk * {groups} + tl.arange(0, {groups})[None, :])')
        else:
            body.append('    sb = None')
        call = f'tl.dot_scaled(a, sa, "{fa}", b, sb, "{fb}"{{acc}}{fast}, out_dtype=tl.float32)'
        if params['acc'] == 'arg':
            body.append('    acc = ' + call.format(acc=', acc=acc'))
        else:
            body.append('    acc = acc + ' + call.format(acc=''))
        body.append(f'tl.store(O + rows[:, None] * {n} + rn[None, :], acc)')
        return '\n'.join(['@triton.jit', 'def kernel(A, SA, B, SB, O):'] + ['    ' + line for line in body] + [
            '', '', 'def launch(A, SA, B, SB, out, options):',
            f"    kernel[({params['blocks']},)](A, SA, B, SB, out, **options)"])

    def emit(self, program, config):
        params = dict(program.params)
        plan = self.legalize(params, program.backend)
        if params != program.params:
            raise ValueError('slice program parameters are not legalized')
        from .runtime import SOURCES
        seed = config.input_seed if config is not None else 0
        m, n, k, mag = plan['m'], plan['n'], plan['k'], plan['mag']
        lines = [
            'import sys', 'import torch', IMPORTS['triton'], '', SOURCES, '',
            f'PLAN = {self.plan_data(params, plan)!r}', '', self.triton_kernel(params, plan), '',
            HELPERS, '',
            'def main():',
            f'    seed = {seed!r}',
            f"    compile_only = _slice_target({params.get('cfg_target', 'native')!r}, 'triton', "
            f"{params.get('cfg_amd', 'none')!r})",
            f'    a = _slice_values(({m}, {k}), {-mag}, {mag}, 0, seed, 1)',
            f'    b = _slice_values(({k}, {n}), {-mag}, {mag}, 0, seed, 2)',
            f'    ea = _slice_values(({m}, {k // GROUP}), -2, 2, 0, seed, 3) * PLAN["sa"]',
            f'    eb = _slice_values(({n}, {k // GROUP}), -2, 2, 0, seed, 4) * PLAN["sb"]',
            "    print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
            '    expected = _scaled_reference(a, b, ea, eb)',
            "    A, B = _scaled_encode(a, PLAN['fa'], 1), _scaled_encode(b, PLAN['fb'], 0)",
            '    SA = (ea + 127).to(torch.uint8).cuda()',
            '    SB = (eb + 127).to(torch.uint8).cuda()',
            f'    for label, options in {self.variants(params, "triton")!r}:',
            '        previous = None',
            '        for run in range(2):',
            f"            storage, out = _slice_output(({m}, {n}), 'float32', {GUARD})",
            "            print(f'TILESMITH_STAGE=execute:{label}:{run}', file=sys.stderr, flush=True)",
            '            try:',
            '                launch(A, SA, B, SB, out, options)',
            '                torch.cuda.synchronize()',
            '            except Exception as exc:',
            '                _slice_reject(exc)',
            '                raise',
            '            if compile_only:',
            '                break',
            f'            guard = torch.cat([storage[:{GUARD}].float(), storage[-{GUARD}:].float()])',
            '            if not bool((guard == 7).all()):',
            "                raise RuntimeError(f'WRONG RESULT: output canary modified by slice=scaled variant={label}')",
            '            if previous is not None and not torch.equal(_slice_bits(previous), _slice_bits(out)):',
            "                raise RuntimeError(f'WRONG RESULT: repeat determinism of slice=scaled variant={label}')",
            "            _slice_compare(out, expected, f'slice=scaled variant={label}')",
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

    def input_shapes(self, plan):
        return (plan['m'], plan['k']), (plan['k'], plan['n'])


HELPERS = '''_E2M1 = {0.0: 0, 0.5: 1, 1.0: 2, 1.5: 3, 2.0: 4, 3.0: 5, 4.0: 6, 6.0: 7}


def _scaled_encode(v, fmt, k_last):
    """The operand as tl.dot_scaled reads it: fp8 / bf16 / fp16 tensors, or
    e2m1 codes packed two per byte along K (the low nibble holds the even K
    index). `k_last`: K is the last axis (A) or the first (B)."""
    import torch
    if fmt != 'e2m1':
        return v.to(getattr(torch, {'e4m3': 'float8_e4m3fn', 'e5m2': 'float8_e5m2', 'bf16': 'bfloat16',
                                    'fp16': 'float16'}[fmt])).cuda()
    w = v if k_last else v.T
    codes = torch.tensor([[_E2M1[abs(float(x))] | (8 if float(x) < 0 else 0) for x in row] for row in w.tolist()],
                         dtype=torch.uint8)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    return (packed if k_last else packed.T.contiguous()).cuda()


def _scaled_reference(a, b, ea, eb):
    """(a * 2**ea) @ (b * 2**eb) in float64, one exponent per 32 K elements
    of a row of a and of a column of b."""
    import torch
    sa = torch.pow(2.0, ea.double()).repeat_interleave(32, 1)
    sb = torch.pow(2.0, eb.double()).repeat_interleave(32, 1).T
    return ((a.double() * sa) @ (b.double() * sb)).float()'''
