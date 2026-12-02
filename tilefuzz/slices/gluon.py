"""Gluon: Triton's explicit-layout front end (Triton only).

Gluon (triton.experimental.gluon) exposes what Triton's compiler chooses on
its own for tl programs: every tensor carries a distributed layout the
program names (blocked, sliced, the mma accumulator and its dot operands),
shared memory is allocated with an explicit shared layout (swizzled,
padded, NVMMA) and viewed through descriptor permutes and slices, and the
tensor core is called directly (mma_v2) or through the FMA dot. The
layout conversions, shared-memory round trips and operand layouts that tl
programs only reach through the compiler's own choices are reached here in
combinations it never picks.

A program loads a block of bm rows by bn columns in a load layout and runs
a chain of one to three steps, each producing its result in the layout the
step names: a layout conversion, a shared-memory round trip (store in a
shared layout, load in a distributed one; optionally through the transposed
descriptor or two half slices joined back), a row or column reduction
broadcast back, an inclusive scan (cumsum, or a reverse associative_scan),
a gather that rotates every row, a split/join swap of column pairs, or a
GEMM with a weight matrix (mma_v2 from registers or NVMMA shared memory, or
dot_fma), or a conversion through the linear-layout form of a layout
(gl.to_linear_layout: the conversion from the current layout is lowered
through linear layouts). The result is stored, converted to a store layout
first or not. 2026-11-28: the block can also be loaded asynchronously
(mask 'async': async_copy.async_load into a shared buffer of layout asl, then
commit_group / wait_group and a load in the first layout; rows past the row
count are zeroed with a where, whatever cp.async left in them; a 16-bit block
is copied at least two elements at a time, since cp.async moves 4 to 16 bytes).

The oracle is exact: inputs are small integers, the weight matrix holds
-1, 0 and 1, and the slice tracks a bound of every intermediate so that
each step stays exact in float32 (and the GEMM operands in their 16-bit
type); a step that would leave that range is replaced by a conversion.
Rows past the row count load as zero (masked load, or a where on a padded
load whose padding is garbage) and must keep the canary 7.
"""
from .base import AMD_CONFIGS, Slice, launch_options
from .dtypes import DTYPES

OPS = ('convert', 'smem', 'smemT', 'halves', 'rowmax', 'colsum', 'scan', 'rscan', 'gather', 'pairswap', 'mma',
       'fma', 'linear')
ASYNC_SHARED = ('swz', 'swz0', 'pad', 'nvmma')   # the shared layout async_load writes the block into
BLOCKED = ('r4', 'r1', 'r8', 'c1', 'c4', 't2')
LAYOUTS = BLOCKED + ('mma', 'dot0', 'dot1')
SHARED = ('swz', 'swz0', 'swzT', 'pad', 'nvmma')
NVIDIA_TARGETS = ('native', 'sm80', 'sm90', 'sm100', 'sm120')
INPUT_BOUND = 3
F32_EXACT = 2 ** 24
MMA_EXACT = {'f16': 2048, 'bf16': 256}
FMA_VOLUME = 2 ** 18  # dot_fma unrolls bm*bn*k FMAs; larger tiles compile for minutes


def mma_warps(params):
    """The mma accumulator's warps per CTA, or None when the tile is too
    small for every split (instruction shape 16x8, k a multiple of 16)."""
    w, bm, bn = params['warps'], params['bm'], params['bn']
    splits = {'m': [w, 1], 'n': [1, w], 's': [max(w // 2, 1), w // max(w // 2, 1)]}
    order = [params['mw']] + [k for k in 'mns' if k != params['mw']]
    if bn < 16:
        return None
    for key in order:
        wm, wn = splits[key]
        if bm >= 16 * wm and bn >= 8 * wn:
            return [wm, wn]
    return None


def layout_source(name, params, plan):
    """The Gluon expression of a distributed layout."""
    w = params['warps']
    wa = max(w // 2, 1)
    recipes = {'r1': ([1, 1], [1, 32], [w, 1], [1, 0]), 'r4': ([1, 4], [4, 8], [w, 1], [1, 0]),
               'r8': ([1, 8], [8, 4], [w, 1], [1, 0]), 'c1': ([1, 1], [32, 1], [1, w], [0, 1]),
               'c4': ([4, 1], [8, 4], [1, w], [0, 1]), 't2': ([2, 2], [8, 4], [wa, w // wa], [1, 0])}
    if name in recipes:
        return 'gl.BlockedLayout(%r, %r, %r, %r)' % recipes[name]
    if name == 'mma':
        return 'MMA'
    return f'gl.DotOperandLayout({name[-1]}, MMA, {plan["kw"]})'


def shared_source(name, params, dt='gl.float32', shape=None):
    bm, bn = shape or (params['bm'], params['bn'])
    if name == 'swz':
        return 'gl.SwizzledSharedLayout(4, 2, 4, [1, 0])'
    if name == 'swz0':
        return 'gl.SwizzledSharedLayout(1, 1, 1, [1, 0])'
    if name == 'swzT':
        return 'gl.SwizzledSharedLayout(4, 2, 4, [0, 1])'
    if name == 'pad':
        return f'gl.PaddedSharedLayout.with_identity_for([[{bn}, 4]], [{bm}, {bn}], [1, 0])'
    return f'gl.NVMMASharedLayout.get_default_for([{bm}, {bn}], {dt})'


class GluonSlice(Slice):
    name = 'gluon'
    backends = ('triton',)
    SIMPLEST = {'steps': 1, 'op1': 'convert', 'l0': 'r4', 'l1': 'r4', 'ls': 'same', 'mask': 'other'}

    def config_space(self, backend):
        space = super().config_space(backend)
        space['cfg_amd'] = ('none',)  # Gluon layouts here are NVIDIA's (warp size 32, mma v2)
        space['cfg_target'] = NVIDIA_TARGETS
        space['cfg_pdl'] = ('none',)  # gluon.jit kernels: no tl.extra.cuda grid dependency control
        return space

    def space(self, backend):
        space = {'dt': ('f32', 'f16', 'bf16'), 'out_dt': ('f32', 'f16', 'bf16'), 'rows': (100, 64, 128, 37, 200),
                 'bm': (32, 16, 64, 128), 'bn': (32, 16, 64, 128), 'warps': (4, 1, 2, 8), 'mw': ('m', 'n', 's'),
                 'mdt': ('f16', 'bf16'), 'mask': ('other', 'where', 'async'), 'asl': ASYNC_SHARED, 'steps': (2, 1, 3),
                 'l0': BLOCKED, 'ls': ('same',) + LAYOUTS}
        for i in (1, 2, 3):
            space.update({f'op{i}': OPS, f'l{i}': LAYOUTS, f's{i}': SHARED})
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
        if params['mask'] != 'async':
            params['asl'] = ASYNC_SHARED[0]   # no asynchronous load: the layout is inert
        elif params['dt'] in ('f16', 'bf16'):
            # cp.async moves 4, 8 or 16 bytes ("cp.async does not support transfers smaller than 4 bytes"): a
            # 16-bit element needs two contiguous columns per thread in the pointer layout and a vectorized
            # shared layout (swz0 has vec 1)
            if params['l0'] not in ('r4', 'r8', 't2'):
                params['l0'] = 'r4'
            if params['asl'] == 'swz0':
                params['asl'] = 'swz'
        for i in (1, 2, 3):
            if i > params['steps']:  # unused steps keep their first values
                params[f'op{i}'], params[f'l{i}'], params[f's{i}'] = OPS[0], LAYOUTS[0], SHARED[0]
        warps = mma_warps(params)
        if warps is None:
            # no mma layout fits the tile: every mma-family use becomes blocked
            for i in (1, 2, 3):
                if params[f'l{i}'] in ('mma', 'dot0', 'dot1'):
                    params[f'l{i}'] = 'r4'
                if params[f'op{i}'] == 'mma':
                    params[f'op{i}'] = 'convert'
            if params['ls'] in ('mma', 'dot0', 'dot1'):
                params['ls'] = 'same'
        bound = INPUT_BOUND
        for i in range(1, params['steps'] + 1):
            op = params[f'op{i}']
            new = self.step_bound(op, bound, params)
            if new is None:
                params[f'op{i}'], op, new = 'convert', 'convert', bound
            bound = new
            if op not in ('smem', 'smemT', 'halves', 'mma'):
                params[f's{i}'] = SHARED[0]  # the shared layout is inert (for mma swz0 means registers)
            if op == 'halves' and params[f's{i}'] == 'nvmma':
                params[f's{i}'] = SHARED[0]
        uses_mma = warps is not None and (
            any(params[f'op{i}'] == 'mma' or params[f'l{i}'] in ('mma', 'dot0', 'dot1')
                for i in range(1, params['steps'] + 1)) or params['ls'] in ('mma', 'dot0', 'dot1'))
        if not uses_mma:
            params['mw'] = 'm'
        if not any(params[f'op{i}'] == 'mma' for i in range(1, params['steps'] + 1)):
            params['mdt'] = 'f16'
        rows, bm = params['rows'], params['bm']
        blocks = -(-rows // bm)
        return {'backend': backend, 'in_dt': params['dt'], 'out_dt': params['out_dt'], 'rows': rows,
                'padded': blocks * bm, 'blocks': blocks, 'mma_warps': warps, 'bound': bound, 'kw': 2,
                'pre': [], 'post': [], 'semantics': 'floor'}

    @staticmethod
    def step_bound(op, bound, params):
        """The bound after the step, or None when it would not be exact."""
        bm, bn = params['bm'], params['bn']
        if op in ('rowmax',):
            new = 2 * bound
        elif op == 'colsum':
            new = bound * (1 + bm)
        elif op == 'scan' or op == 'rscan':
            new = bound * bn
        elif op == 'mma':
            if bound > MMA_EXACT[params['mdt']] or mma_warps(params) is None:
                return None
            new = bound * bn
        elif op == 'fma':
            if bm * bn * bn > FMA_VOLUME:
                return None
            new = bound * bn
        elif op in ('halves',) and bm < 2:
            return None
        elif op == 'pairswap' and bn < 2:
            return None
        else:
            new = bound
        return new if new < F32_EXACT else None

    def variants(self, params, backend):
        return [(f"w{params['warps']}", {'num_warps': params['warps'], **launch_options(params, backend)})]

    def plan_data(self, params, plan):
        steps = [(params[f'op{i}'], params[f'l{i}']) for i in range(1, params['steps'] + 1)]
        return {'rows': plan['rows'], 'padded': plan['padded'], 'bm': params['bm'], 'bn': params['bn'],
                'steps': steps, 'out_dt': plan['out_dt'], 'mask': params['mask']}

    def input_shapes(self, plan):
        return None

    # ---- harness ------------------------------------------------------------
    def emit(self, program, config):
        params = dict(program.params)
        plan = self.legalize(params, program.backend)
        if params != program.params:
            raise ValueError('slice program parameters are not legalized')
        from .runtime import SOURCES
        from .base import IMPORTS
        seed = config.input_seed if config is not None else 0
        in_t, out_t = DTYPES[params['dt']].torch, DTYPES[plan['out_dt']].torch
        lines = [
            'import sys', 'import torch', IMPORTS['triton'], '', SOURCES, '',
            f'PLAN = {self.plan_data(params, plan)!r}', '', self.kernel_source(params, plan), '',
            INPUTS, '', REFERENCE, '',
            'def main():',
            f'    seed = {seed!r}',
            f"    compile_only = _slice_target({params.get('cfg_target', 'native')!r}, 'triton', 'none')",
            '    P = PLAN',
            '    x, w = inputs(seed)',
            "    print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
            '    want = reference(x, w)',
            f'    X = _slice_storage(x, {in_t!r})',
            "    W16, W32 = _slice_storage(w, 'float16'), _slice_storage(w, 'float32')",
            f'    for label, options in {self.variants(params, "triton")!r}:',
            '        previous = None',
            '        for run in range(2):',
            f"            so, out = _slice_output((P['padded'], P['bn']), {out_t!r}, 16)",
            "            print(f'TILESMITH_STAGE=execute:{label}:{run}', file=sys.stderr, flush=True)",
            '            try:',
            '                launch(X, W16, W32, out, options)',
            '                torch.cuda.synchronize()',
            '            except Exception as exc:',
            '                _slice_reject(exc)',
            '                raise',
            '            if compile_only:',
            '                break',
            '            guard = torch.cat([so[:16].float(), so[-16:].float()])',
            '            if not bool((guard == 7).all()):',
            "                raise RuntimeError(f'WRONG RESULT: output canary modified by slice=gluon variant={label}')",
            '            result = out.double().cpu()',
            '            if previous is not None and not torch.equal(previous, result):',
            "                raise RuntimeError(f'WRONG RESULT: repeat determinism of slice=gluon variant={label}')",
            "            _slice_compare(out, want, f'slice=gluon variant={label}')",
            '            previous = result',
            "    print('ALL PASSED')",
            '',
            "if __name__ == '__main__':",
            '    try:',
            '        main()',
            '    finally:',
            '        _slice_lowering(globals())',
        ]
        return '\n'.join(lines) + '\n'

    def kernel_source(self, params, plan, backend='triton'):
        p = params
        bm, bn, rows = p['bm'], p['bn'], plan['rows']
        out_t = DTYPES[plan['out_dt']].triton.replace('tl.', 'gl.')
        mdt = 'gl.float16' if p['mdt'] == 'f16' else 'gl.bfloat16'
        body = []
        if plan['mma_warps'] is not None:
            body.append(f'MMA: gl.constexpr = gl.NVMMADistributedLayout([2, 0], {plan["mma_warps"]}, [16, 8])')
        body += [f'L0: gl.constexpr = {layout_source(p["l0"], p, plan)}',
                 'pid = gl.program_id(0)',
                 f'rm = pid * {bm} + gl.arange(0, {bm}, layout=gl.SliceLayout(1, L0))',
                 f'rn = gl.arange(0, {bn}, layout=gl.SliceLayout(0, L0))',
                 f'live = (rm < {rows})[:, None]']
        if p['mask'] == 'other':
            body.append(f'x = gl.load(X + rm[:, None] * {bn} + rn[None, :], mask=live, other=0.0).to(gl.float32)')
        elif p['mask'] == 'async':
            in_t = DTYPES[p['dt']].triton.replace('tl.', 'gl.')
            body += [f'xs = gl.allocate_shared_memory({in_t}, [{bm}, {bn}], {shared_source(p["asl"], p, in_t)})',
                     f'async_copy.async_load(xs, X + rm[:, None] * {bn} + rn[None, :], mask=live)',
                     'async_copy.commit_group()', 'async_copy.wait_group(0)',
                     'x = gl.where(live, xs.load(L0).to(gl.float32), 0.0)']
        else:
            body.append(f'x = gl.load(X + rm[:, None] * {bn} + rn[None, :]).to(gl.float32)')
            body.append('x = gl.where(live, x, 0.0)')
        current = p['l0']
        for i in range(1, p['steps'] + 1):
            op, lay, shared = p[f'op{i}'], p[f'l{i}'], p[f's{i}']
            body.append(f'L{i}: gl.constexpr = {layout_source(lay, p, plan)}')
            body += self.step_source(op, i, shared, current, p, plan, mdt)
            current = lay
        last = f"L{p['steps']}"
        if p['ls'] != 'same':
            body.append(f'LS: gl.constexpr = {layout_source(p["ls"], p, plan)}')
            body.append('x = gl.convert_layout(x, LS)')
            last = 'LS'
        body += [f'om = pid * {bm} + gl.arange(0, {bm}, layout=gl.SliceLayout(1, {last}))',
                 f'on = gl.arange(0, {bn}, layout=gl.SliceLayout(0, {last}))',
                 f'gl.store(O + om[:, None] * {bn} + on[None, :], x.to({out_t}), mask=(om < {rows})[:, None])']
        lines = ['from triton.experimental import gluon',
                 'from triton.experimental.gluon import language as gl',
                 'from triton.experimental.gluon.language.nvidia.ampere import mma_v2',
                 'from triton.experimental.gluon.language.nvidia.ampere import async_copy', '', '',
                 '@gluon.jit', 'def _add(a, b):', '    return a + b', '', '',
                 '@gluon.jit', 'def gluon_kernel(X, W16, W32, O):'] + ['    ' + x for x in body]
        lines += ['', '', 'def launch(X, W16, W32, out, options):',
                  f"    gluon_kernel[({plan['blocks']},)](X, W16, W32, out, **options)"]
        return '\n'.join(lines)

    @staticmethod
    def step_source(op, i, shared, current, p, plan, mdt):
        bm, bn = p['bm'], p['bn']
        L = f'L{i}'
        if op == 'convert':
            return [f'x = gl.convert_layout(x, {L})']
        if op == 'linear':   # through the linear-layout form of the step's layout, then the layout itself
            return [f'x = gl.convert_layout(gl.convert_layout(x, gl.to_linear_layout({L}, [{bm}, {bn}])), {L})']
        if op == 'smem':
            return [f's = gl.allocate_shared_memory(gl.float32, [{bm}, {bn}], {shared_source(shared, p)}, x)',
                    f'x = s.load({L})']
        if op == 'smemT':
            return [f's = gl.allocate_shared_memory(gl.float32, [{bm}, {bn}], {shared_source(shared, p)}, x)',
                    f'x = gl.convert_layout(gl.permute(s.permute((1, 0)).load({L}), (1, 0)), {L})']
        if op == 'halves':
            h = bm // 2
            return [f's = gl.allocate_shared_memory(gl.float32, [{bm}, {bn}], {shared_source(shared, p)}, x)',
                    f'top = s.slice(0, {h}, 0).load({L})', f'bot = s.slice({h}, {h}, 0).load({L})',
                    f'x = gl.convert_layout(gl.reshape(gl.permute(gl.join(top, bot), (2, 0, 1)), [{bm}, {bn}]), {L})']
        if op == 'rowmax':
            return [f'x = gl.convert_layout(x - gl.max(x, axis=1)[:, None], {L})']
        if op == 'colsum':
            return [f'x = gl.convert_layout(x, {L})', 'x = x + gl.sum(x, axis=0)[None, :]']
        if op == 'scan':
            return [f'x = gl.cumsum(gl.convert_layout(x, {L}), axis=1)']
        if op == 'rscan':
            return [f'x = gl.associative_scan(gl.convert_layout(x, {L}), 1, _add, reverse=True)']
        if op == 'gather':
            return [f'x = gl.convert_layout(x, {L})',
                    f'gi = gl.arange(0, {bm}, layout=gl.SliceLayout(1, {L}))',
                    f'gj = gl.arange(0, {bn}, layout=gl.SliceLayout(0, {L}))',
                    f'x = gl.gather(x, (gj[None, :] + gi[:, None] + 1) % {bn}, 1)']
        if op == 'pairswap':
            # split needs both halves of the last axis in one thread: the program names such a layout
            l3 = 'gl.BlockedLayout([1, 1, 2], [4, 8, 1], [%d, 1, 1], [2, 1, 0])' % p['warps']
            return [f'a, b = gl.split(gl.convert_layout(gl.reshape(x, [{bm}, {bn // 2}, 2]), {l3}))',
                    f'x = gl.convert_layout(gl.reshape(gl.join(b, a), [{bm}, {bn}]), {L})']
        # GEMMs: x (bm x bn) times W (bn x bn)
        wl = 'gl.BlockedLayout([1, 4], [4, 8], [%d, 1], [1, 0])' % p['warps']
        wload = (f'wr = gl.arange(0, {bn}, layout=gl.SliceLayout(1, {wl}))',
                 f'wc = gl.arange(0, {bn}, layout=gl.SliceLayout(0, {wl}))')
        if op == 'mma':
            kw = plan['kw']
            lines = list(wload) + [f'w = gl.load(W16 + wr[:, None] * {bn} + wc[None, :]).to({mdt})']
            if shared == 'swz0':  # operands from registers
                lines += [f'a = gl.convert_layout(x.to({mdt}), gl.DotOperandLayout(0, MMA, {kw}))',
                          f'b = gl.convert_layout(w, gl.DotOperandLayout(1, MMA, {kw}))']
            else:  # operands through shared memory
                sa = shared_source(shared, p, mdt)
                sb = shared_source(shared, p, mdt, (bn, bn))
                lines += [f'sa = gl.allocate_shared_memory({mdt}, [{bm}, {bn}], {sa}, x.to({mdt}))',
                          f'sb = gl.allocate_shared_memory({mdt}, [{bn}, {bn}], {sb}, w)',
                          f'a = sa.load(gl.DotOperandLayout(0, MMA, {kw}))',
                          f'b = sb.load(gl.DotOperandLayout(1, MMA, {kw}))']
            return lines + [f'x = gl.convert_layout(mma_v2(a, b, gl.zeros([{bm}, {bn}], gl.float32, MMA)), {L})']
        # a constexpr cannot be reassigned: one blocked parent per step
        parent = L if p[f'l{i}'] in BLOCKED else f'FB{i}'
        lines = list(wload) + [f'w = gl.load(W32 + wr[:, None] * {bn} + wc[None, :])']
        if parent != L:
            lines.append(f'{parent}: gl.constexpr = {layout_source("r4", p, plan)}')
        return lines + [f'a = gl.convert_layout(x, gl.DotOperandLayout(0, {parent}, 0))',
                        f'b = gl.convert_layout(w, gl.DotOperandLayout(1, {parent}, 0))',
                        f'x = gl.convert_layout(gl.dot_fma(a, b, gl.zeros([{bm}, {bn}], gl.float32, {parent})), {L})']


INPUTS = '''def inputs(seed):
    """Integer inputs in [-3, 3] (padding rows too: a masked or where-ed load
    must read them as zero) and a weight matrix of -1, 0 and 1, as float64."""
    P = PLAN
    x = _slice_values((P['padded'], P['bn']), -3, 3, 0, seed, 1)
    return x, _slice_values((P['bn'], P['bn']), -1, 1, 0, seed, 2)'''


REFERENCE = '''def reference(x, w):
    """Every block of bm rows (rows past the row count read as zero) through
    the steps in float64; rows past the row count keep the canary 7."""
    import torch
    P = PLAN
    rows, bm, bn = P['rows'], P['bm'], P['bn']
    x = x.clone()
    x[rows:] = 0
    out = torch.full((P['padded'], bn), 7.0, dtype=torch.float64)
    j = torch.arange(bn)
    for start in range(0, P['padded'], bm):
        t = x[start:start + bm].clone()
        for op, _ in P['steps']:
            if op == 'rowmax':
                t = t - t.max(1, keepdim=True).values
            elif op == 'colsum':
                t = t + t.sum(0, keepdim=True)
            elif op == 'scan':
                t = t.cumsum(1)
            elif op == 'rscan':
                t = t.flip(1).cumsum(1).flip(1)
            elif op == 'gather':
                i = torch.arange(bm)[:, None]
                t = torch.gather(t, 1, (j[None, :] + i + 1) % bn)
            elif op == 'pairswap':
                t = t.reshape(bm, bn // 2, 2).flip(2).reshape(bm, bn)
            elif op in ('mma', 'fma'):
                t = t @ w
        out[start:start + bm] = t
    out[rows:] = 7.0
    if P['out_dt'] != 'f32':
        out = out.to({'f16': torch.float16, 'bf16': torch.bfloat16}[P['out_dt']]).double()
    return out'''
