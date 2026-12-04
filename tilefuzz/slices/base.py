"""Shared slice machinery: knob spaces, shapes, chains and harness assembly."""
import ast
import math

from .chain import backend_ops, cutile_step, legalize_steps, triton_step, tilelang_step
from .dtypes import DTYPES, STORAGE, value_regimes
from .emi import EMI_MODES
from .optspace import (
    BLACKWELL_ONLY_TRITON_OPTS,
    BLACKWELL_TARGETS,
    HOPPER_ONLY_TILELANG_PASSES,
    HOPPER_ONLY_TRITON_OPTS,
    RDNA_ONLY_AMD_OPTS,
    RDNA_TARGETS,
    cutile_worker_warps_space,
    merge_tilelang_passes,
    tilelang_pass_catalog,
    tilelang_passes_conflict,
    triton_amd_catalog,
    triton_amd_conflict,
    triton_extra_catalog,
)
from .runtime import CUTILE_IMPORT, SOURCES, _SLICE_AMD, _SLICE_TARGETS, runtime_sources

GUARD = 64  # guard elements on each side of every output allocation

# Compiler configurations a program is compiled under; the first value of
# each knob is the default. They change lowering decisions, not semantics:
# Triton's register cap (ptxas spills), FMA contraction, libdevice
# flush-to-zero and default software-pipelining depth; TileLang's pass
# configurations (index width, vectorization, CSE, cp.async and LDG/STG
# lowering, shared-memory planning, let inlining, in-place storage reuse,
# loop unswitching, the reducer's baseline plan, the layout cost model,
# aliasing assumptions and ptxas register usage). A differential oracle per
# configuration exposes miscompilations that the default never reaches.
TRITON_CONFIGS = {'cfg_maxnreg': (0, 32, 64, 128), 'cfg_fusion': (1, 0), 'cfg_stages': (0, 1, 2, 4),
                  'cfg_ftz': (1, 0)}
TRITON_EXTRA_OPTS = triton_extra_catalog()
TRITON_PDL = ('none', 'wait', 'launch', 'loop', 'store')
PDL_TARGETS = ('sm90', 'sm100', 'sm120')
TILELANG_PASSES = tilelang_pass_catalog()
CUTILE_WORKER_WARPS = cutile_worker_warps_space()
CUTILE_CONFIGS = {'cfg_occupancy': (0, 1, 2, 4), 'cfg_ctas': (1, 2, 4),
                  'cfg_worker_warps': CUTILE_WORKER_WARPS,
                  'cfg_pdl': ('none', 'wait', 'launch', 'loop', 'store'), 'cfg_static': (0, 1)}
CUTILE_OPT_LEVELS = (3, 2, 1, 0)
CONFIG_KNOBS = (
    tuple(TRITON_CONFIGS)
    + ('cfg_opt_extra', 'cfg_pass', 'cfg_pass2', 'cfg_amd', 'cfg_amd2', 'cfg_emi')
    + tuple(CUTILE_CONFIGS)
)
DEFAULT_CONFIG_PROB = 0.5  # share of sampled programs compiled under the default configuration

# Targets a program is compiled for besides the GPU in use (see
# _SLICE_TARGETS in runtime.py). Lowering of the campaign GPU saturates
# within hours; other architectures reach code the native target never
# runs: wgmma/TMA (sm_90), tcgen05 (sm_100), mma without cp.async (sm_75)
# and the AMD backends (Triton 3.x supports only compute capability 8.0 and
# up, so Turing is a TileLang target alone). Same-major older targets (sm_80 on sm_89) execute
# under the full oracle; the rest are compiled only, so a failure is a
# crash or a rejected build.
TARGETS = {'triton': ('native', 'sm80', 'sm90', 'sm100', 'sm120', 'gfx90a', 'gfx942', 'gfx950', 'gfx1100'),
           'tilelang': ('native', 'sm80', 'sm75', 'sm90', 'sm100', 'sm120', 'gfx942', 'gfx950'),
           # cuTile targets NVIDIA Ampere and newer only (tileiras 13.4).
           'cutile': ('native', 'sm80', 'sm90', 'sm100', 'sm120')}
CLUSTER_TARGETS = ('sm90', 'sm100', 'sm120')  # thread-block clusters (num_ctas > 1)
TARGET_PROB = 0.35  # share of sampled programs compiled for another target
HIP_TARGETS = tuple(name for name, (vendor, _, _) in _SLICE_TARGETS.items() if vendor == 'hip')
AMD_CONFIGS = triton_amd_catalog(tuple(_SLICE_AMD))  # Triton's AMD lowering choices; inert on CUDA targets
# AMD targets without direct-to-LDS loads: Triton's TargetFeatures::supportsDirectToLdsLoadBitWidth
# accepts no width outside CDNA3/4/5, so use_async_copy on gfx90a (CDNA2) or gfx1100 (RDNA3) forms no
# async copy (inert) or fails to lower the one it forms ("cannot lower 'ttg.async_copy_global_to_local'
# to a direct-to-LDS copy"; harness_amd_async_copy_unsupported, 143 reports in the 20261112 campaign).
NO_DIRECT_TO_LDS = ('gfx90a', 'gfx1100')


def amd_config_spec(params):
    """Join pairwise AMD lowering configs (`cfg_amd`, `cfg_amd2`) into one `_slice_target` string."""
    a1 = params.get('cfg_amd', 'none')
    a2 = params.get('cfg_amd2', 'none')
    if a1 == 'none' and a2 == 'none':
        return 'none'
    if a1 == 'none':
        return a2
    if a2 == 'none' or a2 == a1:
        return a1
    return f'{a1}+{a2}'


def drop_inert_configs(params):
    """Reset configuration knobs the program's target ignores, and canonicalize pairs."""
    target = params.get('cfg_target', 'native')
    if 'cfg_amd' in params or 'cfg_amd2' in params:
        a1 = params.get('cfg_amd', 'none')
        a2 = params.get('cfg_amd2', 'none') if 'cfg_amd2' in params else 'none'
        if target not in HIP_TARGETS:
            a1, a2 = 'none', 'none'
        else:
            if target in NO_DIRECT_TO_LDS:
                if a1 == 'async':
                    a1 = 'none'
                if a2 == 'async':
                    a2 = 'none'
            if target not in RDNA_TARGETS:
                if a1 in RDNA_ONLY_AMD_OPTS:
                    a1 = 'none'
                if a2 in RDNA_ONLY_AMD_OPTS:
                    a2 = 'none'
        if a1 == 'none' and a2 != 'none':
            a1, a2 = a2, 'none'
        if a2 == a1 or triton_amd_conflict(a1, a2):
            a2 = 'none'
        if a1 != 'none' and a2 != 'none' and a1 > a2:
            a1, a2 = a2, a1
        if 'cfg_amd' in params:
            params['cfg_amd'] = a1
        if 'cfg_amd2' in params:
            params['cfg_amd2'] = a2
    # Triton's cfg_pdl (cuTile's has no such limit: the key sets the backend)
    if 'cfg_maxnreg' in params and params.get('cfg_pdl', 'none') != 'none' and target not in PDL_TARGETS:
        params['cfg_pdl'] = 'none'
    # Triton's introspected extra CUDAOptions bundles
    if 'cfg_opt_extra' in params and params['cfg_opt_extra'] != 'none':
        opt = params['cfg_opt_extra']
        if target in HIP_TARGETS:
            params['cfg_opt_extra'] = 'none'
        elif opt in HOPPER_ONLY_TRITON_OPTS and target not in CLUSTER_TARGETS:
            params['cfg_opt_extra'] = 'none'
        elif opt in BLACKWELL_ONLY_TRITON_OPTS and target not in BLACKWELL_TARGETS:
            params['cfg_opt_extra'] = 'none'
    # TileLang pairwise pass-config canonicalization (sorted, conflict-free, target-gated)
    if 'cfg_pass' in params:
        p1 = params.get('cfg_pass', 'none')
        p2 = params.get('cfg_pass2', 'none') if 'cfg_pass2' in params else 'none'
        if target not in CLUSTER_TARGETS:
            if p1 in HOPPER_ONLY_TILELANG_PASSES:
                p1 = 'none'
            if p2 in HOPPER_ONLY_TILELANG_PASSES:
                p2 = 'none'
        if p1 == 'none' and p2 != 'none':
            p1, p2 = p2, 'none'
        if p2 == p1 or tilelang_passes_conflict(p1, p2):
            p2 = 'none'
        if p1 != 'none' and p2 != 'none' and p1 > p2:
            p1, p2 = p2, p1
        params['cfg_pass'] = p1
        if 'cfg_pass2' in params:
            params['cfg_pass2'] = p2
    # cuTile clusters require Hopper+
    if 'cfg_ctas' in params and params['cfg_ctas'] != 1 and target not in CLUSTER_TARGETS:
        params['cfg_ctas'] = 1
    return params


def launch_options(params, backend):
    """Compiler options of a program's configuration knobs."""
    if backend == 'cutile':
        options = {}
        if params.get('cfg_occupancy'):
            options['occupancy'] = params['cfg_occupancy']
        if params.get('cfg_ctas', 1) > 1:
            options['num_ctas'] = params['cfg_ctas']
        if params.get('cfg_worker_warps'):
            options['num_worker_warps'] = params['cfg_worker_warps']
        if params.get('cfg_static'):
            options['static'] = 1
        return options
    if backend == 'tilelang':
        configs = merge_tilelang_passes(TILELANG_PASSES, params.get('cfg_pass', 'none'),
                                        params.get('cfg_pass2', 'none'))
        return {'pass_configs': configs} if configs else {}
    options = {}
    if params.get('cfg_maxnreg'):
        options['maxnreg'] = params['cfg_maxnreg']
    if params.get('cfg_fusion', 1) == 0:
        options['enable_fp_fusion'] = False
    if params.get('cfg_stages'):
        options['num_stages'] = params['cfg_stages']
    if params.get('cfg_ftz', 1) == 0:
        options['enable_reflect_ftz'] = False
    extra = TRITON_EXTRA_OPTS.get(params.get('cfg_opt_extra', 'none'))
    if extra:
        options.update(extra)
    return options


TRITON_SHAPES = ('32', '64', '128', '256', '1024', '4x64', '16x16', '16x32', '32x16', '64x8', '2x128',
                 '2x4x32', '4x8x8', '2x16x4', '8x2x16')
TILELANG_SHAPES = ('32', '64', '128', '256', '512', '96', '16x16', '16x32', '32x64', '8x64', '64x8',
                   '4x128', '128x4', '64x64')


def parse_shape(text):
    return tuple(int(n) for n in text.split('x'))


def valid_extents(shape, tail):
    """Logical extents inside the tile; 'last' and 'all' leave a ragged tail."""
    def cut(n):
        return max(1, n - n // 4 - 1)
    if tail == 'none':
        return shape
    if tail == 'last':
        return shape[:-1] + (cut(shape[-1]),)
    return tuple(cut(n) for n in shape)


def neutral(kind, dtype):
    """Identity element of a reduction kind in dtype, as a Python literal."""
    d = DTYPES[dtype]
    if kind in ('sum', 'xor', 'or'):
        return 0
    if kind == 'and':
        return -1 if d.kind == 'int' else int(d.maxval)
    if kind == 'max':
        return float('-inf') if d.is_float else int(d.minval)
    if kind == 'min':
        return float('inf') if d.is_float else int(d.maxval)
    if kind == 'prod':
        return 1
    raise ValueError(kind)


def zero(dtype):
    """The literal a masked load fills with (fp8 pointers reject an int 0)."""
    return '0.0' if DTYPES[dtype].is_float else '0'


def literal(value):
    if isinstance(value, float) and math.isinf(value):
        return "float('inf')" if value > 0 else "float('-inf')"
    return repr(value)


class Slice:
    """A feature slice: a knob space plus per-backend lowering.

    Subclasses define `core_space(backend)`, `legalize_core`, the kernel
    lowering for each backend and the reference expression of the core."""
    name = ''
    backends = ('triton', 'tilelang')
    pre_steps = 2
    post_steps = 1
    # Simplest knob values that differ from the shared table in minimize.py
    # (a value may be a {backend: value} dict).
    SIMPLEST = {}
    # Triton configuration knobs beyond the register cap and FMA contraction
    # that matter to this slice (pipelining depth for loops, flush-to-zero
    # for libdevice math).
    CONFIGS = ()
    # Slices whose harness/reference uses runtime_math.py helpers (_slice_fround, _slice_mcheck, etc.).
    math_runtime = False

    def config_space(self, backend):
        emi = EMI_MODES if self.name not in ('gluon', 'edge') else ('none',)
        if backend == 'tilelang':
            passes = tuple(TILELANG_PASSES)
            return {'cfg_pass': passes, 'cfg_pass2': passes, 'cfg_target': TARGETS[backend], 'cfg_emi': emi}
        if backend == 'cutile':
            return {**CUTILE_CONFIGS, 'cfg_target': TARGETS[backend], 'cfg_emi': emi}
        space = {knob: TRITON_CONFIGS[knob] for knob in ('cfg_maxnreg', 'cfg_fusion') + self.CONFIGS}
        space['cfg_opt_extra'] = tuple(TRITON_EXTRA_OPTS)
        space['cfg_target'] = TARGETS[backend]
        space['cfg_amd'] = AMD_CONFIGS
        space['cfg_amd2'] = AMD_CONFIGS
        space['cfg_pdl'] = TRITON_PDL
        space['cfg_emi'] = emi
        return space

    # ---- knob space ---------------------------------------------------------
    def space(self, backend):
        # Triton and cuTile tiles are powers of two.
        shapes = TILELANG_SHAPES if backend == 'tilelang' else TRITON_SHAPES
        space = {
            'in_dt': STORAGE,
            'values': tuple(value_regimes()),
            'operand': ('const', 'input'),
            'shape': shapes,
            'tail': ('none', 'last', 'all'),
            'out_dt': STORAGE,
            'pair': (0, 1),
        }
        for i in range(1, self.pre_steps + 1):
            space[f'pre{i}_op'] = backend_ops(backend)
            space[f'pre{i}_dt'] = tuple(DTYPES)
        for i in range(1, self.post_steps + 1):
            space[f'post{i}_op'] = backend_ops(backend)
            space[f'post{i}_dt'] = tuple(DTYPES)
        if backend == 'triton':
            space['warps'] = (1, 2, 4, 8)
            space['warps2'] = (1, 2, 4, 8)
            space['dynamic'] = (0, 1)
        elif backend == 'cutile':
            # Tile shapes must be powers of two (the Triton shape pool).
            space['opt'] = CUTILE_OPT_LEVELS
            space['opt2'] = CUTILE_OPT_LEVELS
            # split: tiles per partitioned axis, one block each (1: the
            # whole array in one tile and one block); promote: input operands
            # enter binary steps as loaded, so cuTile promotes them; scalars:
            # constants as Python scalars instead of ct.full tiles.
            space['split'] = (1, 2, 4)
            space['promote'] = (0, 1)
            space['scalars'] = (0, 1)
        else:
            space['threads'] = (32, 64, 128, 256)
            space['threads2'] = (32, 64, 128, 256)
            space['stage'] = ('global', 'fragment', 'shared')
        space.update(self.core_space(backend))
        space.update(self.config_space(backend))
        return space

    def core_space(self, backend):
        return {}

    def cutile_split_axes(self, plan):
        """Axes a cuTile kernel of this slice partitions into blocks."""
        return range(len(plan['shape']))

    def sample(self, rng, backend):
        space = self.space(backend)
        params = {knob: rng.choice(values) for knob, values in space.items()}
        if rng.random() < DEFAULT_CONFIG_PROB:
            params.update({knob: space[knob][0] for knob in CONFIG_KNOBS if knob in space})
        if 'cfg_target' in space:
            params['cfg_target'] = (rng.choice(space['cfg_target'][1:]) if rng.random() < TARGET_PROB
                                    else 'native')
        drop_inert_configs(params)
        return params

    # ---- legalization -------------------------------------------------------
    def normalize_space(self, params, backend):
        """Clamp missing/out-of-domain knobs to defaults and prune unknown knobs; returns space."""
        space = self.space(backend)
        for knob, values in space.items():
            if params.get(knob) not in values:
                params[knob] = values[0]
        for knob in list(params):
            if knob not in space:
                del params[knob]
        return space

    def validated_plan(self, program):
        """Legalize a copy of program.params and assert it is already at its fixed point."""
        params = dict(program.params)
        plan = self.legalize(params, program.backend)
        if params != program.params:
            raise ValueError('slice program parameters are not legalized')
        return params, plan

    def legalize(self, params, backend):
        """Repair params in place into an executable program; returns its plan."""
        self.normalize_space(params, backend)
        if backend == 'cutile':
            cutile_dtype_knobs(params, [k for k in params if k.endswith('_dt')])
        regimes = value_regimes()
        in_dt = params['in_dt']
        domain = regimes[params['values']]
        if not domain.fits(in_dt) or (DTYPES[in_dt].kind == 'uint' and domain.lo < 0):
            for name in ('nonneg', 'tiny', 'unit'):
                candidate = regimes[name]
                if candidate.fits(in_dt) and (DTYPES[in_dt].kind != 'uint' or candidate.lo >= 0):
                    params['values'], domain = name, candidate
                    break
        operand = domain if params['operand'] == 'input' else None
        semantics = 'trunc' if backend == 'triton' else 'floor'
        dtype, domain, pre = legalize_steps(params, 'pre', self.pre_steps, in_dt, domain, backend,
                                            operand, semantics, operand_dt=in_dt)
        plan = {'backend': backend, 'semantics': semantics, 'input_domain': regimes[params['values']],
                'in_dt': in_dt, 'pre': pre, 'shape': parse_shape(params['shape']),
                'operand': params['operand']}
        plan['valid'] = valid_extents(plan['shape'], params['tail'])
        dtype, domain = self.legalize_core(params, backend, plan, dtype, domain)
        dtype, domain, post = legalize_steps(params, 'post', self.post_steps, dtype, domain, backend,
                                             None, semantics)
        plan['post'] = post
        out_dt = params['out_dt']
        from .chain import cast_allowed, cast_domain
        converted = cast_domain(domain, out_dt)
        if (not DTYPES[out_dt].torch or not cast_allowed(dtype, out_dt, backend) or not converted.fits(out_dt)
                or (DTYPES[out_dt].kind == 'uint' and domain.lo < 0)):
            out_dt = next((d for d in (dtype, 'f32', 'f64', 'i64') if DTYPES[d].torch
                           and cast_allowed(dtype, d, backend) and cast_domain(domain, d).fits(d)
                           and (DTYPES[d].kind != 'uint' or domain.lo >= 0)), 'f64')
            params['out_dt'] = out_dt
        plan['out_dt'] = out_dt
        plan['final_dt'] = dtype
        if backend == 'tilelang':
            # TileLang lays a fragment out over all threads of the block; a
            # tile whose size the block does not divide has no layout.
            size = math.prod(plan['shape'])
            for knob in ('threads', 'threads2'):
                if size % params[knob]:
                    params[knob] = max(t for t in (32, 64, 128, 256) if size % t == 0 or t == 32)
        if backend == 'cutile':
            legalize_cutile_configs(params)
            canonical_cutile_forms(params, plan, self.cutile_split_axes(plan))
        pair_variants(params, backend)
        return plan

    def legalize_core(self, params, backend, plan, dtype, domain):
        """Legalize core knobs; returns the dtype and domain after the core."""
        return dtype, domain

    # ---- harness ------------------------------------------------------------
    def variants(self, params, backend):
        # The configuration stays out of the label, which failure keys keep:
        # one mechanism under several configurations is one bucket.
        config = launch_options(params, backend)
        paired = bool(params.get('pair'))
        if backend == 'triton':
            first = (f"w{params['warps']}", {'num_warps': params['warps'], **config})
            second = (f"w{params['warps2']}", {'num_warps': params['warps2'], **config}) if paired else first
        elif backend == 'cutile':
            first = (f"o{params['opt']}", {'opt_level': params['opt'], **config})
            second = (f"o{params['opt2']}", {'opt_level': params['opt2'], **config}) if paired else first
        else:
            first = (f"t{params['threads']}", {'threads': params['threads'], **config})
            second = (f"t{params['threads2']}", {'threads': params['threads2'], **config}) if paired else first
        return [first] if first[0] == second[0] else [first, second]

    def render_harness(
        self,
        program,
        config,
        *,
        plan=None,
        extra_defs=(),
        reference=None,
        setup=(),
        out_shape='tuple(expected.shape)',
        out_dtype=None,
        launch_call='launch(X, Y, out, options)',
        pre_run=(),
        post_alloc=(),
        check_lines=None,
        compare_label=None,
        repeat_check=True,
        extra_imports=(),
        math_runtime=None,
        kernel=None,
        variants=None,
        plan_data=None,
        plan_prelude=(),
    ):
        """Assemble a standalone single-output verification harness with canary & repeat-determinism checks."""
        if plan is None:
            params, plan = self.validated_plan(program)
        else:
            params = dict(program.params)
        backend = program.backend
        seed = config.input_seed if config is not None else 0
        use_math = self.math_runtime if math_runtime is None else math_runtime
        kernel_src = self.kernel_source(params, plan, backend) if kernel is None else kernel
        ref_src = self.reference(params, plan) if reference is None else reference
        out_dt_expr = repr(DTYPES[plan['out_dt']].torch) if out_dtype is None else out_dtype
        cmp_label = f"f'slice={self.name} variant={{label}}'" if compare_label is None else compare_label
        var_list = self.variants(params, backend) if variants is None else variants
        pdata = self.plan_data(params, plan) if plan_data is None else plan_data
        lines = [
            'import sys', *extra_imports, 'import torch', IMPORTS[backend], '',
            runtime_sources(backend, math=use_math), '',
            *plan_prelude,
        ]
        if pdata is not False:
            lines += [f'PLAN = {pdata!r}', '']
        lines.append(kernel_src)
        for block in extra_defs:
            if block:
                lines += ['', block]
        if ref_src:
            lines += ['', ref_src]
        lines += [
            '',
            'def main():',
            f'    seed = {seed!r}',
            f"    compile_only = _slice_target({params.get('cfg_target', 'native')!r}, {backend!r}, "
            f"{amd_config_spec(params)!r})",
            *('    ' + line for line in setup),
            f'    for label, options in {var_list!r}:',
        ]
        if repeat_check:
            lines += ['        previous = None', '        for run in range(2):']
        else:
            lines.append('        for run in range(1):')
        lines += [
            *('            ' + line for line in pre_run),
            f'            storage, out = _slice_output({out_shape}, {out_dt_expr}, {GUARD})',
            *('            ' + line for line in post_alloc),
            "            print(f'TILESMITH_STAGE=execute:{label}:{run}', file=sys.stderr, flush=True)",
            '            try:',
            f'                {launch_call}',
            '                torch.cuda.synchronize()',
            '            except Exception as exc:',
            '                _slice_reject(exc)',
            '                raise',
            '            if compile_only:',
            '                break',
            f'            guard = torch.cat([storage[:{GUARD}].float(), storage[-{GUARD}:].float()])',
            '            if not bool((guard == 7).all()):',
            f"                raise RuntimeError(f'WRONG RESULT: output canary modified by slice={self.name} variant={{label}}')",
        ]
        if repeat_check:
            lines += [
                '            if previous is not None and not torch.equal(_slice_bits(previous), _slice_bits(out)):',
                f"                raise RuntimeError(f'WRONG RESULT: repeat determinism of slice={self.name} variant={{label}}')",
            ]
        if check_lines is None:
            lines.append(f'            _slice_compare(out, expected, {cmp_label})')
        else:
            lines += ['            ' + line for line in check_lines]
        if repeat_check:
            lines.append('            previous = out.clone()')
        lines += [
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
        params, plan = self.validated_plan(program)
        d = plan['input_domain']
        x_shape, y_shape = self.input_shapes(plan)
        setup = [
            f'x = _slice_values({x_shape!r}, {d.lo!r}, {d.hi!r}, {d.frac!r}, seed, 1)',
            f'y = _slice_values({y_shape!r}, {d.lo!r}, {d.hi!r}, {d.frac!r}, seed, 2)',
            "print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
            'expected = reference(x, y)',
            f'X = _slice_storage(x, {DTYPES[plan["in_dt"]].torch!r})',
            f'Y = _slice_storage(y, {DTYPES[plan["in_dt"]].torch!r})',
        ]
        return self.render_harness(program, config, plan=plan, setup=setup)

    def kernel_source(self, params, plan, backend):
        """The kernel and its launch() in the program's DSL."""
        if backend == 'triton':
            return self.triton_kernel(params, plan)
        if backend == 'cutile':
            return self.cutile_kernel(params, plan)
        return self.tilelang_kernel(params, plan)

    def cutile_kernel(self, params, plan):
        raise NotImplementedError(f'slice {self.name} has no cuTile lowering')

    def input_shapes(self, plan):
        return plan['valid'], plan['valid']

    def plan_data(self, params, plan):
        return {'pre': plan['pre'], 'post': plan['post'], 'semantics': plan['semantics'],
                'operand': plan['operand'], 'valid': list(plan['valid'])}

    # ---- chain helpers for subclasses ---------------------------------------
    @staticmethod
    def triton_chain(value, steps, shape, operand_expr):
        lines = []
        for step in steps:
            lines += triton_step(value, step, shape, operand_expr)
        return lines

    @staticmethod
    def cutile_chain(value, steps, shape, operand_expr, scalars=False):
        lines = []
        for step in steps:
            lines += cutile_step(value, step, shape, operand_expr, scalars)
        return lines

    @staticmethod
    def tilelang_chain(expr, steps, operand_expr):
        for step in steps:
            expr = tilelang_step(expr, step, operand_expr)
        return expr

    @staticmethod
    def reference_chain(value, steps_name, operand='y'):
        return [f"    for step in PLAN[{steps_name!r}]:",
                f"        {value} = _slice_step({value}, step, {operand}, PLAN['semantics'])"]


IMPORTS = {'triton': 'import triton\nimport triton.language as tl',
           'tilelang': 'import tilelang\nimport tilelang.language as T',
           'cutile': CUTILE_IMPORT}


def tilelang_launch(signature, lines, grid='1', *, params='X, Y, out', call=None,
                    kernel_var='bx', threads='threads', prelude=(), pre_call=(),
                    dynamic_threads=True):
    """Assemble a TileLang @tilelang.jit build/cache/launch wrapper."""
    body = '\n'.join('                ' + line for line in lines)
    pre_decl = '\n'.join('        ' + line for line in prelude)
    pre_block = (pre_decl + '\n') if pre_decl else ''
    kernel_hdr = f'T.Kernel({grid}, threads={threads}) as {kernel_var}' if grid is not None else kernel_var
    call_args = params if call is None else call
    pre_run = ''.join(f'    {line}\n' for line in pre_call)
    if dynamic_threads:
        return (
            f"def build(threads, configs):\n"
            f"    @tilelang.jit(pass_configs=configs)\n"
            f"    def kern():\n"
            f"{pre_block}"
            f"        @T.prim_func\n"
            f"        def main({signature}):\n"
            f"            with {kernel_hdr}:\n"
            f"{body}\n"
            f"        return main\n"
            f"    return kern()\n\n\n"
            f"_KERNELS = {{}}\n\n\n"
            f"def launch({params}, options):\n"
            f"    key = (options['threads'], repr(sorted(options.get('pass_configs', {{}}).items())))\n"
            f"    if key not in _KERNELS:\n"
            f"        _KERNELS[key] = build(options['threads'], options.get('pass_configs'))\n"
            f"{pre_run}"
            f"    _KERNELS[key]({call_args})"
        )
    return (
        f"def build(configs):\n"
        f"    @tilelang.jit(pass_configs=configs)\n"
        f"    def kern():\n"
        f"{pre_block}"
        f"        @T.prim_func\n"
        f"        def main({signature}):\n"
        f"            with {kernel_hdr}:\n"
        f"{body}\n"
        f"        return main\n"
        f"    return kern()\n\n\n"
        f"_KERNELS = {{}}\n\n\n"
        f"def launch({params}, options):\n"
        f"    key = repr(sorted(options.get('pass_configs', {{}}).items()))\n"
        f"    if key not in _KERNELS:\n"
        f"        _KERNELS[key] = build(options.get('pass_configs'))\n"
        f"{pre_run}"
        f"    _KERNELS[key]({call_args})"
    )


def pair_variants(params, backend):
    """Without the pair knob both launch configurations are the first one."""
    if params.get('pair'):
        return
    first, second = {'triton': ('warps', 'warps2'), 'cutile': ('opt', 'opt2')}.get(backend, ('threads', 'threads2'))
    if first in params:
        params[second] = params[first]


def canonical_cutile_forms(params, plan, split_axes):
    """Reset cuTile form knobs that change nothing in this program, so one
    program has one assignment and reduction cores stay meaningful: no
    implicitly promoted operand, no constant to spell as a scalar, or no
    axis that splits into several blocks."""
    from .cast import cutile_partition
    from .chain import BINARY
    steps = list(plan.get('pre', [])) + list(plan.get('post', []))
    if params.get('promote') and not any(step[3] == 'implicit' for step in steps):
        params['promote'] = 0
    if params.get('scalars') and not any(step[0] == 'half' or (step[0] in BINARY and step[3] == 'const')
                                         for step in steps):
        params['scalars'] = 0
    if params.get('split', 1) > 1 and 'shape' in plan:
        _, grid, _ = cutile_partition(plan['shape'], plan['valid'], params['split'], split_axes)
        if grid == (1, 1, 1):
            params['split'] = 1


def legalize_cutile_configs(params):
    """Thread-block clusters exist on Hopper and newer only."""
    if params.get('cfg_target', 'native') not in CLUSTER_TARGETS:
        params['cfg_ctas'] = 1


# cuTile accepts fp8 tiles on sm_90 and newer only (check_dtype_support); the
# GPU in use counts as older, so 'native' programs never ask for fp8.
CUTILE_FP8_TARGETS = ('sm90', 'sm100', 'sm120')


def cutile_dtype_knobs(params, knobs):
    """Replace fp8 dtype knobs a cuTile program's target cannot represent."""
    if params.get('cfg_target', 'native') in CUTILE_FP8_TARGETS:
        return
    for knob in knobs:
        if params.get(knob) in ('f8e4', 'f8e5'):
            params[knob] = 'f16'


def triton_offsets(shape, valid, dynamic):
    """Offsets and mask expressions of a rank-1..3 tile in row-major order."""
    rank = len(shape)
    names = [f'n{i}' for i in range(rank)] if dynamic else [str(v) for v in valid]
    aranges = []
    for i, n in enumerate(shape):
        index = ['None'] * rank
        index[i] = ':'
        suffix = '' if rank == 1 else '[' + ', '.join(index) + ']'
        aranges.append(f'tl.arange(0, {n}){suffix}')
    strides = [math.prod(valid[i + 1:]) for i in range(rank)]
    if dynamic:
        strides = ['*'.join(names[i + 1:]) or '1' for i in range(rank)]
    offs = ' + '.join(f'{a} * {s}' for a, s in zip(aranges, strides))
    mask = ' & '.join(f'({a} < {n})' for a, n in zip(aranges, names))
    return f'({offs})', f'({mask})', names


# backend: (kernel decorator module, wait, launch, store calls of that module)
_PDL = {'cutile': ('ct', 'ct.grid_dependency_control_wait()', 'ct.grid_dependency_control_launch_dependents()',
                   ('store', 'scatter')),
        'triton': ('triton', 'tl.extra.cuda.gdc_wait()', 'tl.extra.cuda.gdc_launch_dependents()', ('store',))}
_PDL_DECORATOR = {'cutile': 'kernel', 'triton': 'jit'}
_PDL_IMPORT = 'import triton.language.extra.cuda  # noqa: F401 (tl.extra.cuda.gdc_*)'


def _pdl_kernel(decorator, backend):
    node = decorator.func if isinstance(decorator, ast.Call) else decorator
    return (isinstance(node, ast.Attribute) and node.attr == _PDL_DECORATOR[backend]
            and isinstance(node.value, ast.Name) and node.value.id == _PDL[backend][0])


def _pdl_store(statement, backend):
    module = 'ct' if backend == 'cutile' else 'tl'
    value = statement.value if isinstance(statement, (ast.Expr, ast.Assign, ast.AnnAssign)) else None
    func = value.func if isinstance(value, ast.Call) else None
    return (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == module
            and (func.attr in _PDL[backend][3] or func.attr.startswith('atomic_')))


def pdl_rewrite(code, mode, backend='cutile'):
    """Insert grid dependency control operations into each @ct.kernel of a
    cuTile program (cfg_pdl): 'wait' or 'launch' as the kernel's first
    statement, 'loop' both as the first statements of every loop body,
    'store' a launch before every store, scatter and atomic statement; a
    kernel without loops or such statements starts with a launch and a wait.
    Returns the code unchanged when it has no kernel to rewrite. For Triton
    the same in every launched @triton.jit kernel (not helpers or combine
    callbacks)."""
    if mode == 'none':
        return code
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    _, wait, launch, _ = _PDL[backend]
    kernels = [node for node in ast.walk(tree)
               if isinstance(node, ast.FunctionDef) and any(_pdl_kernel(d, backend) for d in node.decorator_list)]
    if backend == 'triton':
        # Launched kernels only: a @triton.jit function another one names is
        # a helper or the combine callback of tl.reduce/associative_scan,
        # which must stay pure ("not allowed in a tt.scan callback").
        used = {inner.id for node in kernels for inner in ast.walk(node)
                if isinstance(inner, ast.Name) and inner.id != node.name}
        kernels = [node for node in kernels if node.name not in used]
    inserts = []  # (line index, column, statements)
    for node in kernels:
        found = len(inserts)
        if mode not in ('wait', 'launch'):
            for inner in ast.walk(node):
                if mode == 'loop' and isinstance(inner, (ast.For, ast.While)) and inner.body[0].lineno > inner.lineno:
                    first = inner.body[0]
                    inserts.append((first.lineno - 1, first.col_offset, (wait, launch)))
                elif mode == 'store' and isinstance(inner, ast.stmt) and _pdl_store(inner, backend):
                    inserts.append((inner.lineno - 1, inner.col_offset, (launch,)))
        if len(inserts) == found:
            # 'wait' and 'launch', or a kernel without loops or stores: the
            # kernel's first statements (never an inert knob)
            first = node.body[0]
            statements = {'wait': (wait,), 'launch': (launch,)}.get(mode, (launch, wait))
            if first.lineno > node.lineno:
                inserts.append((first.lineno - 1, first.col_offset, statements))
    if not inserts:
        return code
    lines = code.split('\n')
    for index, column, statements in sorted(set(inserts), reverse=True):
        if lines[index][:column].strip():
            continue  # a statement after another on one line
        lines[index:index] = [' ' * column + statement for statement in statements]
    if backend == 'triton':
        # the module tl.extra.cuda resolves to inside the JIT functions; after
        # a leading __future__ import, which must stay first
        at = max((n.end_lineno for n in tree.body
                  if isinstance(n, ast.ImportFrom) and n.module == '__future__'), default=0)
        lines[at:at] = [_PDL_IMPORT]
    return '\n'.join(lines)
