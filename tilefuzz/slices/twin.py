"""Cross-DSL twins: one slice program's semantic plan printed in another DSL.

A slice program's knobs are of two kinds. Semantic knobs (dtypes, shapes,
operation kinds, chain steps, value regimes) decide what the exact reference
computes and on which inputs; lowering knobs (launch configuration, compiler
options, compilation target, a DSL's own spelling) must not change the
result. A twin keeps every knob the other DSL's space also has, takes the
other DSL's default for the rest, legalizes, and is accepted only when its
harness computes the same expected output from the same inputs as the
original's: everything in the two harnesses except the kernel, its launch
and its compilation settings is identical.

Running the twin separates three explanations of a failure:
  - the twin passes: the defect is specific to the failing DSL's compiler;
  - the twin fails the same check: suspect the shared reference, or a layer
    the DSLs share (ptxas, NVVM, the driver);
  - no twin exists (`semantic_differences`): the DSLs give the same knobs
    different meanings (integer division rounding, type promotion, ...),
    which docs/DSL_SEMANTICS.md tabulates.
"""
import re
from dataclasses import dataclass, field

from . import SLICES, make_program
from .base import CONFIG_KNOBS

# Harness lines that name the DSL or its compilation rather than the
# computation: imports, the target redirect, the launch configurations.
_LOWERING_LINE = re.compile(r'^\s*(?:import (?:triton|tilelang|cuda\.tile)\b|from triton\b|from tilelang\b'
                            r'|compile_only = _slice_target\(|for label, options in )')


@dataclass
class Twin:
    program: object
    changed: dict = field(default_factory=dict)  # knobs legalization set differently
    note: str = ''


def semantics(program, config=None):
    """The harness without the kernel, its launch and its compilation
    settings: equal texts compute equal expected outputs from equal inputs."""
    from . import emit_slice
    from .base import pdl_rewrite
    from .emi import emi_rewrite
    slice_ = SLICES[program.slice]
    params = dict(program.params)
    plan = slice_.legalize(params, program.backend)
    code = emit_slice(program, config)
    kernel = slice_.kernel_source(params, plan, program.backend)
    kernel_rw = emi_rewrite(kernel, program.params.get('cfg_emi', 'none'), program.backend)
    if program.backend in ('cutile', 'triton'):
        kernel_rw = pdl_rewrite(kernel_rw, program.params.get('cfg_pdl', 'none'), program.backend)
    code = code.replace(kernel_rw, '<kernel>').replace(kernel, '<kernel>')
    # Drop PDL extra import added by pdl_rewrite (pure lowering)
    code = code.replace('import triton.language.extra.cuda  # noqa: F401 (tl.extra.cuda.gdc_*)\n', '')
    # the cuTile prelude (its launch loader) and cuTile-only runtime helpers belong to the DSL, not to the computation
    from .runtime import CUTILE_IMPORT, SOURCES_CUTILE
    code = code.replace(CUTILE_IMPORT, 'import cuda.tile as ct')
    code = code.replace('\n\n' + SOURCES_CUTILE, '').replace(SOURCES_CUTILE, '')
    lines = [line for line in code.splitlines() if not _LOWERING_LINE.match(line)]
    text = '\n'.join(lines)
    # A program that divides no integer does not depend on the rounding of
    # its integer division (Triton truncates, TileLang and cuTile floor).
    if not re.search(r"\('(?:div|mod)', '", _plan_line(text)):
        text = re.sub(r"'semantics': '(?:trunc|floor)'", "'semantics': '-'", text)
    return text


def _plan_line(text):
    for line in text.splitlines():
        if line.startswith('PLAN = '):
            return line
    return ''


def candidate_params(program, backend):
    """The twin's knobs before legalization: shared knobs kept, the other
    DSL's defaults elsewhere, the target kept when the other DSL has it."""
    slice_ = SLICES[program.slice]
    space = slice_.space(backend)
    params = {}
    for knob, values in space.items():
        value = program.params.get(knob)
        if knob in CONFIG_KNOBS and knob != 'cfg_target':
            params[knob] = values[0]
        elif value is not None and value in values:
            params[knob] = value
        else:
            params[knob] = values[0]
    return params


def twins(program, backends=None, config=None):
    """Twins of a slice program in the other DSLs that compute the same
    expected output. Skipped DSLs are reported by semantic_differences."""
    slice_ = SLICES[program.slice]
    found = []
    reference = semantics(program, config)
    for backend in backends or slice_.backends:
        if backend == program.backend or backend not in slice_.backends:
            continue
        try:
            twin = make_program(program.slice, candidate_params(program, backend), backend)
        except (ValueError, KeyError):
            continue
        if semantics(twin, config) != reference:
            continue
        changed = {k: twin.params[k] for k in twin.params
                   if k in program.params and twin.params[k] != program.params[k]}
        found.append(Twin(twin, changed, f'{program.slice} plan printed in {backend}'))
    return found


def cuda_driver_version():
    """The CUDA driver API version (e.g. 12060), 0 without a driver."""
    import ctypes
    version = ctypes.c_int(0)
    try:
        ctypes.CDLL('libcuda.so.1').cuDriverGetVersion(ctypes.byref(version))
    except (OSError, AttributeError):
        return 0
    return version.value


def executes(program):
    """Does the program's harness run its kernel on this machine? A
    foreign target compiles only, and so does cuTile below CUDA 12.3 (or
    with TILESMITH_CUTILE_COMPAT=0), so a passing harness then shows only
    that the program compiles."""
    if program.params.get('cfg_target', 'native') != 'native':
        return False
    if program.backend == 'cutile':
        # a CUDA 13 driver, or a CUDA 12.3+ one through the harness's loader
        version = cuda_driver_version()
        if version >= 13000:
            return True
        import os
        return version >= 12030 and os.environ.get('TILESMITH_CUTILE_COMPAT', '1') != '0'
    return True


def semantic_differences(program, config=None):
    """{backend: first differing harness line pair} for the DSLs whose
    legalized twin computes something else."""
    slice_ = SLICES[program.slice]
    reference = semantics(program, config).splitlines()
    result = {}
    for backend in slice_.backends:
        if backend == program.backend:
            continue
        try:
            twin = make_program(program.slice, candidate_params(program, backend), backend)
        except (ValueError, KeyError) as exc:
            result[backend] = ('<no legal twin>', str(exc))
            continue
        other = semantics(twin, config).splitlines()
        for a, b in zip(reference, other):
            if a != b:
                result[backend] = (a.strip(), b.strip())
                break
        else:
            if len(reference) != len(other):
                result[backend] = ('<length>', f'{len(reference)} vs {len(other)} lines')
    return result
