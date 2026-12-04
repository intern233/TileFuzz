"""Standalone helpers embedded into slice harnesses (modular assembly facade).

Splits the embedded runtime into three independent modules so generated harnesses
only embed the helpers they actually execute:
  - runtime_core.py   : value generators, cast/step reference, guarded output,
                        exact compare, rejection classifier, target redirect,
                        and lowering feature extraction (all backends).
  - runtime_math.py   : IEEE/rational rounding, math eval, special/ULP checks
                        (attention, bsparse, decode, math, round, special).
  - runtime_cutile.py : CUDA 12 cubin loader, toolkit lookup, Tile IR remarks,
                        and cuTile compile/launch wrappers (cutile backend only).
"""
from .runtime_core import (
    CORE_HELPERS,
    SOURCES_CORE,
    _SLICE_AMD,
    _SLICE_INTERNAL,
    _SLICE_REJECTIONS,
    _SLICE_TARGET_REJECTIONS,
    _SLICE_TARGETS,
    _slice_bits,
    _slice_cast,
    _slice_compare,
    _slice_lowering,
    _slice_output,
    _slice_reject,
    _slice_sparse,
    _slice_step,
    _slice_storage,
    _slice_target,
    _slice_values,
)
from .runtime_cutile import (
    CUTILE_HELPERS,
    CUTILE_IMPORT,
    SOURCES_CUTILE,
    _slice_cutile_build,
    _slice_cutile_compat,
    _slice_cutile_features,
    _slice_cutile_image,
    _slice_cutile_launch,
    _slice_cutile_toolkit,
    _slice_edge,
)
from .runtime_math import (
    MATH_HELPERS,
    SOURCES_MATH,
    _SLICE_FORMATS,
    _slice_fnext,
    _slice_fround,
    _slice_fsqrt,
    _slice_ftz,
    _slice_int_range,
    _slice_mcheck,
    _slice_meval,
    _slice_mvalues,
    _slice_round,
    _slice_round_values,
    _slice_tensor,
    _slice_values_of,
    _slice_wrap,
)


def runtime_sources(backend: str = 'cutile', *, math: bool = False) -> str:
    """Assemble only the embedded runtime helpers needed for (backend, slice)."""
    parts = [SOURCES_CORE]
    if math:
        parts.append(SOURCES_MATH)
    if backend == 'cutile':
        parts.append(SOURCES_CUTILE)
    return '\n\n'.join(parts)


HELPERS = CORE_HELPERS + MATH_HELPERS + CUTILE_HELPERS
# Backward-compatible superset for any direct caller importing SOURCES.
SOURCES = runtime_sources('cutile', math=True)
