"""Localization probes: change one compilation layer while keeping program and oracle fixed.

  Triton    front end -> TTIR/TTGIR passes (MLIR) -> LLVM IR -> NVPTX -> PTX -> ptxas -> cubin
  TileLang  TileLang/TVM passes (TIR) -> CUDA C++ codegen -> nvcc (NVVM + ptxas) -> cubin
  cuTile    Python front end -> Tile IR bytecode -> tileiras -> cubin

A probe that makes a failure disappear implicates the layer it changed;
one that preserves the same failure exonerates that layer.
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Probe:
    name: str
    layer: str
    description: str
    env: dict = field(default_factory=dict)
    pass_configs: dict = field(default_factory=dict)
    dump: bool = False
    only_wrong: bool = False
    native_only: bool = False
    cuda_only: bool = True


TRITON = (
    Probe("rerun", "none", "Same program, same settings (reproducibility).", cuda_only=False),
    Probe(
        "ptxas_O0",
        "ptxas optimizer",
        "ptxas without optimization (DISABLE_PTXAS_OPT=1).",
        env={"DISABLE_PTXAS_OPT": "1"},
    ),
    Probe(
        "ptxas_alt",
        "ptxas release",
        "Another ptxas binary (TRITON_PTXAS_PATH).",
    ),
    Probe(
        "fp_fusion_off",
        "FMA contraction",
        "Disable multiply-add contraction (TRITON_DEFAULT_FP_FUSION=0).",
        env={"TRITON_DEFAULT_FP_FUSION": "0"},
        only_wrong=True,
    ),
    Probe(
        "interpreter",
        "Triton compiler",
        "Triton interpreter instead of compilation (TRITON_INTERPRET=1).",
        env={"TRITON_INTERPRET": "1"},
        only_wrong=True,
        native_only=True,
    ),
    Probe(
        "dump",
        "none",
        "TTIR, TTGIR, LLVM IR, PTX, and cubin of every kernel (TRITON_KERNEL_DUMP=1).",
        env={"TRITON_KERNEL_DUMP": "1", "TRITON_ALWAYS_COMPILE": "1"},
        dump=True,
        cuda_only=False,
    ),
)

TRITON_PTXAS_LEVELS = tuple(
    Probe(
        f"ptxas_O{level}",
        "ptxas optimizer",
        f"ptxas --opt-level {level} (PTXAS_OPTIONS).",
        env={"PTXAS_OPTIONS": f"--opt-level {level}"},
    )
    for level in (1, 2)
)

TILELANG = (
    Probe("rerun", "none", "Same program, same settings (reproducibility).", cuda_only=False),
    Probe(
        "ptxas_O0",
        "ptxas optimizer",
        "nvcc -Xptxas -O0 (tl.device_compile_flags).",
        pass_configs={"tl.device_compile_flags": ["-Xptxas", "-O0"]},
    ),
    Probe(
        "device_debug",
        "NVVM and ptxas",
        "nvcc -G: disable device optimization in NVVM and ptxas.",
        pass_configs={"tl.device_compile_flags": ["-G"]},
    ),
    Probe(
        "fmad_off",
        "FMA contraction",
        "nvcc --fmad=false.",
        pass_configs={"tl.device_compile_flags": ["--fmad=false"]},
        only_wrong=True,
    ),
    Probe(
        "no_unswitch",
        "TileLang loop unswitching",
        "tl.disable_loop_unswitching.",
        pass_configs={"tl.disable_loop_unswitching": True},
        cuda_only=False,
    ),
    Probe(
        "no_smem_reuse",
        "TileLang shared-memory planning",
        "tl.disable_shared_memory_reuse (no buffer reuse or merging).",
        pass_configs={"tl.disable_shared_memory_reuse": True},
        cuda_only=False,
    ),
    Probe(
        "no_vectorize256",
        "TileLang vectorization",
        "tl.disable_vectorize_256.",
        pass_configs={"tl.disable_vectorize_256": True},
        cuda_only=False,
    ),
    Probe(
        "no_async_specialize",
        "TileLang Hopper lowering",
        "tl.disable_tma_lower, tl.disable_warp_specialized, tl.disable_wgmma.",
        pass_configs={
            "tl.disable_tma_lower": True,
            "tl.disable_warp_specialized": True,
            "tl.disable_wgmma": True,
        },
    ),
    Probe(
        "dump",
        "none",
        "IR after every TileLang pass, CUDA source, PTX, and cubin.",
        dump=True,
        cuda_only=False,
    ),
)

CUTILE = (
    Probe("rerun", "none", "Same program, same settings (reproducibility)."),
    Probe(
        "opt0",
        "tileiras optimizer",
        "tileiras at optimization level 0 for every variant.",
        env={"TILESMITH_CUTILE_OPT_LEVEL": "0"},
    ),
    Probe("dump", "none", "Tile IR (text and bytecode) of every kernel.", dump=True),
)

PROBES = {"triton": TRITON, "tilelang": TILELANG, "cutile": CUTILE}


def select(backend: str, wrong: bool, native: bool, cuda: bool, hopper: bool = False):
    """Return probes applicable to this backend, failure kind, and target."""
    chosen = []
    for probe in PROBES[backend]:
        if probe.only_wrong and not wrong:
            continue
        if probe.native_only and not native:
            continue
        if probe.cuda_only and not cuda:
            continue
        if probe.name == "no_async_specialize" and not hopper:
            continue
        chosen.append(probe)
    return chosen


TILELANG_PREAMBLE = """# --- TileFuzz localization probe: merge pass_configs into every build ---
import tilelang as _tilesmith_tilelang
_tilesmith_jit = _tilesmith_tilelang.jit
_TILESMITH_PROBE_CONFIGS = {configs!r}


def _tilesmith_probe_merge(pass_configs):
    merged = dict(pass_configs or {{}})
    for key, value in _TILESMITH_PROBE_CONFIGS.items():
        if key == 'tl.device_compile_flags':
            merged[key] = list(merged.get(key) or []) + list(value)
        else:
            merged[key] = value
    return merged


def _tilesmith_probe_jit(*args, pass_configs=None, **kwargs):
    return _tilesmith_jit(*args, pass_configs=_tilesmith_probe_merge(pass_configs), **kwargs)


_tilesmith_probe_jit.tilesmith_merge = _tilesmith_probe_merge
_tilesmith_tilelang.jit = _tilesmith_probe_jit
_tilesmith_compile = getattr(_tilesmith_tilelang, 'compile', None)
if _tilesmith_compile is not None:
    def _tilesmith_probe_compile(*args, pass_configs=None, **kwargs):
        return _tilesmith_compile(*args, pass_configs=_tilesmith_probe_merge(pass_configs), **kwargs)
    _tilesmith_probe_compile.tilesmith_merge = _tilesmith_probe_merge
    _tilesmith_tilelang.compile = _tilesmith_probe_compile
# --- end of probe ---
"""


def with_pass_configs(code: str, configs: dict) -> str:
    """Wrap a TileLang harness so `configs` merges into every @tilelang.jit/compile call."""
    if not configs:
        return code
    lines = code.splitlines(keepends=True)
    at = 0
    for i, line in enumerate(lines):
        if line.startswith("from __future__"):
            at = i + 1
    return "".join(lines[:at]) + TILELANG_PREAMBLE.format(configs=configs) + "".join(lines[at:])
