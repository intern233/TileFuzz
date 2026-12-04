"""Configuration for a TileFuzz campaign."""
from dataclasses import dataclass
from typing import Tuple


@dataclass
class Config:
    # Target DSL backend: 'tilelang', 'triton', or 'cutile'.
    backend: str = "tilelang"
    seed: int = 42
    input_seed: int = 0
    output_dir: str = "results"

    # Feature-slice selection and scheduling.
    slices: Tuple[str, ...] = ()             # empty = all slices supported by backend
    scheduler: str = "stads"                 # 'stads' | 'bayesian' | 'uniform'
    candidates: int = 16                     # AETG candidate pool size per selection
    mutate_prob: float = 0.3                 # local mutation share (stads mode)
    epsilon: float = 0.15                    # uniform exploration floor (stads mode)
    structures: int = 0                      # >0: fixed-structure ablation (K structures per slice)
    structure_dtypes: bool = False           # fixed-structure ablation also varies dtype knobs

    # Knob-space reduction and mechanism-level suppression.
    minimize: bool = True
    minimize_budget: int = 28                # max oracle tests per failure reduction
    max_cores: int = 2                       # max reduced cores tracked per crash bucket
    known_mechanisms: str = ""               # JSON priors path (hot-reloaded)
    known_mechanism_rules: str = ""          # JSON triage rules path (hot-reloaded on every failure)
    known_mechanism_explore: float = 0.05    # default residual exploration rate for known mechanisms

    # Differential checking, selective sanitizer oracle, and layered localization.
    cross_dsl: bool = True
    cross_dsl_backends: Tuple[str, ...] = () # empty = all other installed DSLs
    localize: bool = True
    sanitizer_prob: float = 0.0              # >0: IR-guided compute-sanitizer audit on passing exec tests
    self_diff_prob: float = 0.0              # >0: metamorphic same-backend self-differential oracle on rich IEEE-754 inputs

    # Execution timeouts and persistence.
    compile_timeout: float = 60.0            # seconds per compiled variant
    execute_timeout: float = 60.0            # base execution budget
    save_passed_code: bool = False           # passed/*.py is large; passed/*.json always saved
    max_same_root_cause: int = 0             # 0 = save every failure reproducer


DEFAULT_CONFIG = Config()
