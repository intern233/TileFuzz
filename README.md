# TileFuzz

English | [简体中文](README_CN.md)

**TileFuzz** is a feature-slice compiler fuzzer for GPU tile DSLs — supporting **TileLang**, **Triton**, and **cuTile** (`cuda.tile`) within a unified architecture.

## Core Design

1. **Decoupled Feature-Slice Architecture (`tilefuzz/slices/`)**
   - Each of the 29 feature slices (`cast`, `gemm`, `attention`, `attnbwd`, `schedule`, `layout`, `loop`, `memory`, `atomic`, `moe`, `linattn`, `decode`, `bsparse`, `conv`, `gmm`, `wspec`, `pyfront`, `gluon`, `tlayout`, `warp`, `thread`, `dynshape`, `compose`, `scaled`, `reduce`, `scan`, `round`, `math`, `edge`) owns a discrete knob space separated into **semantic knobs** (dtypes, ops, shapes, value regimes) and **lowering knobs** (threads/warps, pipelining stages, pass flags, compilation targets).
   - Fixed-point **legalization** (`Slice.legalize`) resolves cross-knob constraints so generated programs are valid-by-construction rather than rejected by front-end checks.
   - Multi-target compilation reaches `sm_75`/`sm_80`/`sm_90`/`sm_100`/`sm_120` and AMD `gfx90a`/`gfx942`/`gfx950`/`gfx1100` from a single GPU host.

2. **Exact-by-Construction Differential Oracle (`tilefuzz/slices/runtime.py`, `tilefuzz/oracle.py`)**
   - Inputs are sampled on an exact dyadic grid ($k \cdot 2^{-f}$) whose domain is tracked through legalization so CPU float64 references agree **bit-for-bit** (`0 ULP`) with GPU execution — eliminating floating-point tolerance guessing.
   - Every harness checks out-of-bounds memory canaries (`GUARD = 64`), repeat determinism (2 runs per variant), and paired launch configurations (e.g., different `num_warps`, `threads`, or `opt_level`).
   - All tests run in isolated POSIX process-group subprocesses with private `TMPDIR` and hard timeout cleanup.

3. **Feedback-Driven Scheduling (`tilefuzz/slices/scheduler.py`, `tilefuzz/slices/bandit.py`)**
   - `--scheduler stads` (default): STADS / Good-Turing expected discovery per second across slices, AETG greedy pairwise knob selection inside a slice, and Zest/FairFuzz rarity-weighted mutation over passing lowering-feature seeds (PTX opcodes, TTGIR ops, CUDA intrinsics).
   - `--scheduler bayesian` (experimental): Cost-aware Bayesian discovery-rate Thompson Sampling unifying slice selection, generation action (`aetg` / `mutate_seed` / `mutate_interesting`), and compilation target under one statistical objective (expected novel bug species per GPU-second).
   - `--scheduler uniform`: Uniform random sampling baseline for controlled ablations.

4. **Closed-Loop Triage, Minimization, Cross-DSL Twins & Layered Localization**
   - **Knob-space minimization** (`tilefuzz/slices/minimize.py`): one-knob-at-a-time ddmin reduces failing assignments to their minimal triggering core, re-bucketing wrong results and diagnostic-free crashes by canonical core signature.
   - **Hot-reloaded mechanism priors** (`tilefuzz/slices/mechanisms.py`): confirmed bug mechanisms fold duplicate buckets into one species and throttle saturated regions without restarting long campaigns.
   - **Cross-DSL semantic twins** (`tilefuzz/slices/twin.py`): re-emits the reduced semantic plan in the other installed DSLs to separate DSL-specific compiler bugs from shared lower-layer (`ptxas`/NVVM) or reference issues.
   - **Layered localization** (`tilefuzz/localize/`): runs compiler-layer probes (`ptxas -O0`, alternate `ptxas`, `TRITON_INTERPRET=1`, `nvcc -G`, TileLang pass toggles, `tileiras -O0`) and dumps IR/PTX artifacts into `REPORT.md`.

## Quickstart

Core code and CPU unit tests require only Python 3.10+ (standard library). GPU execution requires PyTorch (CUDA) and at least one target DSL (`tilelang`, `triton`, or `cuda-tile`).

```bash
# Run CPU-only unit test suite (all 29 slices x all supported backends)
python3 -B -m unittest discover -s tests -v

# List available feature slices for a backend
python3 main.py --backend tilelang --list-slices
python3 main.py --backend triton   --list-slices
python3 main.py --backend cutile   --list-slices

# Inspect one generated standalone harness (CPU-only)
python3 main.py --backend triton --slices gemm --dump

# Run a GPU fuzzing campaign
python3 main.py --backend tilelang -n 500 --seed 42 -o results
python3 main.py --backend triton   -n 500 --seed 42 --scheduler bayesian -o results
python3 main.py --backend cutile   -n 500 --seed 42 -o results

# Resume an interrupted campaign
python3 main.py --resume results/<campaign_dir> -n 500
```

## Ablation & Evaluation Switches

```bash
# Scheduler comparison: uniform vs. stads vs. bayesian
python3 main.py --backend triton -n 1000 --scheduler uniform  -o results_ablation
python3 main.py --backend triton -n 1000 --scheduler stads    -o results_ablation
python3 main.py --backend triton -n 1000 --scheduler bayesian -o results_ablation

# Fixed-structure ablation (K=4 fixed structural programs/slice, varying only shapes & configs)
python3 main.py --backend tilelang -n 1000 --structures 4 -o results_ablation
```

## Offline Tools

```bash
# Localize a saved failure record (or an entire campaign) into REPORT.md + IR dumps
python3 -m tools.localize results/<campaign>/failed/<cause>/failed_*.json --out localized/case1
python3 -m tools.localize --campaign results/<campaign> --out localized/<campaign>

# Measure cross-DSL semantic twin rates across all slices (CPU-only)
python3 -m tools.dsl_semantics --count 100 --seed 0

# Convert curated known_mechanisms.json triage rules into hot-reloaded generation priors
python3 -m tools.mechanism_priors known_mechanisms.json priors.json
```

## Repository Layout

```text
TileFuzz/
├── main.py                      # CLI entry point
├── tilefuzz/
│   ├── cli.py                   # Argument parser & resume defaults
│   ├── config.py                # Campaign configuration dataclass
│   ├── program.py               # SliceProgram IR (flat legalized knob assignment)
│   ├── fuzzer.py                # Main campaign loop (minimize, twins, localize, persistence)
│   ├── oracle.py                # Isolated subprocess execution & bug classification
│   ├── triage.py                # Diagnostic normalization, bucketing, Good-Turing/Chao1
│   ├── backends/                # Backend adapters, diagnostics, AST knob inspection, CUDA-12 ptxas compat
│   ├── slices/                  # Shared slice framework + 29 feature slices + STADS/Bayesian schedulers
│   └── localize/                # Compiler-layer probes, inference rules, REPORT.md renderer
├── tools/                       # Offline localization, cross-DSL semantics audit, mechanism priors converter
├── docs/                        # Cross-DSL semantic alignment & layered localization docs
├── tests/                       # CPU-only unit test suite
└── POTENTIAL_ISSUES.md          # Candid engineering & methodology limitations
```

See [POTENTIAL_ISSUES.md](POTENTIAL_ISSUES.md) for a candid audit of handwritten components, scheduler randomness, coverage proxy limitations, oracle boundaries, and triage caveats.
