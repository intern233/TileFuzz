# TileFuzz

English | [简体中文](README_CN.md)

**TileFuzz** is a feature-slice compiler fuzzer for GPU tile DSLs — supporting **TileLang**, **Triton**, and **cuTile** (`cuda.tile`) within a unified architecture.

## Core Design

1. **Decoupled Feature-Slice Architecture (`tilefuzz/slices/`)**
   - Each of the 32 feature slices (`cast`, `gemm`, `attention`, `attnbwd`, `schedule`, `layout`, `loop`, `memory`, `atomic`, `moe`, `linattn`, `decode`, `bsparse`, `conv`, `gmm`, `wspec`, `pyfront`, `gluon`, `tlayout`, `warp`, `thread`, `dynshape`, `compose`, `scaled`, `reduce`, `scan`, `round`, `math`, `edge`, plus **`special`** IEEE-754/integer boundaries, **`strided`** non-contiguous views, and **`pipeline`** multi-stage producer-consumer compositions) owns a discrete knob space separated into **semantic knobs** and **lowering knobs**.
   - **Auto-introspected combinatorial compilation options** (`tilefuzz/slices/optspace.py`): inspects installed DSL `PassConfigKey` / `CUDAOptions` / `CompilerOptions` via AST to compose conflict-free pairwise pass bundles (TileLang `cfg_pass` + `cfg_pass2`, Triton `cfg_opt_extra`, cuTile `cfg_worker_warps`/`cfg_ctas`).
   - **Block-uniform GPU Tile-EMI metamorphic lifter** (`tilefuzz/slices/emi.py`): injects runtime-opaque dead branches and single-trip loops `(pid * pid + 1) > 0` across all three DSLs while preserving bit-for-bit semantics and cross-DSL twin identity.
   - Fixed-point **legalization** (`Slice.legalize`) resolves cross-knob constraints so generated programs are valid-by-construction rather than rejected by front-end checks.
   - Multi-target compilation reaches `sm_75`/`sm_80`/`sm_90`/`sm_100`/`sm_120` and AMD `gfx90a`/`gfx942`/`gfx950`/`gfx1100` from a single GPU host.

2. **Exact-by-Construction Differential & Hardware-Sanitizer Oracles (`tilefuzz/slices/runtime.py`, `tilefuzz/oracle.py`, `tilefuzz/sanitizer.py`)**
   - Inputs are sampled on an exact dyadic grid ($k \cdot 2^{-f}$) (or exact IEEE-754 special-value bit patterns in `special`) whose domain is tracked through legalization so CPU float64 references agree **bit-for-bit** (`0 ULP`) with GPU execution.
   - Every harness checks out-of-bounds memory canaries (`GUARD = 64`), repeat determinism (2 runs per variant), and paired launch configurations (e.g., different `num_warps`, `threads`, or `opt_level`).
   - Optional selective **`compute-sanitizer` secondary oracle** (`--sanitizer-prob`) audits passing executable kernels under `memcheck`, `synccheck`, `initcheck`, and `racecheck`, strictly filtering out PyTorch/ATen/CUB/cuBLAS frames to catch silent DSL-kernel memory/race faults with 0% false positives.
   - All tests run in isolated POSIX process-group subprocesses with private `TMPDIR` and hard timeout cleanup.

3. **Feedback-Driven Scheduling (`tilefuzz/slices/scheduler.py`, `tilefuzz/slices/bandit.py`)**
   - `--scheduler stads` (default): STADS / Good-Turing expected discovery per second across slices, AETG greedy pairwise knob selection inside a slice, and Zest/FairFuzz rarity-weighted mutation over passing lowering-feature seeds (PTX opcodes, TTGIR ops, CUDA intrinsics).
   - `--scheduler bayesian`: Rare-event-safe Jeffreys-stabilized discounted Empirical-Bayes Thompson Sampling across 5 hierarchical levels (slice, strategy including `crossover`, `exec`/`compile_only` mode, target arch, and EMI/option transform), with idle-age anti-starvation, inverse-frequency 2-way + 3-way core-triple novelty scoring, and symmetric/cross-slice/soft-core quarantine.
   - `--scheduler uniform`: Uniform random sampling baseline for controlled ablations.

4. **Closed-Loop Triage, Minimization, Cross-DSL Twins & Layered Localization**
   - **Knob-space minimization** (`tilefuzz/slices/minimize.py`): one-knob-at-a-time ddmin reduces failing assignments to their minimal triggering core, re-bucketing wrong results and diagnostic-free crashes by canonical core signature.
   - **Hot-reloaded mechanism priors** (`tilefuzz/slices/mechanisms.py`): confirmed bug mechanisms fold duplicate buckets into one species and throttle saturated regions without restarting long campaigns.
   - **Cross-DSL semantic twins** (`tilefuzz/slices/twin.py`): re-emits the reduced semantic plan in the other installed DSLs to separate DSL-specific compiler bugs from shared lower-layer (`ptxas`/NVVM) or reference issues.
   - **Layered localization** (`tilefuzz/localize/`): runs compiler-layer probes (`ptxas -O0`, alternate `ptxas`, `TRITON_INTERPRET=1`, `nvcc -G`, TileLang pass toggles, `tileiras -O0`) and dumps IR/PTX artifacts into `REPORT.md`.

## Quickstart

Core code and CPU unit tests require only Python 3.10+ (standard library). GPU execution requires PyTorch (CUDA) and at least one target DSL (`tilelang`, `triton`, or `cuda-tile`).

```bash
# Run CPU-only unit test suite (all 32 slices x all supported backends)
python3 -B -m unittest discover -s tests -v

# List available feature slices for a backend
python3 main.py --backend tilelang --list-slices
python3 main.py --backend triton   --list-slices
python3 main.py --backend cutile   --list-slices

# Inspect one generated standalone harness (CPU-only)
python3 main.py --backend triton --slices gemm --dump

# Run a GPU fuzzing campaign (with Bayesian scheduler & optional sanitizer oracle)
python3 main.py --backend tilelang -n 500 --seed 42 --scheduler bayesian --sanitizer-prob 0.05 -o results
python3 main.py --backend triton   -n 500 --seed 42 --scheduler bayesian --sanitizer-prob 0.05 -o results
python3 main.py --backend cutile   -n 500 --seed 42 --scheduler bayesian --sanitizer-prob 0.05 -o results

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
│   ├── sanitizer.py             # Selective compute-sanitizer secondary oracle (DSL-frame attributed)
│   ├── triage.py                # Diagnostic normalization, bucketing, Good-Turing/Chao1
│   ├── backends/                # Backend adapters, diagnostics, AST knob inspection, CUDA-12 ptxas compat
│   ├── slices/                  # Shared slice framework + 32 slices + EMI/optspace + STADS/Bayesian schedulers
│   └── localize/                # Compiler-layer probes, inference rules, REPORT.md renderer
├── tools/                       # Offline localization, cross-DSL semantics audit, mechanism priors converter
├── docs/                        # Cross-DSL semantic alignment & layered localization docs
├── tests/                       # CPU-only unit test suite (26 tests)
├── RESEARCH_OPTIMIZATION_REPORT.md # 6 research pillars, sm_89 benchmarks, and verified new bug catalog
└── POTENTIAL_ISSUES.md          # Candid engineering & methodology limitations
```

See [RESEARCH_OPTIMIZATION_REPORT.md](RESEARCH_OPTIMIZATION_REPORT.md) for the research design, controlled `sm_89` evaluation, and verified new bug catalog, and [POTENTIAL_ISSUES.md](POTENTIAL_ISSUES.md) for a candid audit of remaining limitations.
