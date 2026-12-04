# Potential Issues & Limitations of TileFuzz

This document is a candid technical audit of TileFuzz's current design and implementation — covering handwritten components, randomness/magic constants in scheduling, coverage measurement limits, oracle boundaries, compatibility shims, and triage caveats.

---

## 1. Handwritten Per-Slice Emitters, Legalizers, and Diagnostic Rules

### 1.1 Code-size reality across the 32 feature slices
TileFuzz separates shared fuzzing infrastructure from domain-specific feature slices:
- **Shared slice framework** (`base.py`, `chain.py`, `dtypes.py`, `runtime.py`, `optspace.py`, `emi.py`, `scheduler.py`, `bandit.py`, `minimize.py`, `twin.py`, `mechanisms.py`, `__init__.py`, `schedule_runtime.py`): **~4.7k LOC** (written once, shared across all slices and backends).
- **32 feature slices** (`tilefuzz/slices/*.py`): **~17.5k LOC total** (including `special`, `strided`, and `pipeline`; 29 support TileLang, 26 Triton, 23 cuTile).

Within each slice, defining the knob space and CPU float64 reference is compact, whereas **DSL-specific code emitters and per-DSL legalization rules** account for the bulk of the handwritten code (roughly 40–60% per slice, because TileLang, Triton, and cuTile differ sharply in tile abstractions, masking syntax, memory hierarchy annotations, and type-promotion semantics).

- **Implication / Risk**:
  - Adding a *new* slice covering all 3 DSLs is non-trivial (~300–600 LOC of manual DSL emitter & legalizer work, though only ~100–250 LOC for a single-DSL slice).
  - Empirical concentration helps mitigate maintenance scope: in prior multi-month campaigns, the **top 6 core slices** (`schedule`, `loop`, `memory`, `layout`, `math`, `cast`) accounted for **72.7%** (72/99) of slice-covered bug mechanisms, and the **top 10** accounted for **86.9%** (86/99). Still, long-tail features (e.g., Gluon layouts, warp specialization, sparse block attention) require dedicated handwritten slices.
  - A reviewer could fairly question generality if slices look over-fitted to known bug classes. Slices are designed around general DSL language constructs and operator families rather than individual CVEs, but documenting the core-vs-specialized breakdown clearly is important.

### 1.2 String-coupled diagnostic classification and rejection rules
- `tilefuzz/backends/diagnostics.py`, `tilefuzz/triage.py`, and `_SLICE_REJECTIONS` in `tilefuzz/slices/runtime.py` rely on regexes and substring patterns to separate clean front-end rejections (`unsupported_feature`), resource limits (`shared_memory_overflow`, `register_limit`), and compiler crashes (`triton_pass_failure`, `layout_inference`, etc.).
- **Risk**: Upstream compilers frequently reword error messages on `main`. A reworded rejection can suddenly flood a campaign as a false "crash" bucket; conversely, an overly broad rejection substring could silently suppress a real compiler bug.

### 1.3 Manual knob ordering in `minimize.py`
- `ORDER` and `SIMPLEST` in `tilefuzz/slices/minimize.py` list knob names manually. Newly added slice knobs not listed in `ORDER` are skipped during minimization (though still preserved in `core()`).

---

## 2. Randomness and Magic Constants in the Scheduler

### 2.1 Default STADS scheduler (`--scheduler stads`)
The default scheduler embeds several fixed heuristic probabilities and weights:

| Parameter | Value | Location | Role |
|---|---|---|---|
| `epsilon` | `0.15` | `scheduler.py` | Uniform exploration floor across slices |
| `warmup` | `3` | `scheduler.py` | Minimum round-robin tests per slice before adaptive weighting |
| `cell_weight` ($\alpha$) | `0.25` | `scheduler.py` | Weight of Good-Turing knob-pair singleton rate |
| `lowering_weight` ($\beta$) | `0.25` | `scheduler.py` | Weight of Good-Turing lowering-feature singleton rate |
| `mutate_prob` | `0.30` | `scheduler.py` | Probability of mutating an interesting/lowering seed vs. AETG sampling |
| Seed-pool split | `0.5 / 0.5` | `scheduler.py` | Split between rarity-weighted lowering seeds and recent interesting programs |
| `TARGET_PROB` | `0.35` | `base.py` | Share of sampled programs compiled for foreign/cross-architecture targets |
| `DEFAULT_CONFIG_PROB` | `0.50` | `base.py` | Share of sampled programs forced to default compiler flags |
| `candidates` | `16` | `scheduler.py` | AETG greedy candidate pool size |
| Quarantine decay | `max(0.02, 3/hits)` | `scheduler.py` | Probability of keeping a candidate matching a known reduced core |
| Inline budgets | `0.3*N + 2*B` / `0.1*N + 40` | `fuzzer.py` | Caps on minimization and localization side tests |

- **Risks**:
  - `alpha = beta = 0.25`, `epsilon = 0.15`, `mutate_prob = 0.30`, and `TARGET_PROB = 0.35` were chosen heuristically rather than derived analytically.
  - Some individual slices also contain local sampling biases in their `sample()` overrides (`schedule.py` `MUTATE_PROB`, `round.py` `0.35` float bias, `atomic.py` `0.7` tile-update bias, `mathfn.py` `0.3` rounding-mode bias, `memory.py` `0.5` cuTile bounds bias).

### 2.2 Rare-event-safe Bayesian scheduler (`--scheduler bayesian`)
- `tilefuzz/slices/bandit.py` and `scheduler.py` implement a 5-level cost-aware Jeffreys-stabilized discounted Empirical-Bayes Thompson Sampling scheduler (slices, strategies including `crossover`, `exec`/`compile_only` mode, target arch, and EMI/option transform) with idle-age anti-starvation, inverse-frequency 2-way/3-way novelty scoring, and symmetric/cross-slice/soft-core quarantine.
- **Current status & caveat**: Benchmarked over 6.11h on `sm_89` (`seed=2026`) against 7.24h `stads` (see [RESEARCH_OPTIMIZATION_REPORT.md](RESEARCH_OPTIMIZATION_REPORT.md): +140% buckets on cuTile, +7% on TileLang, +30% overall, 11+ new verified bugs). Remaining caveats: multi-seed 24h statistical ablations remain future work, Thompson Sampling is intentionally stochastic, and the 5 per-slice `sample()` local biases remain.

### 2.3 Non-determinism outside RNG control
- Even with fixed `--seed` and `--input-seed`, GPU execution order (e.g., floating-point atomics or missing-barrier data races), compiler multithreading, and timeout jitter can cause non-deterministic failure reproduction across runs.

---

## 3. Coverage Measurement Limitations

TileFuzz tracks three coverage/feedback metrics — **none of which is true compiler C++/MLIR/LLVM branch coverage**:

1. **Knob-pair cells** (`pairs(params)`): combinatorial pairs of discrete generator inputs. High pair coverage measures *input-space diversity*, not which compiler passes or branches actually executed. Also, inert knob interactions (if any escape `drop_inert_configs`) can inflate apparent cell novelty.
2. **Path features** (`path_features(program)`): position-free abstract ops and dtype conversions derived purely from the slice IR on the CPU.
3. **Lowering features** (`TILESMITH_LOWERING=`): lightweight post-compilation tokens extracted from generated artifacts (PTX opcodes/directives, TTGIR ops/layouts, TileLang CUDA intrinsics, cuTile TileIR ops).
   - **Limitations**:
     - Closed-source backends (`ptxas`, `tileiras`, `cicc`/NVVM) cannot be source-instrumented, so internal optimizer branches remain invisible.
     - Lowering features are only emitted when compilation succeeds (or reaches codegen), so early crash tests yield `lowering = None`.
     - Feature extraction uses regex/text scanning over dumped PTX/IR rather than AST/CFG edge instrumentation, so two semantically different schedules emitting the same PTX opcode set look identical to lowering feedback.
     - Because coverage is a proxy, paper claims must explicitly frame knob-pair and lowering features as **black-box/grey-box diversity proxies**, or supplement evaluation with LLVM/TVM/Triton C++ coverage (`gcov`/`llvm-cov`) on open-source builds if compiler code coverage is required.

---

## 4. Oracle Boundaries & Blind Spots

1. **Exact-dyadic domain vs. special-value coverage**:
   - Most slices remain on exact dyadic grids for zero false positives (`0 ULP` tolerance); the `special` slice now explicitly covers deterministic IEEE-754 `NaN`, `±0.0`, `±Inf`, `±FLT_MAX`, and `INT_MIN`/`INT_MAX`/`UINT_MAX` boundaries, and `strided` covers non-contiguous views, while `round`/`math` cover rounding boundaries. Arbitrary non-dyadic rounding error accumulation across multi-step general kernels still remains outside the exact-oracle envelope.
2. **Exactness assumptions in complex slices**:
   - `attention` / `attnbwd` / `linattn` / `pipeline` rely on sparse/ternary/dyadic constructions where arithmetic stays exact; if an upstream DSL changes default fast-math or TF32/FMA contraction behavior, reference mismatches can occur (which localization flags as `FMA contraction (oracle model)`).
   - `sm_89` FP8 tensor cores have 14-bit MMA accumulation quirks that constrain exact FP8 GEMM domains.
3. **Selective hardware-sanitizer oracle (`--sanitizer-prob`)**:
   - Output canaries (`GUARD = 64`) alone miss out-of-bounds reads and non-corrupting shared-memory races; TileFuzz now supports selective `compute-sanitizer` auditing (`memcheck`, `synccheck`, `initcheck`, `racecheck`, ~7s/audit on cached kernels, ~3.2% total overhead at `0.05` base probability with strict DSL-frame attribution). Because auditing is probabilistic rather than exhaustive on every passing kernel, very rare silent races on unaudited passing tests could still slip through.
4. **Input-seed fixation**:
   - A campaign fixes `--input-seed` (default `0`) across tests for deterministic reproducibility; a data-dependent miscompilation that only triggers on specific bit patterns outside that seed's generated tensor values could be missed.

---

## 5. Cross-Architecture Compile-Only Blind Spot & Compatibility Shims

1. **Compile-only foreign targets catch crashes only**:
   - Compiling for `sm_90`/`sm_100`/`sm_120` or AMD `gfx*` on an `sm_89` host exercises lowering, layout inference, MLIR/TIR passes, and `ptxas`/`tileiras`, **but cannot execute the binary**. Silent wrong-code bugs specific to Hopper WGMMA/TMA, Blackwell `tcgen05`, or AMD MFMA cannot be detected without native hardware.
2. **CUDA 12 compatibility shims (`ptxas_compat.py` and `_slice_cutile_compat`)**:
   - Triton `main` bundles a CUDA 13 `ptxas` whose cubins carry OSABI `0x41` / ABI version `8` headers that CUDA 12 drivers reject (`CUDA_ERROR_INVALID_IMAGE`), and cuTile targets CUDA 13 drivers natively.
   - `ptxas_compat.py` rewrites only the cubin ELF header fields (OSABI `0x41`/ABI `8` → `0x33`/`7` and CUDA 12 `e_flags`) for local execution on `sm_89`/CUDA 12.6, and cuTile's harness loader intercepts cubin loading on CUDA 12.3+.
   - **Risk**: Any bug that manifests *only* under the shim (e.g., ELF metadata or driver loader differences) is an environment artifact rather than a real compiler bug. Every issue reported upstream should be verified against a native driver/toolkit or clearly tagged when the shim is active (disable with `TILESMITH_PTXAS_COMPAT=0` / `TILESMITH_CUTILE_COMPAT=0`).

---

## 6. Triage, Bucketing, and Localization Caveats

1. **Symptom layer ≠ root-cause layer**:
   - Layered localization infers responsibility from probe flips (e.g., if `ptxas -O0` passes, `infer()` reports `ptxas optimizer` with `high` confidence).
   - **Known failure mode**: Changing optimization level can *mask* an upstream compiler bug — for instance, `ptxas -O0` changes instruction scheduling and register pressure, which frequently hides a missing shared-memory synchronization barrier emitted by Triton or TileLang. Probes narrow investigation rapidly, but human inspection of dumped PTX/IR is still mandatory before blaming `ptxas` or filing bugs.
2. **Bucket splitting vs. bucket merging**:
   - Automatic bucketing (`triage.py`) normalizes numbers/addresses and hashes the diagnostic + frame + backend detail. One root compiler defect can still split across multiple buckets (different assertions or reduced cores), while a generic crash signature can occasionally merge two distinct bugs if `diagnostic_free()` does not catch it.
3. **Human-in-the-loop mechanism curation**:
   - `known_mechanisms.json` and `tools/mechanism_priors.py` rely on periodic human (or analyst-assisted) triage to author mechanism rules. Without curated rules, the fuzzer falls back to per-bucket reduced-core quarantine (`SliceScheduler.known`), which suppresses exact core repeats but does not merge distinct buckets of the same underlying bug.
4. **Disk and cache footprint in long campaigns**:
   - Saving `.json` metadata for every passed test and full `.py` + `.localize/` IR dumps for failures accumulates thousands of small files over multi-day campaigns, and compiler caches (`TRITON_CACHE_DIR`, `TILELANG_CACHE_DIR`, `CUDA_TILE_TEMP_DIR`) grow unboundedly unless periodically pruned or isolated per campaign.
