# TileFuzz Research Optimization Report (12-Hour Campaign on `sm_89`)

## 1. Motivation & Structural Blind Spots of Baseline TileFuzz (`v1`)

Auditing baseline `TileFuzz` (`v1`, `--scheduler stads`, 29 feature slices) revealed six structural blind spots that left entire classes of GPU tile compiler bugs unreachable regardless of fuzzing duration:

1. **Single-Flag Static Compilation Presets**: TileLang only toggled 17 hand-listed single passes (`cfg_pass`), never composing pairwise pass interactions or testing newer `PassConfigKey` / `tirx.Simplify` passes; Triton exposed no `CUDAOptions` toggles (`disable_lsr`, `sched4reg`, `num_ctas`, `clc`, `max_occupancy`); cuTile never varied `num_worker_warps`.
2. **Rigid Straight-Line Control Flow**: Generated slice kernels lacked runtime-opaque control-flow structures (diamonds, dead branches, opaque single-trip loops), leaving CFG simplification, phi-node layout merging, live-range splitting, and liveness analyses largely unstressed.
3. **Restricted Input Geometry & Value Domain**: Almost all slices assumed contiguous, 16-byte-aligned tensors on finite dyadic grids — missing non-contiguous strided views (`offset`, `row_pad`, `step_row`, `bcast_col`, `T.dynamic` strides) and IEEE-754 special values (`NaN`, `±0.0`, `±Inf`, `INT_MIN`/`INT_MAX`).
4. **Single-Skeleton Isolation**: Every slice tested one algorithmic skeleton in isolation (GEMM, scan, reduction, transpose, or atomic), missing cross-stage producer-consumer layout transitions (e.g., TensorCore MMA accumulator fragment feeding directly into a prefix scan, column reduction, in-tile transpose, chained GEMM, or cross-CTA atomic).
5. **Functional-Only Oracle**: 0-ULP output checks plus output canaries (`GUARD = 64`) cannot catch silent out-of-bounds reads, uninitialized shared-memory reads, warp-barrier divergence, or shared-memory data races that happen not to corrupt outputs on a single run.
6. **Stationary Heuristic Scheduling & Quarantine Gaps**: STADS Good-Turing singletons lock onto quarantined bugs (`count = 1` forever), AETG binary pair coverage saturates early without exploring 3-way interactions, and per-slice exact-key quarantine fails to suppress cross-slice or symmetric compiler-flag crash storms.

---

## 2. Six Research Pillars Implemented Across Two Controlled Iterations

### Iteration 1 (`9d85b2c` + `8f47856`, Pillars 1–4)
- **Pillar 1 — Auto-Introspected Combinatorial Option Composition** ([optspace.py](tilefuzz/slices/optspace.py), [inspect_dsl.py](tilefuzz/backends/inspect_dsl.py), [base.py](tilefuzz/slices/base.py)):
  - Pure AST introspection of each installed DSL (`PassConfigKey`, `CUDAOptions`, `CompilerOptions`) filters semantics-preserving compiler flags automatically.
  - Expands TileLang from 17 → **32** verified passes (including nested `tirx.Simplify` options) with orthogonal **`cfg_pass2`** enabling all conflict-free $\binom{32}{2}$ pairwise pass bundles; adds Triton `cfg_opt_extra` bundles (`no_lsr`, `sched4reg`, `no_overflow`, `coop`, `occ2`, `lsr_sched`, `occ_sched`, Hopper `ctas2`, Blackwell `clc`); adds cuTile `cfg_worker_warps ∈ (0, 1, 2, 4, 8)` and Hopper+ `cfg_ctas ∈ (1, 2, 4)`.
- **Pillar 2 — Block-Uniform GPU Tile-EMI Metamorphic AST Lifter** ([emi.py](tilefuzz/slices/emi.py)):
  - Adapts Equivalence Modulo Inputs (Le et al., PLDI'14) to GPU SIMT tile DSLs via a block-uniform runtime-opaque invariant `(pid * pid + 1) > 0` across 5 modes (`none`, `opaque_if`, `dead_else`, `opaque_loop`, `if_and_loop`) in TileLang, Triton, and cuTile — preserving 100% bit-for-bit semantics and cross-DSL twin equivalence while avoiding intra-warp divergence.
- **Pillar 3 — Exact-Oracle Special-Value & Non-Contiguous Strided Slices** ([special.py](tilefuzz/slices/special.py), [strided.py](tilefuzz/slices/strided.py)):
  - `special`: deterministic IEEE-754 `NaN`, `±0.0`, `±Inf`, `±FLT_MAX`, and `INT_MIN`/`INT_MAX`/`UINT_MAX` boundary tables with exact `_slice_mcheck` (`NaN` equivalence and signed-zero bit checks).
  - `strided`: 8 non-contiguous view layouts (`row_pad`, `col_major`, `step_col`, `step_row`, `bcast_row`, `bcast_col`, `offset`, `unit_axis`) using static and `T.dynamic` `T.StridedTensor` in TileLang, explicit strides in Triton, and strided views/`ct.gather` in cuTile.
- **Pillar 4 — Non-Stationary Discounted Empirical-Bayes Bandit & 3-Way Novelty** ([bandit.py](tilefuzz/slices/bandit.py), [scheduler.py](tilefuzz/slices/scheduler.py)):
  - Replaces static Good-Turing singletons with exponentially discounted discovery tracking, empirical `exec`/`compile_only` mode-mixture calibration, 4th hierarchical `transform_bandit` (`default`, `opt_bundle`, `emi`, `emi_and_opt`), `crossover` strategy splicing rare lowering seeds with interesting configs, and inverse-frequency 2-way pair + 3-way `core_triples` candidate scoring.

### Iteration 2 (`4f90726`, Pillars 5–6 + Empirical Bandit/Quarantine Fixes from Iteration 1)
Inspecting live 2.32h telemetry from Iteration 1 (`v2`) uncovered three concrete algorithmic pathologies that directly guided Iteration 2:
1. **Rare-Event Beta-Pole Collapse (Diagnosed & Fixed)**: Under rare bug rates ($p_{\text{bar}} \approx 0.3\%$ in cuTile, $1.5\%$ in Triton), naive `alpha = s_eff + m0 * p_pred` with fixed $m_0 = 2$ drove $\alpha \to 0.001 \ll 1$, creating a `Beta(0.001, 50)` pole at zero whose samples were $< 10^{-20}$. Consequently, cuTile collapsed **62.3%** onto `slice=round` and **80.1%** onto `aetg + default`. Fixing the prior shape to the **Jeffreys non-informative floor** ($\alpha_0 = 0.5$, $\beta_0 = \alpha_0 (1 - p_{\text{eff}}) / p_{\text{eff}}$ with $p_{\text{eff}} = \mathrm{clip}(p_{\text{pred}}, 0.005, 0.5)$), tightening discounting ($\gamma = 0.985$, $\gamma_{\text{idle}} = 0.992$), and adding cold-start `warmup=2` completely eliminated collapse across all 3 DSLs.
2. **2-Stage `exec`/`compile_only` Target Hierarchy**: Flat target selection diluted executable `native` tests down to 17.5% in cuTile (1 `exec` vs. 4 compile-only Blackwell targets). Selecting mode (`exec` vs. `compile_only`) first via a 2-arm `mode_bandit` restored cuTile `exec` share to **45.8%** (1,398 tests, yielding 16/25 bug species and 14 `wrong_result` triggers).
3. **Symmetric, Cross-Slice & Soft-Core Quarantine**: Treating `{cfg_pass, cfg_pass2}` symmetrically in `matches()`, generalizing pure compiler-transformation cores across slices (`global_cores`), and inferring parameter intersections for unminimized repeat storms (`soft_cores`) increased redundant candidate avoidance from `7` (`v1`) to **`3,733`** (`v3`). Post-campaign inspection of Triton's `v3` run further revealed that `cfg_target` alone was too coarse for `global_cores` (suppressing `sm80`/`sm90` globally after dtype bugs across slices); we excluded coarse `cfg_target`-only cores from `global_cores` and added a regression test.
4. **Pillar 5 — Multi-Stage Producer-Consumer Pipeline Composition** ([pipeline.py](tilefuzz/slices/pipeline.py)):
   - Fuses `GEMM` $\to$ `{row_max_sub, row_sum_add, col_sum_add, cumsum_row, transpose_add}` $\to$ `{cast_store, clamp_cast, chain_gemm, atomic_colsum}` with exact small ternary integers (`{-1, 0, 1}`) for 0-ULP deterministic checking (including cross-CTA `atomic_add`) across all 3 DSLs (total now **32 slices**: 29 TileLang, 26 Triton, 23 cuTile).
5. **Pillar 6 — Selective `compute-sanitizer` Secondary Oracle** ([sanitizer.py](tilefuzz/sanitizer.py), `--sanitizer-prob`):
   - Audits passing executable kernels selectively under `memcheck`, `synccheck`, `initcheck`, and `racecheck` (~7.1s/audit on cached kernels), filtering out all PyTorch/ATen/CUB/cuBLAS frames so only DSL kernel violations are reported (verified 12/12 clean across all 3 DSLs × 4 tools on `sm_89`).

### Iteration 3 (Pillars 7–10: Oracle, Scheduling & Schema Generalization)
Directly addressing the structural limitations identified in Iteration 2 (random sanitizer sampling, dyadic-only exact oracles, context-blind independent bandits, and manual per-slice compiler knob wiring):
1. **Pillar 7 — Lowered-IR-Guided Hardware Sanitizer Verification** ([sanitizer.py](tilefuzz/sanitizer.py), [fuzzer.py](tilefuzz/fuzzer.py)):
   - Replaces blind random tool sampling with a lightweight risk scorer `lowering_risk_profile(program, lowering)` over observed PTX/IR/CUDA lowering tokens (`cp.async`, `ldmatrix`, `mma`, `bar.sync`, `shfl`, `cast:uint4`, `atom`, `local_alloc`, `buf_dyn_shmem`) plus compiler-transform modifiers.
   - Scales audit probability proportionally to hardware-fault risk, boosts novel lowering paths (`1.4×`), routes each audit to the matching tool (`racecheck` / `synccheck` / `memcheck` / `initcheck`), and de-duplicates already-clean `(risk_signature, tool)` profiles (`0.15×`).
2. **Pillar 8 — Metamorphic Same-Backend Self-Differential Oracle on Rich IEEE-754 Inputs** ([diff_oracle.py](tilefuzz/diff_oracle.py), [oracle.py](tilefuzz/oracle.py), `--self-diff-prob`):
   - Breaks the dyadic-integer input restriction without needing a bit-exact Python reference: given a passing native program $P$, automatically derives a semantics-preserving same-backend peer $P_{\text{peer}}$ along Tile-EMI (`cfg_emi`), TileLang pass bundles (`cfg_pass`/`cfg_pass2`), cuTile `worker_warps`/`occupancy`/`opt:k>0`, or Triton `cfg_opt_extra`/`maxnreg`/`stages` (never toggling `cfg_fusion` or `cfg_ftz`).
   - Executes both in one isolated subprocess; for pure floating-point deterministic kernels (no integer/floor/`select`/`argmax` discontinuities), hooks `_slice_values` to inject full-mantissa non-dyadic IEEE-754 inputs + `±0.0` + near-subnormals (`1e-4`, `6.1e-5`), checking exact NaN/Inf agreement and FMA-aware tolerances (verified **15/15 PASS, 0% false positives** across all 3 DSLs on `sm_89`).
3. **Pillar 9 — Hierarchical Contextual Empirical-Bayes Bandit & Bug-Core Boundary Mutation** ([bandit.py](tilefuzz/slices/bandit.py), [scheduler.py](tilefuzz/slices/scheduler.py)):
   - Upgrades `target_bandit` and `transform_bandit` to `ContextualDiscoveryBandit`, partially pooling conditional `(slice, arm)` Beta posteriors toward the marginal `DiscoveryBandit` posterior mean with Jeffreys floor ($\alpha_0 = 0.5$) and idle-age restoration — allowing slice-specific specialization (e.g., `pipeline × emi_and_opt`, `strided × sm100`) without fragmenting cold-start statistics.
   - Adds a 5th scheduling strategy, **`mutate_core_boundary`**, which pins $|C|-1$ knobs of a minimized/soft bug core $C$ and perturbs 1 core knob away from $C$ (escaping quarantine at Hamming distance 1 inside the same fault neighborhood).
4. **Pillar 10 — Declarative Auto-Introspected Knob Schema, AMD Pairwise Option Composition & Multi-Branch `switch_cfg` EMI** ([knob_schema.py](tilefuzz/slices/knob_schema.py), [inspect_dsl.py](tilefuzz/backends/inspect_dsl.py), [optspace.py](tilefuzz/slices/optspace.py), [emi.py](tilefuzz/slices/emi.py)):
   - Unifies shared compiler knobs behind a declarative `KnobSpec` registry (`COMMON_KNOB_SCHEMAS`) + AST introspection (`PassConfigKey`: 63→44 safe; Triton `CUDAOptions`/`HIPOptions`/knobs: 28+25→24 safe; cuTile `CompilerOptions`: 4→3 safe).
   - Extends Triton AMD compilation from single-option `cfg_amd` to orthogonal conflict-free **pairwise `cfg_amd + cfg_amd2`** (`kpack2+nonk32`, `coexec+nobuffer`, `coop_hip+smallrange`, plus RDNA-gated `wgp_cu` on `gfx1100`, verified 4/4 on `sm_89` compile-only) and excludes `ctas2` from `gluon` (`ctas_per_cga=1`).
   - Adds a 6th Tile-EMI mode, **`switch_cfg`**, using the block-uniform number-theoretic invariant `(bid * bid + 1) % 3 ∈ {1, 2}` (never `0`) to form 3-way multi-branch `if/elif/else` diamonds (verified 9/9 PASS across TileLang, Triton, and cuTile on `sm_89`).

---

## 3. Controlled Empirical Evaluation on `sm_89`

All campaigns ran on the same NVIDIA `sm_89` GPU server (CUDA 12.6, TileLang `0.1.16+git640fdcae`, Triton `3.9.0+gitd11dc0be`, cuTile `9.9.99`, PyTorch `2.4.0+cu124`) with identical `seed=2026` and `input_seed=0`. Untagged buckets are non-noise failure buckets that did not match any known mechanism rule in the 4-day baseline `known_mechanisms.json` corpus.

### 3.1 Matched 6.0-Hour Comparison (`v1 stads` vs. `v2 iter1` vs. `v3 iter2`)

| Backend | Campaign | Elapsed | Tests | Lowering Feats | Non-Noise Buckets (@6.0h / Full) | Hourly Bucket Curve (`H1..H6`) | `wrong_result` Triggers | Untagged Potential New | Avoided Redundant |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| **cuTile** | `v1` (`stads`, 29 sl.) | 7.24h | 4,221 | 581 | 10 / 13 | `3, 5, 6, 6, 9, 10` | 2 (0 untagged) | 0 | 2 |
| **cuTile** | `v2` (`bayesian` Iter 1) | 2.32h | 1,245 | 417 | — / 5 | `2, 3, 5` *(collapse)* | 0 | 0 | 34 |
| **cuTile** | **`v3` (`bayesian` Iter 2)** | **6.11h** | **3,050** | **487** | **24 / 25 (+140%)** | **`4, 7, 11, 17, 20, 24`** | **14** | **3** | **275** |
| **TileLang** | `v1` (`stads`, 29 sl.) | 7.24h | 1,778 | 407 | 30 / 34 | `5, 12, 19, 22, 26, 30` | 3 (0 untagged) | 0 | 5 |
| **TileLang** | `v2` (`bayesian` Iter 1) | 2.32h | 516 | 257 | — / 8 | `5, 7, 8` | 2 | 2 | 0 |
| **TileLang** | **`v3` (`bayesian` Iter 2)** | **6.11h** | **1,442** | **343** | **32 / 33 (+7%)** | **`4, 10, 14, 26, 31, 32`** | **1** | **7** | **1,460** |
| **Triton** | `v1` (`stads`, 29 sl.) | 7.24h | 3,689 | 1,619 | 10 / 11 | `4, 9, 9, 9, 10, 10` | 0 | 2 | 0 |
| **Triton** | `v2` (`bayesian` Iter 1) | 2.32h | 1,071 | 919 | — / 11 | `7, 10, 11` | 0 | 3 *(2 real)* | 109 |
| **Triton** | `v3` (`bayesian` Iter 2) | 6.11h | 3,048 | 1,373 | 9 / 9 | `7, 8, 8, 8, 9, 9` | 0 | 1 | 1,998* |
| **ALL 3** | **`v1` @ 6.0h** | **6.0h** | ~8,241 | — | **50** | `12, 26, 34, 37, 45, 50` | — | **1** | 7 |
| **ALL 3** | **`v3` @ 6.0h (6.11h)** | **6.11h** | **7,540** | — | **65 (67) (+30%)** | **`15, 25, 33, 51, 60, 65`** | **15** | **11** | **3,733** |

*\*Triton `v3` `avoided=1,998` revealed that `global_cores` over-generalized `cfg_target` alone (`sm80`/`sm90`) after Hour 1; fixed post-campaign in `scheduler.py`.*

### 3.2 Ablation Evidence: Fixing Rare-Event Beta-Pole Collapse (`v2` → `v3` on cuTile)

| Metric (cuTile) | `v2` (Naive `m0 * p_pred`, 2.32h) | `v3` (Jeffreys $\alpha_0=0.5$ + 2-Stage Mode, 6.11h) |
|---|---:|---:|
| Top slice share | `round`: **62.3%** (650/1,043) | `compose`: **16.7%** (510/3,050); min slice = 62 tests (**0 starved**) |
| Strategy split (`aetg` / `mut_seed` / `mut_int` / `cross`) | **81.6%** / 6.5% / 5.3% / 6.6% | **30.8%** / 16.2% / 26.7% / 24.7% |
| Transform split (`def` / `opt` / `emi` / `emi+opt`) | **80.1%** / 7.0% / 7.2% / 5.7% | **30.8%** / 20.5% / 18.7% / 28.4% |
| `exec` (`native`) mode share | **17.5%** (0 silent bugs) | **45.8%** (16/25 bug species, **14 `wrong_result`**) |
| Failures per unique bucket (repeat ratio) | **10.8×** (54 / 5) | **2.16×** (54 / 25) |

### 3.3 Pillar Effectiveness Telemetry (`v3`, 6.11h)
- **TileLang transforms**: `default` yielded 1 bug in 100 tests (**1.0%**); `emi` yielded 12/385 (**3.1%**); `opt_bundle` yielded 15/402 (**3.7%**); **`emi_and_opt` yielded 22/513 (4.3%, 4.3× default)**. Across strategies, **`crossover` led all arms** (16 bug species in 402 tests vs. `aetg` 13, `mutate_interesting` 14, `mutate_seed` 9).
- **cuTile transforms & modes**: `exec` mode discovered **16** bug species vs. `compile_only` **9**; `emi_and_opt` discovered **11** species and `P1:warps` participated in 10/25 buckets.
- **Pillar 6 (`compute-sanitizer`)**: Executed **302 independent audits** on passing executable kernels (TileLang: 62 in 506s; Triton: 99 in 737s; cuTile: 141 in 897s — **7.08s/audit**, **3.2% of total GPU time**, **0% false positives**, 0 latent memory/race faults detected across audited passing tests).

---

## 4. Verified Catalog of Brand-New Compiler Bugs Unreachable by `TileFuzz v1`

Every bug below was independently re-verified on `sm_89` with deterministic **ON vs. OFF ablation controls** (toggling only the triggering pillar knob passes cleanly) and cross-DSL twin verification where applicable.

### 4.1 NVIDIA cuTile (`cuda-tile 9.9.99` / `tileiras`) — 4 Verified Bugs (3 Silent Miscompilations + 1 Optimizer Crash)

| ID | Pillar | Bug Kind | Minimal Reproducer & Ablation Proof | Cross-DSL Twin |
|---|---|---|---|---|
| **CT-NEW-1** | **Pillar 5** (`pipeline`) | **Silent Miscompilation** (`wrong_result:16a04e5c8f`) | `ct.mma(a, b, acc)` $\to$ `ct.cumsum(acc, axis=1)` silently outputs corrupted cross-lane scan values (944/1024 wrong, e.g., row 0 got `[5, -5, 2, 2, -4, 2, -3, 6]` vs. expected `[5, 0, 0, 2, -2, 0, -2, 4]`) across **all `opt_level ∈ {0, 1, 2, 3}`**. Control `row_sum_add` and standalone `ct.load -> ct.cumsum` **PASS** bit-for-bit. Root cause: `tileiras` lowers `tileir:scan` directly on the `sm_89` TensorCore `mmaf` accumulator fragment without layout conversion. | **PASS** (Triton & TileLang) |
| **CT-NEW-2** | **Pillar 1** (`cfg_worker_warps=1`) | **Silent Miscompilation** (`wrong_result:2bbe032254`) | `compose` (`op1='cumsum'`, `op4='affine'`, `emi='none'`) silently outputs `23.0` instead of `486.0` (4064/4096 wrong) **only** at `num_worker_warps=1`. Controls `num_worker_warps ∈ {default, 2, 4, 8}` **ALL PASS**. | **PASS** (Triton) |
| **CT-NEW-3** | **Pillar 1** (`cfg_worker_warps=1`) | **Silent Miscompilation** (`wrong_result:5cff85431c`) | 3D `scan` (`shape='8x2x16'`, `kind='cpair'`, `split=2`, `tail='all'`, `emi='none'`) silently returns `1431655766` instead of `-1431655764` **only** at `num_worker_warps=1`. Controls `num_worker_warps ∈ {default, 2, 4}` **ALL PASS**. | **PASS** (Triton) |
| **CT-NEW-4** | **Pillar 2** (`cfg_emi='if_and_loop'`) | **Optimizer Crash** (`cutile_tileiras_failure:b5bbda2e04`) | `pyfront` + `cfg_emi='if_and_loop'` crashes `tileiras optimizer` (high-confidence localization). Control `cfg_emi='none'` **PASSES**. | n/a (`pyfront`) |

### 4.2 TileLang (`0.1.16+git640fdcae` / TVM `tirx`) — 7 Verified Bugs (2 Silent Miscompilations + 1 Runtime GPU Fault + 1 True 2-Way Pass-Pair Bug + 3 Compiler Crashes)

| ID | Pillar | Bug Kind | Minimal Reproducer, Ablation Proof & Root Cause |
|---|---|---|---|
| **TL-NEW-1** | **Pillar 1** (`prop_expr`) | **Silent Zero-Output Miscompilation** (`wrong_result:4abcd6b4bd`) | Minimal `64×64×32` `f16→f32` `gemm` (`loop='serial'`) with official `tirx.Simplify={"propagate_knowns_to_simplify_expressions": True}` silently outputs **all zeros** (`got 0.0, expected -55.0`, 4080/4096 wrong). Control `cfg_pass='none'` **PASSES**. **Generated CUDA diff proves root cause**: TVM's `ControlFlowGraph` fails to model opaque `T.gemm` / `tl::mma_sync` as mutating fragment `Cf`, propagating pre-loop `T.clear(Cf)` (`0.0f`) across `T.gemm` and replacing `*(float2*)(C+...) = *(float2*)(Cf+...)` with `make_float2(0.0f, 0.0f)`! |
| **TL-NEW-2** | **Pillar 1** (`prop_expr`) | **Silent Zero-Output Miscompilation** (`wrong_result:2545b242a1`) | `loop` (`T.Pipelined`, `body='gemm'`) with `cfg_pass='prop_expr'` silently outputs zeros (`got 0.0, expected -19.0`, 999/1024 wrong). Control `cfg_pass='none'` **PASSES** (confirms defect affects both `T.serial` and `T.Pipelined` GEMMs). |
| **TL-NEW-3** | **Pillar 1** (`prop_cond`) + **Pillar 3** (`strided`) | **IR InternalError** (`tilelang_codegen_error:f01d7ee479`) | `strided` (`layout='bcast_col'`, `dt='i16'`) with `propagate_knowns_to_prove_conditional=True` crashes `tvm::tirx::Cast` (`Check failed: t.get_lanes_or_vscale_factor() == value.dtype().get_lanes_or_vscale_factor() (4 vs. 1)`). Control `cfg_pass='none'` **PASSES**. |
| **TL-NEW-4** | **Pillar 3** (`strided`) | **Runtime GPU Hardware Fault** (`assertion_failure:a933b8a682`) | `strided` (`layout='offset'`, `bf16`, `rows=16, cols=64`, `emi='none'`) compiles cleanly and faults at GPU runtime with **`CUDA error: misaligned address`**. **Generated CUDA proves root cause**: TileLang emits an unguarded 128-bit `*(uint4*)(X + ...)` load assuming 16-byte base alignment even on a valid `T.StridedTensor` view offset by 3 `bf16` elements (+6 bytes). Triton & cuTile **PASS**. |
| **TL-NEW-5** | **Pillar 3** (`strided`) | **Blackwell Vectorizer Crash** (`tilelang_codegen_error:6e9b1f1bfa`) | `strided` (`layout='step_row'`, `step=3`, `dt='i16'`, `cfg_target='sm100'`) crashes `CodeGenTileLangCUDA::PrintType` (`Cannot convert type int16x16 to CUDA type`, missing 256-bit `int16x16` CUDA type on Blackwell). Control `native` (`sm_89`) **PASSES**. |
| **TL-NEW-6** | **Pillar 3** (`strided`) + **Pillar 1** (`index64`) | **MakePackedAPI Crash** (`tilelang_codegen_error`) | `strided` (`dyn_stride=1` with `T.dynamic` stride vars `sx0, sx1`) + `tl.config_index_bitwidth=64` crashes `MakePackedAPI` (`Check failed: undefined.size() == 0 : variables (sx0, sx1, sy0, sy1) are used, but are not passed in as API arguments`). Control `cfg_pass='none'` **PASSES**. (Same `index64` pass also triggers `undefined.size() == 0` for `N` on `pyfront` `2834580595`.) |
| **TL-NEW-7a/b** | **Pillar 1** (Pairwise `cfg_pass` + `cfg_pass2`) + **Pillar 5** (`pipeline`) | **True 2-Way Pass-Interaction Crash** (`other:b128555490`) & `Min` TypeError (`other:62dd47b694`) | **7b (True 2-way pass bug)**: `pipeline` on `sm90` (`emi='none'`) **PASSES** with `index64` alone and **PASSES** with `no_shuffle_elect` alone, yet **CRASHES** `tvm::tl::LowerHopperIntrin` (`tvm::tirx::EQ` `a.dtype() == b.dtype()`, `int64` `threadIdx.x` vs. `int32` literal `0`) when **both** flags are combined! **7a**: `gemm` (`i8`) + `prop_expr` crashes `tvm::tirx::Min` (`a.dtype() == b.dtype()`), while `cfg_pass='none'` **PASSES**. |

### 4.3 Triton (`3.9.0+gitd11dc0be`) — 2 Verified Bugs

| ID | Pillar | Bug Kind | Minimal Reproducer & Ablation Proof |
|---|---|---|---|
| **TR-NEW-1** | **Pillar 1** (`cfg_opt_extra='ctas2'`) | **Gluon MLIR Parse Crash** (`other:9f95d5c235`) | `gluon` (`sm90`, `l0=r8, l1=dot1, mw=n`) with `num_ctas=2` crashes `triton.experimental.gluon._runtime.make_ir` (`RuntimeError: error encountered during parsing`). Control `num_ctas=1` (`cfg_opt_extra='none'`) **PASSES**. |
| **TR-NEW-2** | **Pillar 1** (`cfg_opt_extra='ctas2'`) | **Blackwell Scaled Matmul Pass Crash** (`triton_pass_failure:2a8da6014c`) | `scaled` (`bf16 × e2m1`, `sm100`) with `num_ctas=2` crashes `TritonGPUAccelerateMatmul` (`Src and Dst encodings are not compatible`). Controls `num_ctas=1` (`none`, `clc`, with or without `emi`) **ALL PASS**. |

---

## 5. Candid Limitations & Future Directions

1. **Compile-Only Foreign Targets (`sm_90`/`sm_100`/`gfx*`)**: Executing on an `sm_89` host still limits Hopper WGMMA/TMA, Blackwell `tcgen05`, and AMD MFMA testing to compile-time crashes; silent miscompilations in `sm_90+` lowering (e.g., warp-specialized pipelines) require native Hopper/Blackwell hardware.
2. **CUDA 12.6 Compatibility Shims**: cuTile and Triton's CUDA-13 `ptxas` executed via the header-only ELF compatibility shim on `sm_89`/driver 560.35; note that **CT-NEW-1/2/3** all pass on control variants under the identical shim and **CT-NEW-1** reproduces across `opt=0..3`, confirming `tileiras` compiler defects rather than loader artifacts, though upstream filing should confirm on native CUDA 13 drivers.
3. **Single-Seed 6h Variance**: Results compare `seed=2026` over 6–7h; multi-seed (e.g., 5 seeds × 24h) evaluations with the post-campaign Triton `global_cores` fix will tighten statistical confidence intervals.
4. **Intra-Warp Divergent EMI & Multi-Kernel Graphs**: Pillar 2 intentionally keeps EMI predicates block-uniform to stay legal inside cooperative tile primitives; extending EMI to guarded thread-divergent epilogues and multi-kernel CUDA graph pipelines remains promising future work.
