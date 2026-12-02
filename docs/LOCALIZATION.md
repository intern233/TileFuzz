# Layered Failure Localization

`python -m tools.localize` turns a saved TileFuzz failure record into a minimized reproducer and a `REPORT.md` pinpointing the responsible compilation layer, with probe outcomes, cross-DSL twins, intermediate IR dumps, and reproduction commands.

```bash
# Single failure record
python -m tools.localize results/<campaign>/failed/<root_cause>/failed_*.json --out localized/case1

# First record of every non-noise bucket in a campaign (writes INDEX.md)
python -m tools.localize --campaign results/<campaign> --out localized/<campaign> [--limit 20]
```

Campaigns also run layered localization automatically on the first failure of each new non-noise bucket (disable with `--no-localize`), writing `failed/<root_cause>/<name>.localize/REPORT.md`.

## Procedure

1. **Reproduce** under private compiler caches and `PYTHONFAULTHANDLER=1` so segfaults expose the failing compiler stage.
2. **Reduce** (optional, `--reduce N`): knob-by-knob reduction (`tilefuzz/slices/minimize.py`), retaining resets only while the same failure persists.
3. **Probe** (`tilefuzz/localize/probes.py`): re-run the reduced harness with one compilation layer changed. A probe that makes the failure disappear implicates that layer; one that keeps the same failure exonerates it.

   | Backend | Probe | Layer changed |
   |---|---|---|
   | Triton | `ptxas_O0` (`DISABLE_PTXAS_OPT=1`), then `ptxas_O1`/`O2` when `-O0` passes | `ptxas` optimizer |
   | Triton | `ptxas_alt` (`TRITON_PTXAS_PATH`) | `ptxas` release |
   | Triton | `fp_fusion_off` (`TRITON_DEFAULT_FP_FUSION=0`), wrong results only | FMA contraction |
   | Triton | `interpreter` (`TRITON_INTERPRET=1`), native wrong results only | Triton compiler vs. reference |
   | TileLang | `ptxas_O0` (`tl.device_compile_flags=['-Xptxas','-O0']`) | `ptxas` via `nvcc` |
   | TileLang | `device_debug` (`-G`) | NVVM (`cicc`) and `ptxas` |
   | TileLang | `fmad_off` (`--fmad=false`), wrong results only | FMA contraction |
   | TileLang | `no_unswitch`, `no_smem_reuse`, `no_vectorize256` | TileLang TIR passes |
   | TileLang | `no_async_specialize` (Hopper+) | TMA lowering, warp specialization, WGMMA |
   | cuTile | `opt0` (`TILESMITH_CUTILE_OPT_LEVEL=0`) | `tileiras` optimizer |
   | all | `rerun` / `dump` | reproducibility / IR artifact collection |

4. **Cross-DSL twins**: re-run the same semantic plan in the other installed DSLs (`docs/DSL_SEMANTICS.md`).
5. **Infer** (`tilefuzz.localize.infer`): combine probe flips, twin verdicts, and crash stage/pass diagnostics into `(layer, confidence, reasons)`.
6. **Artifacts**: Triton TTIR/TTGIR/LLVM/PTX/cubin; TileLang per-pass TIR, CUDA C++, PTX, and cubin; cuTile Tile IR text and bytecode.

> **Caveat**: Probe flips indicate where a bug *manifests* or can be masked, not always the upstream root cause (e.g., `ptxas -O0` can mask a missing shared-memory barrier emitted by a higher-level pass by altering instruction scheduling). Always inspect dumped IR/PTX before filing upstream issues.
