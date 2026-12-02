# Triton, TileLang, and cuTile: Cross-DSL Semantic Alignment

TileFuzz's feature slices describe a computation once (a semantic plan: dtypes, operations, conversions, shapes, and exact dyadic value regime) and emit it in each supported DSL (`triton_kernel`, `tilelang_kernel`, `cutile_kernel`). Legalization (`Slice.legalize`) adapts the plan to each DSL's rules, and the exact reference follows the legalized plan so every program is checked against its own semantics.

A **cross-DSL twin** (`tilefuzz/slices/twin.py`) renders the same semantic plan in another DSL (shared knobs kept, lowering knobs defaulted) and is accepted only when both harnesses compute the exact same expected output from identical inputs. When legalization changes the plan for the other DSL, no twin exists, and the first differing harness line identifies the semantic difference.

## Semantic differences encoded in legalization

| Aspect | Triton | TileLang | cuTile | Where in TileFuzz |
|---|---|---|---|---|
| Integer `//` and `%` | round toward zero (C) | `T.floordiv` / `T.floormod`: toward −∞ | `//`, `%`: toward −∞ | plan `semantics` = `trunc` / `floor` (`base.py`, `chain.py`) |
| Sub-32-bit integer `sum` / `cumsum` | accumulate in 32 bits | core dtype | core dtype | `small_int_accumulator` (`reduce.py`) |
| `max`/`min` reductions of narrow types | widen floats to f32, ints to i32 | keep dtype | keep dtype | `reduce.py` `legalize_core` |
| bf16 scans and custom max combines | produce f32 for bf16 cores | keep bf16 | keep bf16 | `scan.py`, `reduce.py` |
| `floor` / `ceil` | f32/f64 only (libdevice) | any float | any float | `chain.op_allowed` |
| fp8 (`e4m3fn`, `e5m2`) | all targets | all targets | sm_90+ only | `cutile_dtype_knobs` (`base.py`) |
| Integer ↔ fp8 conversion | rejected | rejected | rejected | `chain.cast_allowed` |
| Implicit type promotion | explicit casts in emitter | explicit casts in emitter | `promote` knob exercises cuTile promotion rules | `chain.cutile_promote` |
| Tile extents | powers of two | arbitrary (e.g., 96, 191) | powers of two | `TRITON_SHAPES` vs `TILELANG_SHAPES` |
| Out-of-bounds lanes | `mask=` / `other=` | `T.copy` bounds checks | `ct.load(padding_mode=ZERO)` | slice emitters + reference |
| Rank-1 reduction without `keep_dims` | scalar | `[1]` buffer | `[1]` tile | `rank1_out` (`reduce.py`) |
| Correctly rounded f32 division | `tl.div_rn` | `T.ieee_fdiv(..., "rn")` on CUDA | `ct.truediv(..., rounding_mode=RN)` | `attention.py` |
| Launch configuration | `num_warps`, `num_stages`, `maxnreg`, FP fusion | `threads`, `pass_configs` | `opt_level`, `occupancy`, `num_ctas` | lowering knobs (never part of semantic plan) |

## Measuring twin rates

Run the CPU-only measurement tool (no DSL packages required):

```bash
python -m tools.dsl_semantics --count 200 --seed 0
```

## Using twins in campaigns

- During fuzzing (enabled by default; disable with `--no-cross-dsl`), the first failure of each new non-noise bucket is re-run as its semantic twins in the other installed DSLs.
- Each failure record stores `cross_dsl` with a verdict:
  - `dsl-specific`: every executable twin passes (fault in the failing DSL's compiler).
  - `shared`: every twin fails the same kind of check (suspect shared reference or shared lower layer such as `ptxas`).
  - `mixed`, `no-twin`, `no-executable-twin`, or `inconclusive`.
- `python -m tools.localize` also runs cross-DSL twins and reports the first differing harness lines for DSLs without a twin.
