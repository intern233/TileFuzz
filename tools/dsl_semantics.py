"""Measure where Triton, TileLang, and cuTile slice programs share exact semantics.

Usage (CPU-only; no DSL imported):
    python -m tools.dsl_semantics [--count 200] [--seed 0]
"""
import argparse
import ast
from collections import Counter, defaultdict
import random
import re
import sys

from tilefuzz.slices import SLICES, make_program
from tilefuzz.slices.twin import semantic_differences, twins

_SHAPE_FIELDS = ("valid", "shape", "out_shape", "out_tile", "rank1_out", "n", "slots", "blocks", "axis", "keep")
_OPERATION_FIELDS = ("op", "kind", "contention", "mask", "reverse", "clear", "lanes")
_FP8 = ("f8e4", "f8e5")


def _plan(line: str):
    try:
        return ast.literal_eval(line.split("=", 1)[1].strip())
    except (ValueError, SyntaxError, IndexError):
        return None


def _dtypes(a, b) -> str:
    return "dtype availability" if a in _FP8 and b not in _FP8 else "type promotion"


def _steps(mine, other):
    for a, b in zip(mine, other):
        if a == b:
            continue
        if a[0] != b[0]:
            return "operation availability"
        for x, y in zip(a[1:3], b[1:3]):
            if x != y:
                return _dtypes(x, y)
        return "type promotion"
    return "operation availability" if len(mine) != len(other) else None


def category(mine: str, other: str) -> str:
    if mine.startswith("<"):
        return "no legal twin"
    if mine.startswith("PLAN") and other.startswith("PLAN"):
        a, b = _plan(mine), _plan(other)
        if not isinstance(a, dict) or not isinstance(b, dict):
            return "other plan field"
        for key in list(a) + [k for k in b if k not in a]:
            if a.get(key) == b.get(key):
                continue
            if key == "semantics":
                return "integer division rounding"
            if key in ("pre", "post"):
                return _steps(a.get(key) or [], b.get(key) or []) or "type promotion"
            if key in _OPERATION_FIELDS:
                return "operation availability"
            if key in _SHAPE_FIELDS:
                return "shape space / result rank"
            if key.endswith("_dt") or key in ("dt", "init"):
                return _dtypes(a.get(key), b.get(key))
            return "other plan field (" + key + ")"
        return "other plan field"
    if "_slice_storage" in mine or ("torch." in mine and "float" in mine):
        return "dtype availability"
    if re.search(r"_slice_values\(|_slice_mvalues\(|_slice_round_values\(|_slice_sparse\(|\.view\(|shape", mine):
        return "shape space"
    return "program structure (DSL-specific spaces)"


def measure(count: int, seed: int):
    class _Cfg:
        input_seed = 0

    rng = random.Random(seed)
    rates = defaultdict(Counter)
    reasons = defaultdict(Counter)
    for name, slice_ in SLICES.items():
        for backend in slice_.backends:
            for _ in range(count):
                program = make_program(name, slice_.sample(rng, backend), backend)
                found = {t.program.backend for t in twins(program, config=_Cfg)}
                differences = None
                for other in slice_.backends:
                    if other == backend:
                        continue
                    rates[name, backend, other]["twin" if other in found else "none"] += 1
                    if other not in found:
                        if differences is None:
                            differences = semantic_differences(program, _Cfg)
                        pair = differences.get(other, ("<same text>", ""))
                        reasons[name, backend, other][category(*pair)] += 1
    return rates, reasons


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    rates, reasons = measure(args.count, args.seed)
    print("| Slice | From | To | Twins | Why not (share of programs without a twin) |")
    print("|---|---|---|---|---|")
    for key in sorted(rates):
        name, backend, other = key
        total = sum(rates[key].values())
        share = rates[key]["twin"] / total
        why = ", ".join(
            f"{reason} {n / max(1, rates[key]['none']):.0%}" for reason, n in reasons[key].most_common(3)
        )
        print(f"| {name} | {backend} | {other} | {share:.0%} | {why} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
