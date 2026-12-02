"""Localize saved TileFuzz failures to a compilation layer and write REPORT.md.

Single failure record:
    python -m tools.localize failed/<root_cause>/failed_*.json [--backend B] [--out DIR] [--reduce N]

First record of every non-noise bucket of a campaign:
    python -m tools.localize --campaign RESULTS_DIR [--out DIR] [--limit N] [--buckets B1,B2]
"""
import argparse
import json
from pathlib import Path
import sys

from tilefuzz.config import Config
from tilefuzz.localize import NOISE_ROOTS, localize
from tilefuzz.program import SliceProgram


def _config(record_path: str, backend: str, input_seed: int) -> Config:
    fields = {}
    for parent in Path(record_path).resolve().parents:
        summary = parent / "summary.json"
        if summary.exists():
            saved = json.loads(summary.read_text(encoding="utf-8")).get("generation_config", {})
            known = Config.__dataclass_fields__
            fields = {
                k: (tuple(v) if k in ("slices", "cross_dsl_backends") else v)
                for k, v in saved.items()
                if k in known
            }
            break
    fields.update(backend=backend, input_seed=input_seed)
    return Config(**fields)


def _backend(record_path: str, record: dict, explicit: str) -> str:
    if explicit:
        return explicit
    slice_program = (record.get("params") or {}).get("slice_program")
    if isinstance(slice_program, dict) and slice_program.get("backend"):
        return slice_program["backend"]
    for part in Path(record_path).resolve().parts[::-1]:
        for name in ("tilelang", "triton", "cutile"):
            if f"_{name}_" in part:
                return name
    raise SystemExit("Cannot infer backend from record; pass --backend")


def localize_record(path, out, backend=None, reduce_budget=0, alt_ptxas=None, twins=True):
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    program = SliceProgram.from_dict(record)
    backend = _backend(str(path), record, backend)
    config = _config(str(path), backend, (record.get("params") or {}).get("input_seed", 0))
    return localize(
        program,
        backend,
        config,
        out,
        reference=record,
        alt_ptxas=alt_ptxas,
        reduce_budget=reduce_budget,
        twins=twins,
    )


def first_records(results, buckets=None):
    """Return {bucket: first_record_path} for a campaign, excluding noise roots."""
    first = {}
    for path in sorted(Path(results, "failed").glob("*/*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        bucket = record.get("failure_bucket")
        if not bucket or record.get("root_cause") in NOISE_ROOTS:
            continue
        if buckets and bucket not in buckets:
            continue
        if bucket not in first or record.get("timestamp", 0) < first[bucket][1].get("timestamp", 0):
            first[bucket] = (path, record)
    return {bucket: path for bucket, (path, _) in sorted(first.items())}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("record", nargs="?", help="failed_*.json record from a campaign.")
    parser.add_argument("--campaign", help="Campaign results directory: localize each non-noise bucket.")
    parser.add_argument("--buckets", default="", help="Comma-separated bucket subset (campaign mode).")
    parser.add_argument("--limit", type=int, default=0, help="At most N buckets (campaign mode).")
    parser.add_argument("--backend", choices=("triton", "tilelang", "cutile"))
    parser.add_argument("--out", default="localized", help="Output directory.")
    parser.add_argument("--reduce", type=int, default=24, metavar="N", help="Reduction budget before probing.")
    parser.add_argument("--alt-ptxas", help="Alternate ptxas binary for Triton ptxas_alt probe.")
    parser.add_argument("--no-twins", action="store_true", help="Skip cross-DSL twins.")
    args = parser.parse_args(argv)
    if bool(args.record) == bool(args.campaign):
        parser.error("Specify either a single record or --campaign")
    out = Path(args.out)
    if args.record:
        result = localize_record(args.record, out, args.backend, args.reduce, args.alt_ptxas, not args.no_twins)
        print(f"{result.layer} ({result.confidence}) -> {out / 'REPORT.md'}")
        return 0
    wanted = {b for b in args.buckets.split(",") if b}
    records = first_records(args.campaign, wanted)
    if args.limit:
        records = dict(list(records.items())[: args.limit])
    index = ["| Bucket | Layer | Confidence | Report |", "|---|---|---|---|"]
    for bucket, path in records.items():
        directory = out / bucket.replace(":", "_")
        try:
            result = localize_record(path, directory, args.backend, args.reduce, args.alt_ptxas, not args.no_twins)
            layer, confidence = result.layer, result.confidence
        except Exception as exc:
            layer, confidence = f"localization failed: {type(exc).__name__}: {exc}"[:200], "-"
        index.append(f"| `{bucket}` | {layer} | {confidence} | [{directory.name}/REPORT.md]({directory.name}/REPORT.md) |")
        print(f"{bucket}: {layer} ({confidence})", flush=True)
        out.mkdir(parents=True, exist_ok=True)
        (out / "INDEX.md").write_text("# Localized failure buckets\n\n" + "\n".join(index) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
