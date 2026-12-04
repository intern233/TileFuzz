"""Command-line interface for TileFuzz."""
import argparse
import json
from pathlib import Path
import random
import sys

from tilefuzz.backends import BACKENDS
from tilefuzz.config import Config
from tilefuzz.fuzzer import TileFuzz
from tilefuzz.slices import SLICES, available, emit_slice, make_program
from tilefuzz.slices.scheduler import SCHEDULER_MODES


def _parse_csv(text: str) -> tuple:
    return tuple(item.strip() for item in (text or "").split(",") if item.strip())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tilefuzz",
        description="TileFuzz: Feature-slice compiler fuzzer for GPU tile DSLs (TileLang, Triton, cuTile).",
    )
    parser.add_argument("--backend", choices=tuple(BACKENDS), default="tilelang", help="Target DSL backend.")
    parser.add_argument("-n", "--iterations", type=int, default=100, help="Number of tests to run.")
    parser.add_argument("--seed", type=int, default=42, help="Generation RNG seed.")
    parser.add_argument("--input-seed", type=int, default=0, help="Input tensor generation seed.")
    parser.add_argument("-o", "--output", default="results", help="Parent directory for campaign outputs.")

    # Slice selection & scheduling
    parser.add_argument("--slices", default="", help="Comma-separated feature slice subset (default: all for backend).")
    parser.add_argument(
        "--scheduler",
        choices=SCHEDULER_MODES,
        default="stads",
        help="Slice scheduling algorithm: stads (default), bayesian, or uniform.",
    )
    parser.add_argument("--candidates", type=int, default=16, help="AETG candidate pool size per selection.")
    parser.add_argument("--mutate-prob", type=float, default=0.3, help="Local mutation probability (stads mode).")
    parser.add_argument("--epsilon", type=float, default=0.15, help="Uniform exploration floor (stads mode).")
    parser.add_argument("--structures", type=int, default=0, help="Fixed-structure ablation: K fixed structures/slice.")
    parser.add_argument("--structure-dtypes", action="store_true", help="Also vary dtypes in fixed-structure ablation.")

    # Minimization, known-mechanism feedback, cross-DSL twins, localization
    parser.add_argument("--no-minimize", action="store_true", help="Disable knob-space minimization on failures.")
    parser.add_argument("--minimize-budget", type=int, default=28, help="Max oracle tests per failure reduction.")
    parser.add_argument("--max-cores", type=int, default=2, help="Max reduced cores stored per crash bucket.")
    parser.add_argument("--known-mechanisms", default="", help="Path to hot-reloaded mechanism priors JSON.")
    parser.add_argument("--known-mechanism-rules", default="", help="Path to hot-reloaded triage rules JSON.")
    parser.add_argument(
        "--known-mechanism-explore",
        type=float,
        default=0.05,
        help="Residual exploration share for known-mechanism knob patterns.",
    )
    parser.add_argument("--no-cross-dsl", action="store_true", help="Disable cross-DSL twin checks on new buckets.")
    parser.add_argument("--cross-dsl-backends", default="", help="Comma-separated twin backends to run.")
    parser.add_argument("--no-localize", action="store_true", help="Disable inline layered localization on new buckets.")
    parser.add_argument(
        "--sanitizer-prob",
        type=float,
        default=0.0,
        help="Base probability of IR-guided compute-sanitizer audit on passing executable tests (0 = off).",
    )
    parser.add_argument(
        "--self-diff-prob",
        type=float,
        default=0.0,
        help="Probability of metamorphic same-backend self-differential check on rich IEEE-754 inputs (0 = off).",
    )

    # Execution & persistence
    parser.add_argument("--compile-timeout", type=float, default=60.0, help="Timeout seconds per compiled variant.")
    parser.add_argument("--execute-timeout", type=float, default=60.0, help="Base execution timeout seconds.")
    parser.add_argument("--save-passed-code", action="store_true", help="Also save .py harnesses for passed tests.")
    parser.add_argument(
        "--max-same-root-cause",
        type=int,
        default=0,
        help="Cap saved reproducers per coarse root cause (0 = unlimited).",
    )
    parser.add_argument("--resume", default="", help="Resume an existing campaign directory.")

    # Utility modes
    parser.add_argument("--list-slices", action="store_true", help="List available feature slices and exit.")
    parser.add_argument("--dump", action="store_true", help="Emit one sampled standalone harness to stdout and exit.")
    parser.add_argument("-q", "--quiet", action="store_true", help="Reduce per-iteration logging.")
    return parser


def _list_slices(backend: str):
    names = available(backend)
    print(f"Slices supporting {backend} ({len(names)}/{len(SLICES)} total):")
    for name in sorted(SLICES):
        sl = SLICES[name]
        mark = "*" if backend in sl.backends else " "
        print(f"  [{mark}] {name:12s}  backends={', '.join(sl.backends)}")


def _dump_one(config: Config):
    rng = random.Random(config.seed)
    names = available(config.backend, config.slices or None)
    name = rng.choice(names)
    program = make_program(name, SLICES[name].sample(rng, config.backend), config.backend)
    print(emit_slice(program, config))


def _apply_resume_defaults(args, argv):
    """When resuming, inherit saved generation_config fields unless explicitly passed on CLI."""
    resume_path = Path(args.resume)
    if not resume_path.exists():
        resume_path = Path(args.output) / args.resume
    summary_path = resume_path / "summary.json"
    if not summary_path.exists():
        return
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    explicit = set(argv or sys.argv[1:])
    if "--backend" not in explicit and summary.get("backend"):
        args.backend = summary["backend"]
    if "--input-seed" not in explicit and "input_seed" in summary:
        args.input_seed = int(summary["input_seed"])
    gen = summary.get("generation_config") or {}
    if "--scheduler" not in explicit and gen.get("scheduler"):
        args.scheduler = gen["scheduler"]
    if "--slices" not in explicit and gen.get("slices"):
        args.slices = ",".join(gen["slices"])


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_slices:
        _list_slices(args.backend)
        return 0
    if args.resume:
        _apply_resume_defaults(args, argv)
    config = Config(
        backend=args.backend,
        seed=args.seed,
        input_seed=args.input_seed,
        output_dir=args.output,
        slices=_parse_csv(args.slices),
        scheduler=args.scheduler,
        candidates=args.candidates,
        mutate_prob=args.mutate_prob,
        epsilon=args.epsilon,
        structures=args.structures,
        structure_dtypes=args.structure_dtypes,
        minimize=not args.no_minimize,
        minimize_budget=args.minimize_budget,
        max_cores=args.max_cores,
        known_mechanisms=args.known_mechanisms,
        known_mechanism_rules=args.known_mechanism_rules,
        known_mechanism_explore=args.known_mechanism_explore,
        cross_dsl=not args.no_cross_dsl,
        cross_dsl_backends=_parse_csv(args.cross_dsl_backends),
        localize=not args.no_localize,
        sanitizer_prob=args.sanitizer_prob,
        self_diff_prob=args.self_diff_prob,
        compile_timeout=args.compile_timeout,
        execute_timeout=args.execute_timeout,
        save_passed_code=args.save_passed_code,
        max_same_root_cause=args.max_same_root_cause,
    )
    if args.dump:
        _dump_one(config)
        return 0
    fuzzer = TileFuzz(config, resume_dir=args.resume or None)
    fuzzer.run(num_iterations=args.iterations, verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
