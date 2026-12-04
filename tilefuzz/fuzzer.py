"""Main TileFuzz campaign loop: schedule -> execute -> minimize -> cross-DSL -> localize -> persist."""
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import random
import time
from typing import List, Optional

from tilefuzz.backends.inspect_dsl import triton_block_pointers_available
from tilefuzz.backends.versions import describe, environment
from tilefuzz.config import Config, DEFAULT_CONFIG
from tilefuzz.localize import NOISE_ROOTS as LOCALIZE_NOISE, localize as run_localize
from tilefuzz.oracle import BugReport, BugType, Oracle
from tilefuzz.program import SliceProgram
from tilefuzz.slices.mechanisms import MechanismPriors, MechanismRules
from tilefuzz.slices.minimize import minimize, signature as core_signature
from tilefuzz.slices.scheduler import SliceScheduler
from tilefuzz.slices.twin import executes, twins as derive_twins
from tilefuzz.triage import NOISE_ROOTS, diagnostic_free, failure_bucket, species


class FuzzingStats:
    def __init__(self):
        self.total_generated = 0
        self.total_tested = 0
        self.programs_compiled = 0
        self.programs_passed = 0
        self.bugs_found: List[BugReport] = []
        self.start_time = time.time()

    def summary(self, total_triggers: int, total_categories: int, discovery: dict) -> str:
        elapsed = time.time() - self.start_time
        return (
            "=== TileFuzz Campaign Stats ===\n"
            f"Time: {elapsed:.1f}s\n"
            f"Generated: {self.total_generated}\n"
            f"Tested: {self.total_tested}\n"
            f"Passed: {self.programs_passed}\n"
            f"Failure triggers: {total_triggers}\n"
            f"Failure categories: {total_categories}\n"
            f"Diagnostic buckets: {discovery['diagnostic_buckets']}\n"
            f"Throughput: {self.total_tested / max(elapsed, 1.0):.2f} tests/sec\n"
        )


def cross_dsl_verdict(outcomes: list, backends: tuple) -> str:
    """Summarize cross-DSL twin outcomes into a single triage verdict."""
    if not backends:
        return "no-other-dsl"
    if not outcomes:
        return "no-twin"
    statuses = {o["status"] for o in outcomes if not o["status"].startswith("skipped")}
    if not statuses:
        return "no-executable-twin"
    if statuses == {"passes"}:
        return "dsl-specific"
    if statuses == {"same failure kind"}:
        return "shared"
    if "passes" in statuses and "same failure kind" in statuses:
        return "mixed"
    return "inconclusive"


class TileFuzz:
    """Feature-slice fuzzing campaign for TileLang, Triton, and cuTile."""

    GENERATION_FIELDS = (
        "slices", "scheduler", "candidates", "mutate_prob", "epsilon",
        "structures", "structure_dtypes", "minimize", "minimize_budget",
        "max_cores", "cross_dsl", "cross_dsl_backends", "localize",
        "sanitizer_prob", "self_diff_prob", "known_mechanism_explore",
    )

    def __init__(self, config: Config = DEFAULT_CONFIG, resume_dir: Optional[str] = None):
        self.config = config
        self.backend = config.backend
        if config.seed is not None:
            random.seed(config.seed)

        self.oracle = Oracle(config, backend=self.backend)
        self.stats = FuzzingStats()
        self.tested_configs: set = set()
        self.known_root_causes: dict = {}
        self.root_cause_locations: dict = {}
        self.failure_buckets = Counter()
        self.failure_bucket_keys: dict = {}
        self.failure_bucket_first_seen: dict = {}
        self.timeline_origin = {"tested": 0, "time": round(time.time(), 1)}
        self._historical_seconds = 0.0
        self._history_firsts: dict = {}

        self.slice_reduction_tests = 0
        self.localize_tests = 0
        self.cross_dsl_verdicts = Counter()
        self.localization_layers = Counter()
        self.route_stats: dict = {}
        self._twin_oracles: dict = {}
        self._audited_sanitizer_sigs: set = set()
        self.sanitizer_stats = Counter()
        self.self_diff_stats = Counter()

        self.mechanism_priors = self._load_mechanism_priors(config)
        self.mechanism_rules = self._load_mechanism_rules(config)
        self.scheduler = SliceScheduler(
            self.backend,
            names=config.slices or None,
            candidates=config.candidates,
            mutate_prob=config.mutate_prob,
            epsilon=config.epsilon,
            scheduler_mode=config.scheduler,
            structures=config.structures,
            structure_dtypes=config.structure_dtypes,
            structure_seed=config.seed or 0,
            mechanisms=self.mechanism_priors,
        )

        self._resume_generation_attempts = 0
        self._resume_pending_i = None
        self._resume_pending_program = None
        self._attempt = 0
        self._inflight = None

        if resume_dir:
            self.output_dir = Path(resume_dir)
            if not self.output_dir.exists():
                self.output_dir = Path(config.output_dir) / resume_dir
            if not self.output_dir.exists():
                raise FileNotFoundError(f"Cannot find resume directory: {resume_dir}")
            self._restore_campaign()
        else:
            timestamp = datetime.now().strftime("%Y.%m.%d-%H.%M")
            seed_str = f"seed={config.seed}" if config.seed is not None else "seed=random"
            run_name = f"{timestamp}_{self.backend}_{config.scheduler}_{seed_str}"
            self.output_dir = Path(config.output_dir) / run_name
            self.output_dir.mkdir(parents=True, exist_ok=True)

    # ---- setup & resume -----------------------------------------------------
    def _load_mechanism_priors(self, config: Config):
        if not config.known_mechanisms:
            return None
        priors = MechanismPriors(config.known_mechanisms, self.backend, explore=config.known_mechanism_explore)
        print(
            f"Known mechanisms: {len(priors.entries)} for {self.backend} from {config.known_mechanisms} "
            f"(explore {config.known_mechanism_explore})",
            flush=True,
        )
        return priors

    def _load_mechanism_rules(self, config: Config):
        path = config.known_mechanism_rules
        if not path and config.known_mechanisms:
            sibling = os.path.join(os.path.dirname(os.path.abspath(config.known_mechanisms)), "known_mechanisms.json")
            path = sibling if os.path.exists(sibling) else ""
        if not path:
            return None
        rules = MechanismRules(path, self.backend)
        print(f"Known-mechanism rules: {len(rules.rules)} for {self.backend} from {path}", flush=True)
        return rules

    def _restore_campaign(self):
        summary = self._read_json(self.output_dir / "summary.json")
        if isinstance(summary, dict):
            saved_backend = summary.get("backend")
            if saved_backend and saved_backend != self.backend:
                raise ValueError(f"Resume backend mismatch: directory is {saved_backend!r}, config is {self.backend!r}")
            if "input_seed" in summary and summary["input_seed"] != self.config.input_seed:
                raise ValueError(f"Resume input seed mismatch: use --input-seed {summary['input_seed']}")

        passed_count = self._load_passed()
        failed_count, report_times = self._load_failed()
        total_count = passed_count + failed_count
        origin_restored = False

        if isinstance(summary, dict):
            self.stats.programs_compiled = summary.get("programs_compiled", 0)
            self.stats.programs_passed = summary.get("programs_passed", passed_count)
            total_count = max(total_count, summary.get("total_tested", 0))
            for cause, count in (summary.get("root_causes") or {}).items():
                self.known_root_causes[cause] = max(self.known_root_causes.get(cause, 0), count)
            for bucket, count in (summary.get("failure_buckets") or {}).items():
                if type(count) is int:
                    self.failure_buckets[bucket] = max(self.failure_buckets[bucket], count)
            for bucket, key in (summary.get("failure_bucket_keys") or {}).items():
                self.failure_bucket_keys.setdefault(bucket, key)
            if isinstance(summary.get("timeline_origin"), dict):
                self.timeline_origin, origin_restored = summary["timeline_origin"], True
                self._historical_seconds = float(summary.get("campaign_seconds") or 0.0)
            for bucket, first in (summary.get("failure_bucket_first_seen") or {}).items():
                if isinstance(first, dict):
                    self.failure_bucket_first_seen.setdefault(bucket, first)
            for cause, counts in (summary.get("root_cause_locations") or {}).items():
                if isinstance(counts, dict) and counts:
                    cur = self.root_cause_locations.get(cause, Counter())
                    if sum(counts.values()) > sum(cur.values()):
                        self.root_cause_locations[cause] = Counter(counts)
            if isinstance(summary.get("cross_dsl"), dict):
                self.cross_dsl_verdicts = Counter({k: v for k, v in summary["cross_dsl"].items() if type(v) is int})
            if isinstance(summary.get("localization"), dict):
                self.localization_layers = Counter(
                    {k: v for k, v in summary["localization"].items() if type(v) is int}
                )
            for counter_name in ("slice_reduction_tests", "localize_tests"):
                if type(summary.get(counter_name)) is int:
                    setattr(self, counter_name, summary[counter_name])
            routes = summary.get("route_stats")
            if isinstance(routes, dict):
                self.route_stats = {route: dict(vals) for route, vals in routes.items()}
                reduced = (self.route_stats.get("slice_reduction") or {}).get("tests")
                if type(reduced) is int:
                    self.slice_reduction_tests = max(self.slice_reduction_tests, reduced)
            self._warn_environment_drift(summary.get("environment"))

        self.stats.total_tested = total_count
        self.stats.total_generated = total_count
        if not self._backfill_timeline(report_times, origin_restored):
            self.timeline_origin = {"tested": total_count, "time": round(time.time(), 1)}

        self._restore_rng_state()
        slice_state = self._read_json(self.output_dir / "slice_state.json")
        if isinstance(slice_state, dict):
            self.scheduler.restore(slice_state)
        self._merge_known_species()

        print(f"[resume] Loaded {total_count} tests from {self.output_dir} (passed={passed_count}, failed={failed_count})")

    @staticmethod
    def _read_json(path: Path):
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _load_passed(self) -> int:
        count = 0
        passed_dir = self.output_dir / "passed"
        if not passed_dir.exists():
            return 0
        for path in passed_dir.glob("*.json"):
            record = self._read_json(path)
            if not isinstance(record, dict):
                continue
            try:
                self.tested_configs.add(self._make_sig(SliceProgram.from_dict(record)))
                count += 1
            except (KeyError, ValueError):
                pass
        return count

    def _load_failed(self):
        count, report_times = 0, {}
        failed_dir = self.output_dir / "failed"
        if not failed_dir.exists():
            return count, report_times
        for cause_dir in failed_dir.iterdir():
            if not cause_dir.is_dir():
                continue
            root_cause, in_cause = cause_dir.name, 0
            for path in cause_dir.glob("*.json"):
                record = self._read_json(path)
                if not isinstance(record, dict):
                    continue
                try:
                    self.tested_configs.add(self._make_sig(SliceProgram.from_dict(record)))
                    count += 1
                    in_cause += 1
                    bucket = record.get("failure_bucket")
                    key = record.get("failure_key", "")
                    if not bucket:
                        bucket, key = failure_bucket(
                            record.get("error_message") or "",
                            record.get("root_cause") or root_cause,
                            record.get("location", ""),
                        )
                    self.failure_buckets[bucket] += 1
                    self.failure_bucket_keys.setdefault(bucket, key)
                    self._remember_first(bucket, key, record)
                    self.root_cause_locations.setdefault(root_cause, Counter())[record.get("location", "")] += 1
                    ts = record.get("timestamp")
                    if isinstance(ts, (int, float)):
                        report_times[bucket] = min(report_times.setdefault(bucket, ts), ts)
                except (KeyError, ValueError):
                    pass
            if in_cause > 0:
                self.known_root_causes[root_cause] = self.known_root_causes.get(root_cause, 0) + in_cause
        return count, report_times

    def _remember_first(self, bucket: str, key: str, record: dict):
        if self.mechanism_rules is None:
            return
        prog = (record.get("params") or {}).get("slice_program")
        if not isinstance(prog, dict) or not prog.get("slice"):
            return
        stamp = record.get("timestamp")
        stamp = stamp if isinstance(stamp, (int, float)) else float("inf")
        first = self._history_firsts.get(bucket)
        if first is None or stamp < first[0]:
            self._history_firsts[bucket] = (
                stamp,
                prog["slice"],
                prog.get("params") or {},
                (record.get("minimized") or {}).get("core"),
                (record.get("localization") or {}).get("layer"),
                key,
            )

    def _merge_known_species(self):
        if self.mechanism_rules is None or not self._history_firsts:
            return
        per_slice: dict = {}
        for bucket, (_, slice_name, params, kept, layer, key) in self._history_firsts.items():
            mechanism = self.mechanism_rules.tag(bucket, key, slice_name, params, kept, layer)
            if mechanism:
                per_slice.setdefault(slice_name, {})[bucket] = mechanism
        merged = sum(self.scheduler.merge_species(name, mapping) for name, mapping in per_slice.items())
        if merged:
            mechs = {m for mapping in per_slice.values() for m in mapping.values()}
            print(f"[resume] Folded {merged} buckets across {len(mechs)} known mechanisms into 1 species each")

    def _restore_rng_state(self):
        rng_data = self._read_json(self.output_dir / "rng_state.json")
        if isinstance(rng_data, dict):
            try:
                random.setstate((rng_data["version"], tuple(rng_data["internalstate"]), rng_data["gauss_next"]))
                self._resume_generation_attempts = int(rng_data.get("generation_attempts", 0))
            except Exception as exc:
                print(f"[resume] Warning: failed to restore RNG state ({exc})")
        pending_path = self.output_dir / "pending_program.pkl"
        if pending_path.exists():
            try:
                with open(pending_path, "rb") as pf:
                    pending_i, program_dict = pickle.load(pf)
                self._resume_pending_i = pending_i
                self._resume_pending_program = SliceProgram.from_dict(program_dict)
            except Exception as exc:
                raise ValueError(f"Cannot resume pending program {pending_path}: {exc}") from exc

    def _backfill_timeline(self, report_times: dict, origin_restored: bool) -> bool:
        path = self.output_dir / "coverage_progress.jsonl"
        if path.exists():
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    try:
                        rec = json.loads(line)
                        seconds = float(rec["campaign_seconds"])
                        origin = rec["timeline_origin"]
                    except (KeyError, TypeError, ValueError):
                        continue
                    if not origin_restored and isinstance(origin, dict):
                        self.timeline_origin, origin_restored = origin, True
                    self._historical_seconds = max(self._historical_seconds, seconds)
                    for bucket in rec.get("failure_buckets") or {}:
                        self.failure_bucket_first_seen.setdefault(
                            bucket,
                            {
                                "tested": rec.get("total_tested"),
                                "seconds": round(seconds, 1),
                                "time": rec.get("timestamp"),
                            },
                        )
        for bucket in self.failure_buckets:
            self.failure_bucket_first_seen.setdefault(
                bucket, {"tested": None, "seconds": None, "time": report_times.get(bucket)}
            )
        return origin_restored

    @staticmethod
    def _warn_environment_drift(recorded):
        if not isinstance(recorded, dict):
            return
        current = environment()
        drift = [
            f"{k}: {recorded[k]} -> {current.get(k)}"
            for k in sorted(recorded)
            if k != "commits" and recorded[k] != current.get(k)
        ]
        if drift:
            print(f"[resume] WARNING: environment drift ({'; '.join(drift)})")

    # ---- main loop ----------------------------------------------------------
    def run(self, num_iterations: int = 1000, verbose: bool = True) -> FuzzingStats:
        if verbose:
            self._announce(num_iterations)
        self._attempt = self._resume_generation_attempts
        new_tested = 0
        pending = self._resume_pending_program
        self._inflight = None
        try:
            while new_tested < num_iterations:
                if pending is not None:
                    program, pending = pending, None
                    self._attempt = self._resume_pending_i or self._attempt
                    self.tested_configs.add(self._make_sig(program))
                    self.stats.total_generated += 1
                else:
                    program = self._next_candidate(verbose)
                    if program is None:
                        continue
                bug, seconds, lowering = self._execute(program)
                new_tested += 1
                self._count_route("slice", seconds)
                self._observe(program, bug, seconds, lowering, verbose)
                if new_tested % 100 == 0:
                    if verbose:
                        print(
                            f"[{new_tested}] tested={self.stats.total_tested} "
                            f"passed={self.stats.programs_passed} "
                            f"triggers={sum(self.known_root_causes.values())} "
                            f"buckets={len(self.failure_buckets)}",
                            flush=True,
                        )
                    self._write_progress()
        finally:
            self._save_campaign()
        if verbose:
            print()
            print(
                self.stats.summary(
                    sum(self.known_root_causes.values()),
                    len(self.known_root_causes),
                    self._discovery(),
                )
            )
        return self.stats

    def _announce(self, num_iterations: int):
        print(
            f"TileFuzz: {num_iterations} iterations, backend={self.backend}, "
            f"scheduler={self.config.scheduler}, slices={len(self.scheduler.names)}"
        )
        print(f"Output: {self.output_dir}")
        print(f"Environment: {describe()}")
        if self.backend == "triton" and not triton_block_pointers_available():
            print("WARNING: Triton block pointers are unavailable; block-pointer variants excluded")
        print(flush=True)

    def _next_candidate(self, verbose: bool) -> Optional[SliceProgram]:
        accept = lambda p: self._make_sig(p) not in self.tested_configs
        program = self.scheduler.next(random, accept=accept)
        if program is None:
            for _ in range(4):
                program = self.scheduler.next(random, accept=accept)
                if program is not None:
                    break
            else:
                program = self.scheduler.sample(random)
        self.stats.total_generated += 1
        self._attempt += 1
        sig = self._make_sig(program)
        if sig in self.tested_configs:
            if verbose:
                print(f"[{self._attempt}] [DUPLICATE] slice:{program.slice}", flush=True)
            return None
        self.tested_configs.add(sig)
        return program

    def _execute(self, program: SliceProgram):
        from tilefuzz.diff_oracle import derive_diff_peer, is_pure_float_program
        from tilefuzz.sanitizer import lowering_risk_profile, risk_signature, should_audit
        from tilefuzz.slices.bandit import target_mode

        self._inflight = (self._attempt, program.to_dict())
        started = time.monotonic()
        bug = self.oracle.test(program)
        seconds = time.monotonic() - started
        lowering = self.oracle.last_lowering

        is_exec = target_mode(program.params.get("cfg_target", "native"), self.backend) == "exec"
        state = self.scheduler.states.get(program.slice)
        fresh_low = bool(lowering and state is not None and any(f not in state.lowering for f in lowering))

        # Pillar 8: Metamorphic same-backend self-differential oracle on rich IEEE-754 inputs.
        if bug is None and is_exec and self.config.self_diff_prob > 0.0 and random.random() < self.config.self_diff_prob:
            spec = derive_diff_peer(program, random)
            if spec is not None:
                peer, axis, strict_bitwise = spec
                sd_t0 = time.monotonic()
                self.self_diff_stats["audits"] += 1
                if is_pure_float_program(program):
                    self.self_diff_stats["rich_fp_audits"] += 1
                sd_bug = self.oracle.test_self_diff(program, peer, axis, strict_bitwise)
                sd_tests = 1
                if sd_bug is not None:
                    # Confirm deterministic differential mismatch before reporting.
                    sd_tests += 1
                    confirm = self.oracle.test_self_diff(program, peer, axis, strict_bitwise)
                    if confirm is not None and confirm.root_cause == sd_bug.root_cause:
                        bug = sd_bug
                        self.self_diff_stats["mismatches"] += 1
                self._count_route("self_diff", time.monotonic() - sd_t0, sd_tests)

        # Pillar 7: Lowered-IR-guided hardware-sanitizer audit on passing executable programs.
        if bug is None and is_exec and self.config.sanitizer_prob > 0.0:
            run_san, tool = should_audit(
                program,
                self.config.sanitizer_prob,
                random,
                lowering=lowering,
                fresh_lowering=fresh_low,
                audited_sigs=self._audited_sanitizer_sigs,
            )
            if run_san:
                san_t0 = time.monotonic()
                self.sanitizer_stats[f"tool:{tool}"] += 1
                self.sanitizer_stats["ir_guided" if lowering else "fallback"] += 1
                san_bug = self.oracle.test_sanitizer(program, tool)
                san_tests = 1
                if san_bug is not None:
                    # Confirm deterministic reproduction before accepting as a sanitizer bug.
                    san_tests += 1
                    confirm = self.oracle.test_sanitizer(program, tool)
                    if confirm is not None and confirm.root_cause == san_bug.root_cause:
                        bug = san_bug
                        self.sanitizer_stats["violations"] += 1
                else:
                    _, matched = lowering_risk_profile(program, lowering)
                    if matched and len(self._audited_sanitizer_sigs) < 4096:
                        self._audited_sanitizer_sigs.add((risk_signature(program, matched), tool))
                self._count_route("sanitizer", time.monotonic() - san_t0, san_tests)

        self._inflight = None
        self.stats.total_tested += 1
        return bug, seconds, lowering

    def _observe(self, program: SliceProgram, bug: Optional[BugReport], seconds: float, lowering, verbose: bool):
        if bug is not None:
            self._minimize_slice(program, bug)
        bucket = self._record_bucket(bug) if bug is not None else None
        new_bucket = bug is not None and self.failure_buckets[bucket] == 1

        if new_bucket and self.config.cross_dsl:
            try:
                self._cross_dsl(program, bug)
            except Exception as exc:
                self.cross_dsl_verdicts["error"] += 1
                bug.cross_dsl = {"verdict": "error", "error": f"{type(exc).__name__}: {exc}"[:500]}

        if new_bucket and self.config.localize:
            try:
                self._localize(program, bug)
            except Exception as exc:
                self.localization_layers["error"] += 1
                bug.localization = {"layer": "error", "error": f"{type(exc).__name__}: {exc}"[:500]}

        mechanism = None
        if bug is not None and self.mechanism_rules is not None:
            mechanism = self.mechanism_rules.tag(
                bucket,
                bug.failure_key,
                program.slice,
                program.params,
                (getattr(bug, "minimized", None) or {}).get("core"),
                (getattr(bug, "localization", None) or {}).get("layer"),
            )
            bug.mechanism = mechanism

        self.scheduler.observe(
            program,
            bug.root_cause if bug is not None else None,
            bucket,
            seconds,
            lowering=lowering,
            mechanism=mechanism,
        )

        if self.oracle.compilation_complete:
            self.stats.programs_compiled += 1
        if bug is None:
            self.stats.programs_passed += 1
            self._save_passed(program)
            if verbose:
                print(f"[{self._attempt}] [PASSED] slice:{program.slice}", flush=True)
            return

        self.stats.bugs_found.append(bug)
        seen = self.known_root_causes.get(bug.root_cause, 0)
        saved = self.config.max_same_root_cause <= 0 or seen < self.config.max_same_root_cause
        if saved:
            self._save_bug(bug, program)
        self.known_root_causes[bug.root_cause] = seen + 1
        self.root_cause_locations.setdefault(bug.root_cause, Counter())[bug.location] += 1
        if verbose:
            marker = "NEW" if seen == 0 else ("saved" if saved else "dup")
            bcount = self.failure_buckets[bucket]
            blabel = f" [{bucket}{' NEW' if bcount == 1 else f' x{bcount}'}]"
            print(f"[{self._attempt}] [FAILED] ({marker} / {bug.root_cause}) slice:{program.slice}{blabel}", flush=True)

    # ---- minimization, cross-DSL twins, localization ------------------------
    @contextmanager
    def _side_tests(self):
        saved = self.oracle.compilation_complete, self.oracle.last_lowering
        try:
            yield
        finally:
            self.oracle.compilation_complete, self.oracle.last_lowering = saved

    def _minimize_slice(self, program: SliceProgram, bug: BugReport):
        if not self.config.minimize or bug.root_cause in NOISE_ROOTS or bug.root_cause == "self_diff_mismatch":
            return
        wrong = bug.bug_type is BugType.WRONG_RESULT
        sanitizer_err = bug.bug_type is BugType.SANITIZER_ERROR
        generic = not wrong and not sanitizer_err and diagnostic_free(bug.failure_key or "")
        by_core = wrong or generic or sanitizer_err

        if generic:
            base = bug.failure_key

            def same_diagnostic(bucket):
                key = self.failure_bucket_keys.get(bucket, "")
                return " | origin " in key and key.split(" | origin ", 1)[0] == base

            known = self.scheduler.find_core(program, bug.root_cause, None, accept=same_diagnostic)
        else:
            known = self.scheduler.find_core(program, bug.root_cause, None if wrong else bug.failure_bucket)

        if known is not None:
            if by_core:
                bug.failure_bucket = known[1]
                bug.failure_key = self.failure_bucket_keys.get(known[1], bug.failure_key)
            return
        if not by_core and self.scheduler.cores_of(program, bug.failure_bucket) >= self.config.max_cores:
            return
        tested = sum(s.tests for s in self.scheduler.states.values())
        if self.slice_reduction_tests > 0.3 * tested + 2 * self.config.minimize_budget:
            return

        started = time.monotonic()

        def still_fails(candidate: SliceProgram) -> bool:
            self.slice_reduction_tests += 1
            if sanitizer_err:
                tool = bug.root_cause.removeprefix("sanitizer_")
                result = self.oracle.test_sanitizer(candidate, tool)
                return result is not None and result.root_cause == bug.root_cause
            result = self.oracle.test(candidate)
            if result is None:
                return False
            if wrong:
                return result.bug_type is BugType.WRONG_RESULT and result.root_cause == bug.root_cause
            return result.failure_bucket == bug.failure_bucket

        with self._side_tests():
            reduced, kept, used = minimize(program, still_fails, self.config.minimize_budget)
        self._count_route("slice_reduction", time.monotonic() - started, used)
        if by_core:
            bug.failure_bucket, bug.failure_key = failure_bucket(
                bug.error_message, bug.root_cause, bug.location, core_signature(reduced)
            )
        self.scheduler.add_core(program, kept, bug.failure_bucket, bug.root_cause)
        bug.minimized = {
            "program": reduced.to_dict(),
            "core": kept,
            "tests": used,
            "code": self.oracle.emit_code(reduced),
        }

    def _twin_backends(self) -> tuple:
        modules = {"triton": "triton", "tilelang": "tilelang", "cutile": "cuda.tile"}
        wanted = self.config.cross_dsl_backends or tuple(modules)

        def installed(name):
            try:
                return importlib.util.find_spec(modules[name]) is not None
            except (ImportError, ValueError):
                return False

        return tuple(b for b in wanted if b != self.backend and b in modules and installed(b))

    def _cross_dsl(self, program: SliceProgram, bug: BugReport):
        if bug.root_cause in NOISE_ROOTS:
            return
        wrong = bug.bug_type is BugType.WRONG_RESULT
        san = bug.bug_type is BugType.SANITIZER_ERROR
        san_tool = bug.root_cause.removeprefix("sanitizer_") if san else ""
        minimized = getattr(bug, "minimized", None)
        target = SliceProgram.from_dict(minimized["program"]) if minimized else program
        backends = self._twin_backends()
        started = time.monotonic()
        outcomes = []
        with self._side_tests():
            for twin in derive_twins(target, backends, self.config):
                backend = twin.program.backend
                runs = executes(twin.program)
                if (wrong or san) and not runs:
                    outcomes.append({
                        "backend": backend,
                        "status": "skipped: compile only",
                        "changed": twin.changed,
                        "bucket": "",
                        "root_cause": "",
                    })
                    continue
                if backend not in self._twin_oracles:
                    self._twin_oracles[backend] = Oracle(self.config, backend)
                if san:
                    report = self._twin_oracles[backend].test_sanitizer(twin.program, san_tool)
                else:
                    report = self._twin_oracles[backend].test(twin.program)
                if report is None:
                    status = "passes"
                elif report.root_cause in NOISE_ROOTS or "TILESMITH_REJECTED=" in report.error_message:
                    status = "rejected"
                elif report.bug_type is bug.bug_type:
                    status = "same failure kind"
                else:
                    status = "different failure"
                outcomes.append({
                    "backend": backend,
                    "status": status,
                    "changed": twin.changed,
                    "bucket": report.failure_bucket if report else "",
                    "root_cause": report.root_cause if report else "",
                    "executed": runs,
                })
        if outcomes:
            self._count_route("cross_dsl", time.monotonic() - started, len(outcomes))
        verdict = cross_dsl_verdict(outcomes, backends)
        self.cross_dsl_verdicts[verdict] += 1
        bug.cross_dsl = {"verdict": verdict, "twins": outcomes, "backends": list(backends)}

    def _localize(self, program: SliceProgram, bug: BugReport):
        if bug.root_cause in LOCALIZE_NOISE or bug.root_cause == "timeout" or bug.bug_type is BugType.SANITIZER_ERROR:
            return
        if self.localize_tests > 0.1 * self.stats.total_tested + 40:
            return
        minimized = getattr(bug, "minimized", None)
        target = SliceProgram.from_dict(minimized["program"]) if minimized else program
        relative = Path("failed") / (bug.root_cause or "other") / f"failed_{self._kind_label(program)}.localize"
        started = time.monotonic()
        with self._side_tests():
            result = run_localize(
                target,
                self.backend,
                self.config,
                self.output_dir / relative,
                twins=False,
                known_twins=(getattr(bug, "cross_dsl", None) or {}).get("twins"),
                reduce_budget=0,
                log=lambda *args: None,
            )
        tests = 1 + len(result.outcomes)
        self.localize_tests += tests
        self._count_route("localize", time.monotonic() - started, tests)
        self.localization_layers[result.layer] += 1
        bug.localization = {
            "layer": result.layer,
            "confidence": result.confidence,
            "report": str(relative / "REPORT.md"),
        }

    # ---- accounting & persistence -------------------------------------------
    def _record_bucket(self, bug: BugReport) -> str:
        if not bug.failure_bucket:
            bug.failure_bucket, bug.failure_key = failure_bucket(bug.error_message, bug.root_cause, bug.location)
        if bug.failure_bucket not in self.failure_bucket_first_seen:
            self.failure_bucket_first_seen[bug.failure_bucket] = {
                "tested": self.stats.total_tested,
                "seconds": round(self._campaign_seconds(), 1),
                "time": round(time.time(), 1),
            }
        self.failure_buckets[bug.failure_bucket] += 1
        self.failure_bucket_keys.setdefault(bug.failure_bucket, bug.failure_key)
        return bug.failure_bucket

    def _count_route(self, route: str, seconds: float, tests: int = 1):
        entry = self.route_stats.setdefault(route, {"tests": 0, "seconds": 0.0})
        entry["tests"] += tests
        entry["seconds"] = round(entry["seconds"] + seconds, 1)

    def _campaign_seconds(self) -> float:
        return self._historical_seconds + time.time() - self.stats.start_time

    def _discovery(self) -> dict:
        now = self._campaign_seconds()
        noise_prefixes = tuple(f"{r}:" for r in NOISE_ROOTS)
        seen = {
            b: first for b, first in self.failure_bucket_first_seen.items() if not b.startswith(noise_prefixes)
        }
        timed = {
            b: first
            for b, first in seen.items()
            if first.get("tested") is not None and first.get("seconds") is not None
        }
        last = max(timed, key=lambda b: timed[b]["tested"], default=None)
        hours = now / 3600.0
        found_total = len(timed)
        found_last_hour = sum(1 for first in timed.values() if first["seconds"] > now - 3600.0)
        return {
            "failure_triggers": sum(self.known_root_causes.values()),
            "diagnostic_buckets": len(seen),
            "last_new_bucket": dict(timed[last], bucket=last) if last else None,
            "tests_since_new_bucket": self.stats.total_tested
            - (timed[last]["tested"] if last else self.timeline_origin["tested"]),
            "seconds_since_new_bucket": round(now - (timed[last]["seconds"] if last else 0.0), 1),
            "new_buckets_per_hour": round(found_total / hours, 3) if hours else None,
            "new_buckets_last_hour": found_last_hour,
        }

    def _generation_config(self) -> dict:
        cfg = {name: getattr(self.config, name) for name in self.GENERATION_FIELDS}
        cfg["slices"] = list(cfg["slices"])
        cfg["cross_dsl_backends"] = list(cfg["cross_dsl_backends"])
        return cfg

    def _summary(self) -> dict:
        noise_prefixes = tuple(f"{r}:" for r in NOISE_ROOTS)
        non_noise = Counter({b: c for b, c in self.failure_buckets.items() if not b.startswith(noise_prefixes)})
        return {
            "backend": self.backend,
            "environment": environment(),
            "input_seed": self.config.input_seed,
            "generation_config": self._generation_config(),
            "total_tested": self.stats.total_tested,
            "programs_compiled": self.stats.programs_compiled,
            "programs_passed": self.stats.programs_passed,
            "bugs_total": sum(self.known_root_causes.values()),
            "bugs_unique": len(self.known_root_causes),
            "root_causes": self.known_root_causes,
            "root_cause_locations": {c: dict(v) for c, v in self.root_cause_locations.items()},
            "failure_buckets": dict(self.failure_buckets.most_common()),
            "failure_bucket_keys": {
                b: self.failure_bucket_keys.get(b, "") for b, _ in self.failure_buckets.most_common()
            },
            "failure_bucket_first_seen": dict(
                sorted(
                    self.failure_bucket_first_seen.items(),
                    key=lambda item: (item[1].get("tested") is not None, item[1].get("tested") or 0),
                )
            ),
            "campaign_seconds": round(self._campaign_seconds(), 1),
            "timeline_origin": self.timeline_origin,
            "discovery": self._discovery(),
            "failure_species": species(non_noise, samples=self.stats.total_tested),
            "slices": self.scheduler.stats(),
            "slices_bandit": self.scheduler.bandit_stats(),
            "slice_lowering": self.scheduler.lowering_stats(),
            "slice_reduction_tests": self.slice_reduction_tests,
            "cross_dsl": dict(self.cross_dsl_verdicts),
            "localize_tests": self.localize_tests,
            "localization": dict(self.localization_layers),
            "sanitizer_stats": dict(self.sanitizer_stats),
            "self_diff_stats": dict(self.self_diff_stats),
            "route_stats": self.route_stats,
        }

    def _replace_json(self, name: str, data: dict, indent=None):
        path = self.output_dir / name
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=indent), encoding="utf-8")
        tmp.replace(path)

    def _save_campaign(self):
        self._replace_json("summary.json", self._summary(), indent=2)
        version, internal, gauss = random.getstate()
        self._replace_json(
            "rng_state.json",
            {
                "version": version,
                "internalstate": list(internal),
                "gauss_next": gauss,
                "generation_attempts": self._attempt,
            },
        )
        pending_path = self.output_dir / "pending_program.pkl"
        if self._inflight is not None:
            with open(pending_path, "wb") as f:
                pickle.dump(self._inflight, f)
        elif pending_path.exists():
            pending_path.unlink()
        self._replace_json("slice_state.json", self.scheduler.snapshot())
        self._write_progress()

    def _write_progress(self):
        data = {
            "timestamp": time.time(),
            "elapsed_seconds": time.time() - self.stats.start_time,
            "total_tested": self.stats.total_tested,
            "passed": self.stats.programs_passed,
            "compiled": self.stats.programs_compiled,
            "failure_buckets": dict(self.failure_buckets),
            "slices": {
                name: {
                    "tests": s.tests,
                    "passed": s.passed,
                    "rejected": s.rejected,
                    "buckets": len(s.buckets),
                    "pair_cells": len(s.covered),
                }
                for name, s in self.scheduler.states.items()
            },
            "slice_lowering_features": self.scheduler.lowering_stats()["features"],
            "slices_bandit": self.scheduler.bandit_stats(),
            "campaign_seconds": round(self._campaign_seconds(), 1),
            "timeline_origin": self.timeline_origin,
            "discovery": self._discovery(),
            "route_stats": self.route_stats,
        }
        self._replace_json("coverage_progress.json", data)
        with (self.output_dir / "coverage_progress.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(data, sort_keys=True) + "\n")

    @staticmethod
    def _make_sig(program: SliceProgram) -> str:
        return json.dumps(program.to_dict(), sort_keys=True, separators=(",", ":"))

    def _kind_label(self, program: SliceProgram) -> str:
        digest = hashlib.sha256(self._make_sig(program).encode()).hexdigest()[:16]
        return f"slice_{program.slice}_{digest}"

    def _save_bug(self, bug: BugReport, program: SliceProgram):
        root_cause = bug.root_cause or "other"
        failed_dir = self.output_dir / "failed" / root_cause
        failed_dir.mkdir(parents=True, exist_ok=True)
        name = f"failed_{self._kind_label(program)}"
        report = bug.to_dict()
        minimized = getattr(bug, "minimized", None)
        if minimized:
            report["minimized"] = {k: v for k, v in minimized.items() if k != "code"}
        if getattr(bug, "cross_dsl", None):
            report["cross_dsl"] = bug.cross_dsl
        if getattr(bug, "localization", None):
            report["localization"] = bug.localization
        if getattr(bug, "mechanism", None):
            report["mechanism"] = bug.mechanism
        (failed_dir / f"{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (failed_dir / f"{name}.py").write_text(bug.generated_code, encoding="utf-8")
        if minimized:
            (failed_dir / f"{name}.min.py").write_text(minimized["code"], encoding="utf-8")

    def _save_passed(self, program: SliceProgram):
        passed_dir = self.output_dir / "passed"
        passed_dir.mkdir(exist_ok=True)
        name = f"passed_{self._kind_label(program)}"
        meta = program.to_dict()
        meta["input_seed"] = self.config.input_seed
        (passed_dir / f"{name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if self.config.save_passed_code:
            (passed_dir / f"{name}.py").write_text(self.oracle.emit_code(program), encoding="utf-8")
