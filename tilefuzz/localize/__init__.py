"""Layered failure localization for feature-slice programs.

Given a failing SliceProgram, reproduces it under private compiler caches,
optionally reduces it in knob space, runs layer-isolating compiler probes and
cross-DSL semantic twins, infers the responsible compilation layer, collects
intermediate IR artifacts, and writes REPORT.md + localize.json.
"""
import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from tilefuzz.backends.versions import installed
from tilefuzz.oracle import BugType, Oracle
from tilefuzz.program import SliceProgram
from tilefuzz.slices.minimize import core, minimize
from tilefuzz.slices.twin import executes, semantic_differences, twins as derive_twins
from tilefuzz.triage import NOISE_ROOTS as _BASE_NOISE_ROOTS, _PASS

from .probes import TRITON_PTXAS_LEVELS, select, with_pass_configs
from .report import render

NOISE_ROOTS = _BASE_NOISE_ROOTS + ("environment", "rejected", "cutile_frontend_error")

PASS, SAME, DIFFERENT, REJECTED = "passes", "same failure", "different failure", "rejected"


@dataclass
class Outcome:
    probe: str
    layer: str
    description: str
    changes: str
    status: str
    bucket: str = ""
    root_cause: str = ""
    bug_type: str = ""
    message: str = ""
    seconds: float = 0.0
    artifacts: list = field(default_factory=list)
    note: str = ""

    def to_dict(self):
        return dict(self.__dict__)


@dataclass
class Localization:
    backend: str
    kind: str
    target: str
    reproduced: bool
    failure: dict
    reduced: dict
    outcomes: list
    twins: list
    layer: str
    confidence: str
    reasons: list
    versions: dict
    files: dict
    differences: dict = field(default_factory=dict)

    def to_dict(self):
        data = dict(self.__dict__)
        data["outcomes"] = [o.to_dict() for o in self.outcomes]
        data["twins"] = [o.to_dict() for o in self.twins]
        return data


@contextlib.contextmanager
def _environment(values):
    saved = {k: os.environ.get(k) for k in values}
    os.environ.update({k: str(v) for k, v in values.items()})
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _oracle(config, backend, transform=None):
    class ProbeOracle(Oracle):
        def emit_code(self, program):
            code = super().emit_code(program)
            return transform(code) if transform else code

    return ProbeOracle(config, backend)


def run(program: SliceProgram, backend: str, config, env=None, transform=None, scratch=None):
    """Run one oracle test under private compiler caches and optional probe settings."""
    scratch = Path(scratch or tempfile.mkdtemp(prefix="tilefuzz_localize_"))
    caches = {
        "TRITON_CACHE_DIR": scratch / "triton_cache",
        "TILELANG_CACHE_DIR": scratch / "tilelang_cache",
        "TILELANG_TMP_DIR": scratch / "tilelang_tmp",
        "CUDA_TILE_TEMP_DIR": scratch / "cutile_tmp",
    }
    for path in caches.values():
        path.mkdir(parents=True, exist_ok=True)
    values = {**{k: str(v) for k, v in caches.items()}, "PYTHONFAULTHANDLER": "1", **(env or {})}
    oracle = _oracle(config, backend, transform)
    started = time.monotonic()
    with _environment(values):
        report = oracle.test(program)
    code = oracle.emit_code(program)
    return report, time.monotonic() - started, code


def _signal(message):
    found = re.findall(r"signal (\d+)|error code (-?\d+)|SIG[A-Z]+", message or "")
    return found[-1] if found else None


def _same(report, reference, backend=None):
    if reference.bug_type is BugType.WRONG_RESULT:
        return report.bug_type is BugType.WRONG_RESULT
    if report.failure_bucket == reference.failure_bucket:
        return True
    if backend is None or report.root_cause != reference.root_cause:
        return False
    stage = crash_stage(backend, reference.error_message)
    return (
        bool(stage)
        and stage == crash_stage(backend, report.error_message)
        and _signal(report.error_message) == _signal(reference.error_message)
    )


def _status(report, reference, backend=None):
    if report is None:
        return PASS
    if report.root_cause in NOISE_ROOTS or "TILESMITH_REJECTED=" in report.error_message:
        return REJECTED
    return SAME if _same(report, reference, backend) else DIFFERENT


def _tail(message, lines=12):
    message = message or ""
    if len(message) >= 1990 and "\n" in message:
        message = message.split("\n", 1)[1]
    kept = [
        line
        for line in message.splitlines()
        if line.strip() and "Warning" not in line and "warnings.warn" not in line and "import pynvml" not in line
    ]
    return "\n".join(kept[-lines:])


def program_target(program: SliceProgram):
    """Return (target_name, is_native, is_cuda, is_hopper_or_newer)."""
    target = program.params.get("cfg_target", "native")
    native = target == "native"
    cuda = native or target.startswith("sm")
    hopper = target in ("sm90", "sm100", "sm120")
    if native:
        try:
            import torch

            if torch.cuda.is_available():
                hopper = torch.cuda.get_device_capability()[0] >= 9
        except Exception:
            pass
    return target, native, cuda, hopper


def still_fails_like(reference, backend, config, scratch):
    count = [0]

    def predicate(candidate):
        count[0] += 1
        report, _, _ = run(candidate, backend, config, scratch=Path(scratch) / f"reduce_{count[0]}")
        return (
            report is not None
            and _status(report, reference, backend) == SAME
            and report.root_cause == reference.root_cause
        )

    return predicate


def reduce_slice(program: SliceProgram, reference, backend, config, budget, scratch):
    predicate = still_fails_like(reference, backend, config, scratch)
    before = core(program)
    reduced, kept, tests = minimize(program, predicate, budget)
    return reduced, {
        "method": "knob reduction (tilefuzz/slices/minimize.py)",
        "tests": tests,
        "core_before": before,
        "core_after": kept,
    }


_TRITON_STAGES = (
    ("make_cubin", "ptxas (PTX to cubin)"),
    ("make_ptx", "LLVM NVPTX backend (LLVM IR to PTX)"),
    ("make_llir", "TritonGPU to LLVM conversion"),
    ("make_ttgir", "TritonGPU MLIR passes"),
    ("make_ttir", "Triton MLIR passes"),
    ("make_amdgcn", "LLVM AMDGPU backend"),
    ("make_hsaco", "AMD linker (ld.lld)"),
    ("ast_to_ttir", "Triton front end (code generator)"),
)
_TILELANG_STAGES = (
    ("nvcc", "nvcc / generated CUDA source"),
    ("ptxas", "ptxas (via nvcc)"),
    ("CodeGenTileLangCUDA", "TileLang CUDA code generation"),
    ("CodeGenTileLangHIP", "TileLang HIP code generation"),
    ("device_codegen", "TileLang device code generation"),
    ("OptimizeForTarget", "TileLang target optimization passes"),
    ("LowerAndLegalize", "TileLang lowering and legalization passes"),
    ("LayoutInference", "TileLang layout inference"),
)


def crash_stage(backend: str, message: str) -> str:
    if backend == "triton":
        frames = re.findall(r"in (make_\w+|ast_to_ttir)\b", message)
        for name, stage in _TRITON_STAGES:
            if frames and frames[-1] == name:
                return stage
        if "ptxas" in message and ("fatal" in message.lower() or "error code" in message.lower()):
            return "ptxas (PTX to cubin)"
        if "PassManager::run failed" in message:
            return "Triton MLIR passes"
        if "CompilationError" in message:
            return "Triton front end (code generator)"
        return ""
    if backend == "tilelang":
        nvcc = re.search(r"\.(cu|h|cuh)\(\d+\): error", message) or "nvcc fatal" in message
        if "ptxas" in message and ("fatal" in message or "error" in message.lower()) and not nvcc:
            return "ptxas (via nvcc)"
        if nvcc:
            return "nvcc / generated CUDA source"
        for name, stage in _TILELANG_STAGES[2:]:
            if name in message:
                return stage
        passes = re.findall(r"\btl\.transform\.(\w+)|tvm::tl::(\w+)", message)
        if passes:
            name = next(n for n in passes[-1] if n)
            return f"TileLang pass {name}"
        return ""
    if backend == "cutile":
        if "CompilerExecutionError" in message or "CompilerTimeoutError" in message:
            return "tileiras (Tile IR to cubin)"
        if "InternalCompilerError" in message or "InternalError" in message:
            return "cuTile lowering (Python to Tile IR)"
        if "cuda.tile._exception" in message:
            return "cuTile front end"
    return ""


def mlir_pass(message: str) -> str:
    failed = _PASS.search(message) or re.search(r"\| pass (\w+)", message)
    if failed:
        return failed.group(1)
    found = re.findall(r"\b((?:Triton|TritonGPU|NVGPU|TritonAMDGPU|Convert)\w+)\b", message)
    return found[-1] if found else ""


def before_device_compiler(backend: str, report) -> bool:
    stage = crash_stage(backend, report.error_message)
    if backend == "triton":
        return stage in (
            "Triton MLIR passes",
            "TritonGPU MLIR passes",
            "TritonGPU to LLVM conversion",
            "Triton front end (code generator)",
        )
    if backend == "tilelang":
        return bool(stage) and not stage.startswith(("nvcc", "ptxas"))
    return False


def ptxas_release(path) -> str:
    try:
        text = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=30).stdout
        found = re.search(r"release (\d+\.\d+)", text)
        if found:
            return f"ptxas {found.group(1)}"
    except (OSError, subprocess.SubprocessError):
        pass
    return str(path)


def infer(backend: str, reference, outcomes: list, twins: list, wrong: bool):
    """Infer (responsible_layer, confidence, reasons) from probe and twin outcomes."""
    by = {o.probe: o for o in outcomes}

    def status(name):
        return by[name].status if name in by else None

    reasons = []
    if wrong and status("interpreter") == PASS:
        reasons.append(
            "The Triton interpreter computes the expected values: the program and reference agree "
            "with Triton semantics, so compiled code is at fault."
        )
    if status("rerun") == PASS:
        return (
            "not reproduced (nondeterministic or environment-dependent)",
            "low",
            ["The rerun passed under the same settings."],
        )
    stage = crash_stage(backend, reference.error_message) if not wrong else ""
    flipped = [o for o in outcomes if o.status == PASS and o.layer != "none"]
    twin_pass = [t for t in twins if t.status == PASS or (t.status == "compiles" and not wrong)]
    twin_fail = [t for t in twins if t.status in (SAME, DIFFERENT) and t.bug_type == reference.bug_type.value]
    if twins:
        if twin_pass and not twin_fail:
            summary = ", ".join(t.probe + (" compiled only" if t.status == "compiles" else "") for t in twin_pass)
            reasons.append(
                f"Every other DSL {'compiles' if not wrong else 'computes'} the same plan"
                f"{'' if not wrong else ' correctly'} ({summary}): the defect is specific to {backend}."
            )
        elif twin_fail and not twin_pass and wrong:
            reasons.append(
                f"The other DSLs fail the same check ({', '.join(t.probe for t in twin_fail)}): "
                "suspect the shared reference or a shared layer (ptxas, NVVM)."
            )
    if wrong and status("fp_fusion_off" if backend == "triton" else "fmad_off") == PASS:
        reasons.append(
            "Disabling multiply-add contraction removes the difference: the result depends on FMA contraction."
        )
        if status("ptxas_O0") == PASS:
            reasons.append("ptxas -O0 passes too (it disables contraction as well).")
        return "FMA contraction (oracle model)", "medium", reasons
    if backend == "triton":
        if status("ptxas_O0") == PASS:
            levels = [o.probe for o in outcomes if o.probe in ("ptxas_O1", "ptxas_O2") and o.status != PASS]
            passing = [o.probe for o in outcomes if o.probe in ("ptxas_O1", "ptxas_O2") and o.status == PASS]
            reasons.append(
                "ptxas -O0 removes the failure"
                + (f"; {', '.join(passing)} also pass" if passing else "")
                + (f"; {', '.join(levels)} still fail" if levels else "")
                + "."
            )
            if status("ptxas_alt") == PASS:
                reasons.append(f"Another ptxas ({by['ptxas_alt'].note}) compiles it correctly.")
                return "ptxas optimizer (release-specific)", "high", reasons
            if status("ptxas_alt") == SAME:
                reasons.append(f"Another ptxas ({by['ptxas_alt'].note}) fails the same way.")
            return "ptxas optimizer", "high", reasons
        if wrong:
            if status("interpreter") == PASS:
                reasons.append(
                    "ptxas -O0 and FMA contraction do not change it: the deviation arises before ptxas optimization."
                )
                return "Triton compiler (TTIR/TTGIR/LLVM, before ptxas)", "medium", reasons
            if status("interpreter") == SAME:
                reasons.append("The Triton interpreter computes the same wrong values: suspect program or reference.")
                return "program semantics or reference", "medium", reasons
            reasons.append("No probe changes the result; ptxas -O0 fails too.")
            return "Triton compiler or reference (undetermined)", "low", reasons
        if stage:
            name = (
                mlir_pass(reference.failure_key + "\n" + reference.error_message)
                if "MLIR" in stage or "passes" in stage
                else ""
            )
            reasons.append(f"The diagnostic is raised in {stage}" + (f" ({name})" if name else "") + ".")
            if stage.startswith("ptxas") and status("ptxas_O0") == SAME:
                reasons.append("ptxas -O0 fails too.")
            return stage + (f": {name}" if name else ""), "medium", reasons
        return "undetermined", "low", reasons + ["No probe or diagnostic identifies the layer."]
    if backend == "tilelang":
        if status("ptxas_O0") == PASS:
            reasons.append("nvcc -Xptxas -O0 removes the failure.")
            return "ptxas optimizer (via nvcc)", "high", reasons
        if status("device_debug") == PASS:
            reasons.append("nvcc -G removes the failure while -Xptxas -O0 does not: NVVM (cicc) optimization.")
            return "NVVM optimizer (via nvcc)", "medium", reasons
        passes = [
            o
            for o in flipped
            if o.probe in ("no_unswitch", "no_smem_reuse", "no_vectorize256", "no_async_specialize")
        ]
        if passes:
            reasons.append("Disabling " + ", ".join(f"{o.layer} ({o.probe})" for o in passes) + " removes the failure.")
            return passes[0].layer, "high" if len(passes) == 1 else "medium", reasons
        if stage:
            reasons.append(f"The diagnostic is raised in {stage}; none of the probes changes it.")
            return stage, "medium", reasons
        if wrong:
            reasons.append("No probe changes the result: TileLang lowering (inspect per-pass IR dump).")
            return "TileLang lowering (undetermined pass)", "low", reasons
        return "undetermined", "low", reasons + ["No probe or diagnostic identifies the layer."]
    if backend == "cutile":
        if status("opt0") == PASS:
            reasons.append("tileiras at optimization level 0 removes the failure.")
            return "tileiras optimizer", "high", reasons
        if stage:
            reasons.append(f"The diagnostic is raised in {stage}.")
            return stage, "medium", reasons
    return "undetermined", "low", reasons


def dump_settings(backend: str, directory, probe):
    directory = Path(directory)
    if backend == "triton":
        return dict(probe.env, TRITON_DUMP_DIR=str(directory / "triton")), {}
    if backend == "tilelang":
        (directory / "ptx").mkdir(parents=True, exist_ok=True)
        return {}, {
            "tl.enable_dump_ir": True,
            "tl.dump_ir_path": str(directory / "tilelang_ir"),
            "cuda.kernels_output_dir": str(directory / "cuda"),
            "tl.device_compile_flags": ["--keep", "--keep-dir", str(directory / "ptx")],
        }
    return {
        "CUDA_TILE_DUMP_TILEIR": str(directory / "tileir"),
        "CUDA_TILE_DUMP_BYTECODE": str(directory / "bytecode"),
    }, {}


def _prune_artifacts(directory, limit=16 * 1024**2):
    directory = Path(directory)
    if not directory.exists():
        return 0
    removed = 0
    for path in directory.rglob("*"):
        try:
            name = path.name
            if path.is_file() and (
                name.endswith((".ii", ".module_id", ".o", ".fatbin", ".fatbin.c", ".reg.c"))
                or ".cudafe1." in name
                or path.stat().st_size > limit
            ):
                path.unlink()
                removed += 1
        except OSError:
            pass
    return removed


def _artifacts(directory, limit=400):
    directory = Path(directory)
    if not directory.exists():
        return []
    keep = (
        ".ttir", ".ttgir", ".llir", ".ptx", ".amdgcn", ".json", ".cu", ".py",
        ".mlir", ".tileir", ".tileirbc", ".bc", ".cubin", ".hsaco", ".txt",
    )
    files = sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix in keep)
    return [str(p.relative_to(directory.parent)) for p in files[:limit]]


def probe_changes(probe, env, configs):
    parts = [f"{k}={v}" for k, v in env.items() if k not in ("TRITON_DUMP_DIR",)]
    parts += [
        f"{k}={v}" for k, v in configs.items() if k not in ("tl.dump_ir_path", "cuda.kernels_output_dir")
    ]
    return ", ".join(parts) or "-"


def campaign_twins(entries, reference):
    status_map = {"passes": PASS, "same failure kind": SAME, "different failure": DIFFERENT, "rejected": REJECTED}
    outcomes = []
    for entry in entries or []:
        state = entry.get("status", "")
        if state.startswith("skipped"):
            state = "skipped (compile only here)"
        elif state == "passes" and entry.get("executed") is False:
            state = "compiles"
        else:
            state = status_map.get(state, state)
        outcome = Outcome(
            entry.get("backend", "?"),
            "cross-DSL twin",
            "run by campaign",
            ", ".join(f"{k}={v}" for k, v in sorted((entry.get("changed") or {}).items())) or "-",
            state,
            bucket=entry.get("bucket", ""),
            root_cause=entry.get("root_cause", ""),
        )
        if state == SAME:
            outcome.bug_type = reference.bug_type.value
        outcomes.append(outcome)
    return outcomes


def localize(
    program: SliceProgram,
    backend: str,
    config,
    out,
    reference=None,
    alt_ptxas=None,
    reduce_budget: int = 0,
    twins: bool = True,
    log=print,
    known_twins=None,
) -> Localization:
    """Localize one slice failure; writes out/REPORT.md and out/localize.json."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="tilefuzz_localize_"))
    kind = f"slice:{program.slice}"
    try:
        log(f"[localize] reproducing ({kind}, {backend})")
        base, _, code = run(program, backend, config, scratch=scratch / "base")
        (out / "original.py").write_text(code, encoding="utf-8")
        (out / "original.json").write_text(json.dumps(program.to_dict(), indent=2), encoding="utf-8")
        if base is None:
            result = Localization(
                backend, kind, program_target(program)[0], False, reference or {}, {}, [], [],
                "not reproduced", "low", ["The program passed when re-run."], _versions(backend), {},
            )
            _write(out, result, program)
            return result
        failure = {
            "bug_type": base.bug_type.value,
            "root_cause": base.root_cause,
            "bucket": base.failure_bucket,
            "key": base.failure_key,
            "location": base.location,
            "message": _tail(base.error_message, 25),
        }
        wrong = base.bug_type is BugType.WRONG_RESULT
        reduced, summary = program, {}
        if reduce_budget > 0 and base.root_cause not in NOISE_ROOTS:
            log(f"[localize] reducing (budget {reduce_budget})")
            reduced, summary = reduce_slice(program, base, backend, config, reduce_budget, scratch / "reduce")
            if reduced is not program:
                again, _, _ = run(reduced, backend, config, scratch=scratch / "reduced")
                if again is None or _status(again, base, backend) != SAME:
                    log("[localize] reduced program failed differently; keeping original")
                    reduced, summary = program, dict(summary, discarded=True)
                else:
                    base = again
        code = _oracle(config, backend).emit_code(reduced)
        (out / "repro.py").write_text(code, encoding="utf-8")
        (out / "program.json").write_text(json.dumps(reduced.to_dict(), indent=2), encoding="utf-8")
        target, native, cuda, hopper = program_target(reduced)
        probes = select(backend, wrong, native, cuda, hopper)
        if not wrong and before_device_compiler(backend, base):
            probes = [p for p in probes if p.name not in ("ptxas_O0", "ptxas_alt", "device_debug")]
        if alt_ptxas is None and backend == "triton":
            alt_ptxas = default_alt_ptxas()
        outcomes = []
        (out / "probes").mkdir(exist_ok=True)
        queue = list(probes)
        while queue:
            probe = queue.pop(0)
            env, configs = dict(probe.env), dict(probe.pass_configs)
            if probe.name == "ptxas_alt":
                if not alt_ptxas:
                    continue
                env["TRITON_PTXAS_PATH"] = alt_ptxas
                env["TRITON_PTXAS_BLACKWELL_PATH"] = alt_ptxas
            if probe.dump:
                env, configs = dump_settings(backend, out / "artifacts", probe)
            transform = (lambda c, cfg=configs: with_pass_configs(c, cfg)) if configs else None
            log(f"[localize] probe {probe.name}")
            report, seconds, probe_code = run(
                reduced, backend, config, env=env, transform=transform, scratch=scratch / probe.name
            )
            name = f"probes/{probe.name}"
            if transform:
                (out / f"{name}.py").write_text(probe_code, encoding="utf-8")
            (out / f"{name}.env").write_text("".join(f"{k}={v}\n" for k, v in env.items()), encoding="utf-8")
            outcome = Outcome(
                probe.name, probe.layer, probe.description, probe_changes(probe, env, configs),
                _status(report, base, backend), seconds=round(seconds, 1),
            )
            if probe.name == "ptxas_alt":
                outcome.note = ptxas_release(alt_ptxas)
            if report is not None:
                outcome.bucket, outcome.root_cause = report.failure_bucket, report.root_cause
                outcome.bug_type = report.bug_type.value
                outcome.message = _tail(report.error_message, 6)
            if probe.dump:
                _prune_artifacts(out / "artifacts")
                outcome.artifacts = _artifacts(out / "artifacts")
            outcomes.append(outcome)
            if probe.name == "ptxas_O0" and backend == "triton" and outcome.status == PASS:
                queue[0:0] = list(TRITON_PTXAS_LEVELS)
        twin_outcomes, differences = [], {}
        if twins:
            twin_outcomes = run_twins(reduced, base, config, scratch / "twins", out, log)
            differences = no_twin_reasons(reduced, twin_outcomes, config)
        elif known_twins:
            twin_outcomes = campaign_twins(known_twins, base)
        layer, confidence, reasons = infer(backend, base, outcomes, twin_outcomes, wrong)
        failure.update(reduced_bucket=base.failure_bucket, reduced_message=_tail(base.error_message, 25))
        result = Localization(
            backend, f"slice:{reduced.slice}", target, True, failure, summary, outcomes, twin_outcomes,
            layer, confidence, reasons, _versions(backend),
            {"repro": "repro.py", "original": "original.py"}, differences,
        )
        _write(out, result, reduced)
        return result
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def run_twins(program: SliceProgram, base, config, scratch, out, log):
    outcomes = []
    wrong = base.bug_type is BugType.WRONG_RESULT
    for twin in derive_twins(program):
        runs = executes(twin.program)
        if wrong and not runs:
            outcomes.append(Outcome(twin.program.backend, "cross-DSL twin", twin.note, "-", "skipped (compile only here)"))
            continue
        log(f"[localize] twin {twin.program.backend}")
        try:
            report, seconds, code = run(
                twin.program, twin.program.backend, config, scratch=scratch / twin.program.backend
            )
        except Exception as exc:
            outcomes.append(
                Outcome(twin.program.backend, "cross-DSL twin", twin.note, "-", "unavailable", message=str(exc)[-300:])
            )
            continue
        (out / "twins").mkdir(exist_ok=True)
        (out / f"twins/{twin.program.backend}.py").write_text(code, encoding="utf-8")
        status = (
            PASS
            if report is None
            else (
                REJECTED
                if report.root_cause in NOISE_ROOTS or "TILESMITH_REJECTED=" in report.error_message
                else SAME if report.bug_type is base.bug_type else DIFFERENT
            )
        )
        outcome = Outcome(
            twin.program.backend,
            "cross-DSL twin",
            twin.note,
            ", ".join(f"{k}={v}" for k, v in sorted(twin.changed.items())) or "-",
            status if runs or status != PASS else "compiles",
            seconds=round(seconds, 1),
            note="" if runs else "compile only here",
        )
        if report is not None:
            outcome.bucket, outcome.root_cause = report.failure_bucket, report.root_cause
            outcome.bug_type, outcome.message = report.bug_type.value, _tail(report.error_message, 6)
        outcomes.append(outcome)
    return outcomes


def no_twin_reasons(program: SliceProgram, outcomes, config):
    have = {o.probe for o in outcomes}
    return {
        backend: pair
        for backend, pair in semantic_differences(program, config).items()
        if backend not in have
    }


def default_alt_ptxas():
    candidates = [os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"]
    try:
        import triton

        bundled = Path(triton.__file__).parent / "backends" / "nvidia" / "bin" / "ptxas"
    except Exception:
        bundled = None
    for root in candidates:
        if not root:
            continue
        path = Path(root) / "bin" / "ptxas"
        if path.exists() and (bundled is None or not bundled.exists() or _digest(path) != _digest(bundled)):
            return str(path)
    return None


def _digest(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _versions(backend: str):
    names = {"triton": ("triton", "torch"), "tilelang": ("tilelang", "torch"), "cutile": ("cuda-tile", "torch")}
    versions = {name: installed(name) for name in names.get(backend, ())}
    if backend == "triton":
        try:
            from triton.backends.nvidia.compiler import get_ptxas_version

            versions["ptxas"] = get_ptxas_version().split("release")[-1].strip().split(",")[0]
        except Exception:
            pass
    return versions


def _write(out: Path, result: Localization, program: SliceProgram):
    (out / "localize.json").write_text(json.dumps(result.to_dict(), indent=2, default=str), encoding="utf-8")
    (out / "REPORT.md").write_text(render(result, program), encoding="utf-8")
