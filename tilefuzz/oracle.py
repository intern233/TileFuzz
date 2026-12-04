"""Isolated subprocess execution and bug classification for feature-slice harnesses."""
from dataclasses import dataclass, field
from enum import Enum
import os
import shutil
import signal
import subprocess
import tempfile
import time
from typing import Optional

from tilefuzz.backends import get_backend
from tilefuzz.backends.diagnostics import failure_location
from tilefuzz.config import Config, DEFAULT_CONFIG
from tilefuzz.program import SliceProgram
from tilefuzz.triage import failure_bucket

_MARKERS = ("TILESMITH_TARGET=", "TILESMITH_REJECTED=", "TILESMITH_CUTILE_COMPAT=")


def run_isolated(command, timeout: float, **options) -> subprocess.CompletedProcess:
    """Run command in its own POSIX session and kill the entire process group on timeout."""
    options.setdefault("start_new_session", os.name == "posix")
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **options
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            if os.name == "posix" and options["start_new_session"]:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
            stdout, stderr = process.communicate()
            if isinstance(exc, subprocess.TimeoutExpired):
                raise subprocess.TimeoutExpired(command, timeout, output=stdout, stderr=stderr) from None
            raise
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def _bounded(message: str, limit: int = 2000) -> str:
    """Keep the trailing diagnostic plus key harness markers printed earlier."""
    tail = message[-limit:]
    foreign = "TILESMITH_TARGET=" in message
    kept = [
        line
        for line in message.splitlines()
        if line not in tail
        and (line.startswith(_MARKERS) or (foreign and "error: Unsupported conversion from" in line))
    ][:4]
    return "\n".join(kept + [tail]) if kept else tail


def _process_error(result: subprocess.CompletedProcess) -> str:
    message = result.stderr.strip() or result.stdout.strip()
    if not message:
        message = f"Process exited with return code {result.returncode}"
    if result.returncode < 0:
        signum = -result.returncode
        try:
            name = signal.Signals(signum).name
        except ValueError:
            name = "unknown"
        message += f"\nProcess terminated by signal {signum} ({name})"
    return message


def _take_lowering(stdout: str):
    """Extract (frozenset of lowering features or None, remaining stdout)."""
    features, kept = None, []
    for line in (stdout or "").splitlines(keepends=True):
        if line.startswith("TILESMITH_LOWERING="):
            features = frozenset(f for f in line.strip().split("=", 1)[1].split(",") if f)
        else:
            kept.append(line)
    return features, "".join(kept)


class BugType(Enum):
    COMPILE_CRASH = "compile_crash"
    RUNTIME_CRASH = "runtime_crash"
    WRONG_RESULT = "wrong_result"
    SANITIZER_ERROR = "sanitizer_error"
    TIMEOUT = "timeout"
    ORACLE_UNSTABLE = "oracle_unstable"


@dataclass
class BugReport:
    bug_type: BugType
    error_message: str
    params: dict = field(default_factory=dict)
    dtype: str = ""
    compute_kind: str = ""
    generated_code: str = ""
    timestamp: float = field(default_factory=time.time)
    root_cause: str = ""
    location: str = ""
    failure_bucket: str = ""
    failure_key: str = ""

    def to_dict(self) -> dict:
        result = {
            "bug_type": self.bug_type.value,
            "root_cause": self.root_cause,
            "location": self.location,
            "compute_kind": self.compute_kind,
            "params": self.params,
            "dtype": self.dtype,
            "error_message": self.error_message[:2000],
            "timestamp": self.timestamp,
        }
        if self.failure_bucket:
            result["failure_bucket"] = self.failure_bucket
            result["failure_key"] = self.failure_key
        return result

    def summary(self) -> str:
        return f"[{self.bug_type.value}|{self.root_cause}] {self.compute_kind} bucket={self.failure_bucket}"


class Oracle:
    """Emit a self-contained slice harness, run it isolated, and classify any failure."""

    def __init__(self, config: Config = DEFAULT_CONFIG, backend: Optional[str] = None):
        self.config = config
        self.backend = backend or config.backend
        self.backend_impl = get_backend(self.backend)
        self.compilation_complete = False
        self.last_lowering = None

    def emit_code(self, program: SliceProgram) -> str:
        from tilefuzz.slices import emit_slice

        return emit_slice(program, self.config)

    def _timeout(self, program: SliceProgram) -> float:
        from tilefuzz.slices import SLICES

        variants = len(SLICES[program.slice].variants(program.params, program.backend))
        return self.config.compile_timeout * max(1, variants) + self.config.execute_timeout

    def _meta(self, program: SliceProgram):
        dtypes = sorted({str(v) for k, v in program.params.items() if k.endswith("_dt") or k == "dt"})
        params = program.params_dict
        params["input_seed"] = self.config.input_seed
        return params, "+".join(dtypes), f"slice:{program.slice}"

    def test(self, program: SliceProgram) -> Optional[BugReport]:
        """Run a SliceProgram in an isolated subprocess; return None on pass."""
        if not isinstance(program, SliceProgram):
            raise TypeError(f"TileFuzz oracle accepts SliceProgram only, got {type(program).__name__}")
        code = self.emit_code(program)
        self.compilation_complete = False
        self.last_lowering = None
        options = dict(self.backend_impl.execution_options())
        scratch = tempfile.mkdtemp(prefix="tilefuzz_tmp_")
        options["env"] = dict(options.get("env", os.environ), TMPDIR=scratch)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, prefix="tilefuzz_") as f:
            f.write(code)
            script_path = f.name
        try:
            result = run_isolated(
                self.backend_impl.execution_command(script_path),
                timeout=self._timeout(program),
                **options,
            )
            self.last_lowering, result.stdout = _take_lowering(result.stdout)
            self.compilation_complete = (
                result.returncode == 0 or "TILESMITH_STAGE=execute" in (result.stderr or "")
            )
            if result.returncode != 0:
                return self._failure(program, code, _process_error(result))
        except subprocess.TimeoutExpired as exc:
            return self._timeout_report(program, code, exc)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
            try:
                os.unlink(script_path)
            except OSError:
                pass
        return None

    def test_sanitizer(self, program: SliceProgram, tool: str = "memcheck") -> Optional[BugReport]:
        """Re-execute a passing SliceProgram under NVIDIA compute-sanitizer (DSL frames only)."""
        from tilefuzz.sanitizer import build_sanitizer_command, find_compute_sanitizer, parse_sanitizer_output
        from tilefuzz.slices import slice_origin

        if not find_compute_sanitizer():
            return None
        code = self.emit_code(program)
        options = dict(self.backend_impl.execution_options())
        scratch = tempfile.mkdtemp(prefix="tilefuzz_san_")
        options["env"] = dict(options.get("env", os.environ), TMPDIR=scratch)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, prefix="tilefuzz_san_") as f:
            f.write(code)
            script_path = f.name
        try:
            cmd = build_sanitizer_command(tool, self.backend_impl.execution_command(script_path))
            result = run_isolated(cmd, timeout=min(90.0, self._timeout(program)), **options)
            combined = (result.stdout or "") + "\n" + (result.stderr or "")
            violations = parse_sanitizer_output(combined, tool)
            if not violations:
                return None
            first = violations[0]
            root_cause = f"sanitizer_{tool}"
            summary = f"SanitizerError({tool}): {first['header']} | in {first['frames'][0]}\n{first['text']}"
            bucket, key = failure_bucket(
                summary, root_cause, location=f"sanitizer:{tool}", origin=slice_origin(program)
            )
            params, dtype, compute_kind = self._meta(program)
            return BugReport(
                bug_type=BugType.SANITIZER_ERROR,
                error_message=_bounded(summary),
                params=params,
                dtype=dtype,
                compute_kind=compute_kind,
                generated_code=code,
                root_cause=root_cause,
                location=f"sanitizer:{tool}",
                failure_bucket=bucket,
                failure_key=key,
            )
        except subprocess.TimeoutExpired:
            return None
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
            try:
                os.unlink(script_path)
            except OSError:
                pass

    def test_self_diff(self, program: SliceProgram, peer: SliceProgram, axis: str, strict_bitwise: bool) -> Optional[BugReport]:
        """Run metamorphic same-backend self-differential check on identical (rich IEEE-754) GPU inputs."""
        from tilefuzz.diff_oracle import build_self_diff_bundle
        from tilefuzz.slices import slice_origin

        code_a, code_b, driver, rich_fp = build_self_diff_bundle(program, peer, axis, strict_bitwise, self.config)
        options = dict(self.backend_impl.execution_options())
        scratch = tempfile.mkdtemp(prefix="tilefuzz_sdiff_")
        options["env"] = dict(options.get("env", os.environ), TMPDIR=scratch)
        try:
            with open(os.path.join(scratch, "prog_a.py"), "w", encoding="utf-8") as fa:
                fa.write(code_a)
            with open(os.path.join(scratch, "prog_b.py"), "w", encoding="utf-8") as fb:
                fb.write(code_b)
            driver_path = os.path.join(scratch, "driver.py")
            with open(driver_path, "w", encoding="utf-8") as fd:
                fd.write(driver)
            result = run_isolated(
                self.backend_impl.execution_command(driver_path),
                timeout=min(120.0, self._timeout(program) * 2.0),
                **options,
            )
            if result.returncode == 0:
                return None
            err = _process_error(result)
            # Only report confirmed differential output mismatches (ignore clean peer rejections / compile crashes).
            if "TILESMITH_REJECTED=" in err or "WRONG RESULT: self_diff(" not in err:
                return None
            root_cause = "self_diff_mismatch"
            loc = f"self_diff:{axis.split(':', 1)[0]}"
            origin = f"{slice_origin(program)} diff={axis}"
            bucket, key = failure_bucket(err, root_cause, location=loc, origin=origin)
            params, dtype, compute_kind = self._meta(program)
            params["self_diff"] = {"axis": axis, "rich_fp": rich_fp, "peer": peer.to_dict()}
            combined_code = (
                f"# --- SELF-DIFFERENTIAL REPRODUCER (axis={axis}, rich_fp={rich_fp}) ---\n"
                f"# Save prog_a.py (target) and prog_b.py (peer) alongside driver.py\n"
                + code_a
                + "\n# === PEER PROGRAM ===\n"
                + code_b
            )
            return BugReport(
                bug_type=BugType.WRONG_RESULT,
                error_message=_bounded(err),
                params=params,
                dtype=dtype,
                compute_kind=compute_kind,
                generated_code=combined_code,
                root_cause=root_cause,
                location=loc,
                failure_bucket=bucket,
                failure_key=key,
            )
        except subprocess.TimeoutExpired:
            return None
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    def _failure(self, program: SliceProgram, code: str, error_msg: str) -> BugReport:
        from tilefuzz.slices import slice_origin

        bug_type = self.backend_impl.classify_error(error_msg)
        root_cause = self.backend_impl.classify_root_cause(error_msg)
        location = failure_location(error_msg)
        origin = slice_origin(program) if bug_type is BugType.WRONG_RESULT else ""
        bucket, key = failure_bucket(error_msg, root_cause, location=location, origin=origin)
        params, dtype, compute_kind = self._meta(program)
        return BugReport(
            bug_type=bug_type,
            error_message=_bounded(error_msg),
            params=params,
            dtype=dtype,
            compute_kind=compute_kind,
            generated_code=code,
            root_cause=root_cause,
            location=location,
            failure_bucket=bucket,
            failure_key=key,
        )

    def _timeout_report(self, program: SliceProgram, code: str, exc: subprocess.TimeoutExpired) -> BugReport:
        stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        location = failure_location(stderr)
        bucket, key = failure_bucket("Execution timed out", "timeout", location=location)
        params, dtype, compute_kind = self._meta(program)
        return BugReport(
            bug_type=BugType.TIMEOUT,
            error_message="Execution timed out",
            params=params,
            dtype=dtype,
            compute_kind=compute_kind,
            generated_code=code,
            root_cause="timeout",
            location=location,
            failure_bucket=bucket,
            failure_key=key,
        )
