"""Failure triage: diagnostic normalization, bucket keys, and species estimators."""
import hashlib
import re

NOISE_ROOTS = (
    "oracle_unstable",
    "unsupported_feature",
    "shared_memory_overflow",
    "warp_partition",
    "gpu_oom",
    "timeout",
    "register_limit",
)

_EXCEPTION = re.compile(r"^(?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*(?:Error|Exception|OutOfResources)(?::|$)")
_CHAINED = (
    "The above exception was the direct cause of the following exception:",
    "During handling of the above exception, another exception occurred:",
)
_FRAME = re.compile(r'^\s*File "[^"]*", line \d+, in (.+)$')
_PLUMBING = {"LogFatal", "~LogFatal", "raise_", "__call__", "<module>"}
_DTYPE = re.compile(r"(?:u?int|b?float|fp)\d+\w*")
_PATH = re.compile(r"(?<![\w.])(?:/[\w.+-]+)+")
_SIGNAL = re.compile(r"Process terminated by signal \d+ \((\w+)\)")

_MLIR_TYPE = re.compile(r"\b(?:bf16|[fi]\d+(?:E\d+M\d+(?:FNUZ|FN|B\d+)?)?|ui\d+)\b")
_PASS = re.compile(r"Pipeline failed while executing \[`(\w+)`")
_MLIR_DETAIL = re.compile(
    r"^(?:LLVM ERROR: .*|Unsupported .*|.*Assertion `.*|.*\berror: (?!Failures have been detected).*)$",
    re.MULTILINE,
)
_NVCC = re.compile(r"([\w.]+)\.(cu|h|hpp|cuh)\(\d+\): error: (.*)")
_TILEIRAS = re.compile(r"CompilerExecutionError: Return code -?\d+\n+(.+)")
_PTXAS = re.compile(r"^\s*ptxas\b[^\n]*?\b(?:error|fatal)\s*:\s*(?!Ptx assembly aborted)([^\n]+)", re.M | re.I)
_PTXAS_PLACE = re.compile(r" at line \d+| in function [\w$]+|\.\s+(?:Try to compile|Compile the program) .*$")

_GENERIC_TILEIRAS = (
    "failed to compile tile ir program",
    "unknown location",
    "malloc(",
    "free(",
    "double free",
    "corrupted ",
    "munmap_chunk",
    "realloc(",
)
_GPU_FAULTS = (
    "illegal memory access",
    "misaligned address",
    "unspecified launch failure",
    "illegal instruction",
    "invalid program counter",
    "misaligned pc",
    "invalid address space",
)


def _normalize(text: str, limit: int = 200) -> str:
    text = _PATH.sub("<path>", text)
    text = re.sub(r"0x[0-9a-fA-F]+", "0x#", text)
    text = re.sub(r"(?<![\w.#])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", "#", text)
    text = re.sub(
        r"(?<![\w.])[A-Za-z_]\w*",
        lambda m: m.group() if _DTYPE.fullmatch(m.group()) else re.sub(r"\d+", "#", m.group()),
        text,
    )
    return " ".join(text.split())[:limit]


def _diagnostic(line: str) -> str:
    return _normalize(re.sub(r"(Check failed: \(.*?\) is false):.*", r"\1", line))


def _frame(lines) -> str:
    for line in reversed(lines):
        match = _FRAME.match(line)
        if match:
            name = match.group(1).split("(")[0].split()[-1].split("::")[-1]
            if name not in _PLUMBING:
                return name
    return ""


def _protected(text: str) -> str:
    """Normalize a backend diagnostic while preserving MLIR element types."""
    kept = []
    text = _MLIR_TYPE.sub(lambda m: kept.append(m.group()) or f"TYPE{len(kept) - 1}T", text)
    text = _normalize(text)
    return re.sub(r"TYPE#T", lambda m: kept.pop(0) if kept else "TYPE", text)


def _backend_detail(message: str) -> list:
    detail = []
    if "PassManager::run failed" in message:
        failed = _PASS.search(message)
        if failed:
            detail.append("pass " + failed.group(1))
        first = _MLIR_DETAIL.search(message)
        if first:
            line = first.group()
            if "Assertion `" in line:
                line = "Assertion " + line.split("Assertion `", 1)[1]
            detail.append(_protected(line.split(": error: ")[-1]))
    nvcc = _NVCC.search(message)
    if nvcc:
        where = "" if nvcc.group(1) == "tvm_kernels" else f"{nvcc.group(1)}.{nvcc.group(2)}: "
        detail.append("nvcc " + where + _normalize(nvcc.group(3)))
    tileiras = _TILEIRAS.search(message)
    if tileiras:
        detail.append("tileiras " + _protected(tileiras.group(1).strip()))
    ptxas = _PTXAS.search(message)
    if ptxas:
        detail.append("ptxas " + _normalize(_PTXAS_PLACE.sub("", ptxas.group(1).strip())))
    return detail


def failure_key(message: str, location: str = "") -> str:
    """Normalized failure signature combining exception, innermost frame, and backend error."""
    lines = message.rstrip().splitlines()
    exceptions = [i for i, line in enumerate(lines) if _EXCEPTION.match(line)]
    last = exceptions[-1] if exceptions else len(lines)
    text = lines[last] if exceptions else next((line for line in reversed(lines) if line.strip()), "")
    parts = [_diagnostic(text)]
    frame = _frame(lines[:last])
    if frame:
        parts.append("in " + _normalize(frame))
    marker = min((message.find(m) for m in _CHAINED if m in message), default=-1)
    if marker >= 0:
        roots = [line for line in message[:marker].splitlines() if _EXCEPTION.match(line)]
        if roots and _diagnostic(roots[-1]) != parts[0]:
            parts.append("from " + _diagnostic(roots[-1]))
    carets = [i for i in range(last, len(lines)) if lines[i].strip() == "^"]
    if exceptions and "CompilationError" in text and carets and carets[-1] > 0:
        caret = carets[-1]
        call = re.match(r"\(*([\w.]+)", lines[caret - 1][lines[caret].index("^") :])
        if call:
            parts.append("at " + _normalize(call.group(1)))
        detail = next((line for line in lines[caret + 1 :] if line.strip()), "")
        if detail:
            parts.append(_normalize(detail))
    parts += _backend_detail(message)
    sig = _SIGNAL.search(message)
    if sig and sig.group(1) not in text:
        parts.append("signal " + sig.group(1))
    if not exceptions and location:
        parts.append("at " + _normalize(location))
    return " | ".join(parts)


def diagnostic_free(key: str) -> bool:
    """True for crashes whose diagnostic names no specific compiler mechanism (re-bucketed by core)."""
    parts = [part.strip().lower() for part in key.split(" | origin ", 1)[0].split(" | ")]
    head = parts[0] if parts else ""
    if "compilerexecutionerror: return code" in head:
        details = [part[len("tileiras ") :] for part in parts if part.startswith("tileiras ")]
        return not details or details[0].startswith(_GENERIC_TILEIRAS)
    if head.startswith("process terminated by signal"):
        return not any(part.startswith(("pass ", "nvcc ", "tileiras ")) for part in parts[1:])
    return "cuda error:" in head and any(fault in head for fault in _GPU_FAULTS)


def failure_bucket(message: str, root_cause: str, location: str = "", origin: str = ""):
    """Return (bucket_id, normalized_key)."""
    key = failure_key(message, location)
    if origin:
        key += " | origin " + origin
    return f"{root_cause or 'other'}:{hashlib.sha1(key.encode()).hexdigest()[:10]}", key


def species(counts: dict, samples=None) -> dict:
    """Good-Turing unseen probability and Chao1 lower bound over species counts."""
    f1 = sum(1 for count in counts.values() if count == 1)
    f2 = sum(1 for count in counts.values() if count == 2)
    chao1 = len(counts) + (f1 * f1 / (2 * f2) if f2 else f1 * (f1 - 1) / 2)
    result = {"observed": len(counts), "singletons": f1, "doubletons": f2, "chao1": round(chao1, 2)}
    if samples is not None:
        result.update(samples=samples, unseen_probability=round(f1 / samples, 6) if samples else 1.0)
    return result
