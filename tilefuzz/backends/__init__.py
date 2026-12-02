"""Backend adapters for TileLang, Triton, and cuTile.

All three backends share the feature-slice IR, exact reference runtime,
scheduler, knob minimizer, and localization pipeline. Backend-specific code is
restricted to execution environment (e.g. Triton's CUDA 13 -> 12 ptxas shim)
and diagnostic classification.
"""
import os
import sys
from typing import Dict

from .diagnostics import classify_cutile, classify_root_cause
from .ptxas_compat import compat_env

BACKENDS = ("tilelang", "triton", "cutile")


class Backend:
    name: str = ""

    def execution_command(self, script_path: str) -> list:
        return [sys.executable, script_path]

    def execution_options(self) -> dict:
        return {}

    def classify_error(self, message: str):
        from tilefuzz.oracle import BugType

        lower = message.lower()
        if "oracle unstable" in lower:
            return BugType.ORACLE_UNSTABLE
        if "wrong result" in lower:
            return BugType.WRONG_RESULT
        if "cuda" in lower and "runtime" in lower:
            return BugType.RUNTIME_CRASH
        return BugType.COMPILE_CRASH

    def classify_root_cause(self, message: str) -> str:
        return classify_root_cause(message)


class TileLangBackend(Backend):
    name = "tilelang"


class TritonBackend(Backend):
    name = "triton"

    def execution_options(self) -> dict:
        """Install the CUDA 13 -> 12 ELF header wrapper for Triton main when needed."""
        env = compat_env(dict(os.environ))
        return {"env": env} if env is not None else {}


class CuTileBackend(Backend):
    name = "cutile"

    def classify_root_cause(self, message: str) -> str:
        lower = message.lower()
        if not any(m in lower for m in ("wrong result", "tilesmith_rejected=", "oracle unstable")):
            root = classify_cutile(message)
            if root is not None:
                return root
        return classify_root_cause(message)


_REGISTRY: Dict[str, Backend] = {
    "tilelang": TileLangBackend(),
    "triton": TritonBackend(),
    "cutile": CuTileBackend(),
}


def get_backend(name: str) -> Backend:
    if name not in _REGISTRY:
        raise ValueError(f"Unknown backend {name!r}; expected one of {BACKENDS}")
    return _REGISTRY[name]
