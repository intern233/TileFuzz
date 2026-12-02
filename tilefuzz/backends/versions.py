"""Record installed DSL versions and source git commits in campaign summaries."""
import importlib
import importlib.metadata
import importlib.util
import os
import subprocess
import sys

DISTRIBUTIONS = ("tilelang", "triton", "cuda-tile", "torch")
MODULES = {"tilelang": "tilelang", "triton": "triton", "cuda-tile": "cuda.tile", "torch": "torch"}


def installed(name: str):
    """Installed version of a distribution, or None when absent."""
    try:
        return importlib.metadata.version(name)
    except Exception:
        pass
    try:
        return getattr(importlib.import_module(MODULES.get(name, name)), "__version__", None)
    except Exception:
        return None


def source_commit(name: str):
    """Git HEAD commit when a package is imported from a source checkout, else None."""
    try:
        spec = importlib.util.find_spec(MODULES.get(name, name))
    except Exception:
        return None
    origin = getattr(spec, "origin", None) if spec else None
    if not origin:
        locs = list(getattr(spec, "submodule_search_locations", None) or []) if spec else []
        origin = locs[0] if locs else None
    if not origin:
        return None
    path = os.path.dirname(os.path.abspath(origin))
    while path and path != os.path.dirname(path):
        if os.path.exists(os.path.join(path, ".git")):
            try:
                out = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=15)
                return out.stdout.strip() or None
            except Exception:
                return None
        if os.path.basename(path) in ("site-packages", "dist-packages"):
            return None
        path = os.path.dirname(path)
    return None


def environment() -> dict:
    """Environment snapshot written to summary.json."""
    record = {name: installed(name) for name in DISTRIBUTIONS}
    record["python"] = "%d.%d.%d" % sys.version_info[:3]
    record["commits"] = {name: source_commit(name) for name in ("tilelang", "triton", "cuda-tile")}
    return record


def describe() -> str:
    env = environment()
    return ", ".join(f"{name}={env[name] or 'absent'}" for name in DISTRIBUTIONS)
