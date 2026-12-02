"""AST-only inspection of installed DSL packages (without importing them).

Importing TileLang or Triton initializes native CUDA libraries; the fuzzer
controller only needs declared pass keys, function parameter names, and
whether legacy Triton block pointers are still present.
"""
import ast
import functools
import importlib.util
import re
from pathlib import Path


@functools.lru_cache(maxsize=None)
def declared_pass_keys():
    """PassConfigKey strings declared by the installed TileLang, or None."""
    spec = importlib.util.find_spec("tilelang")
    if spec is None or not spec.submodule_search_locations:
        return None
    path = Path(next(iter(spec.submodule_search_locations))) / "transform" / "pass_config.py"
    try:
        return frozenset(re.findall(r'^\s+[A-Z][A-Z0-9_]*\s*=\s*"([^"]+)"', path.read_text(), re.MULTILINE))
    except OSError:
        return None


@functools.lru_cache(maxsize=None)
def declared_parameters(module: str, function: str):
    """Parameter names of a top-level function in installed TileLang, or None."""
    spec = importlib.util.find_spec("tilelang")
    if spec is None or not spec.submodule_search_locations:
        return None
    path = Path(next(iter(spec.submodule_search_locations))).joinpath(*module.split(".")).with_suffix(".py")
    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError):
        return None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == function:
            args = node.args
            return frozenset(a.arg for a in args.posonlyargs + args.args + args.kwonlyargs)
    return None


@functools.lru_cache(maxsize=None)
def triton_block_pointers_available() -> bool:
    """True unless installed Triton removed make_block_ptr (Triton 3.9+ raises NotImplementedError)."""
    spec = importlib.util.find_spec("triton")
    if spec is None or not spec.submodule_search_locations:
        return True
    path = Path(next(iter(spec.submodule_search_locations))) / "language" / "core.py"
    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError):
        return True
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "make_block_ptr":
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                body = body[1:]
            return not body or not isinstance(body[0], ast.Raise)
    return False
