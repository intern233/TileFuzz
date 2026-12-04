"""Block-uniform GPU Tile-EMI metamorphic AST lifter (TileLang, Triton, cuTile).

Implements Equivalence-Modulo-Inputs (EMI) transformations tailored to GPU tile
compilers: every injected predicate is block-uniform (derived from program_id/bid/bx
via the runtime-opaque invariant `(pid * pid + 1) > 0`), preventing constant folding
while remaining 100% warp- and block-uniform so barriers, cp.async, TMA, and MMA
inside transformed regions stay deadlock-free and bit-for-bit semantically identical.

Modes (cfg_emi):
  - 'none'        : unchanged
  - 'opaque_if'   : wrap kernel compute body in an opaque always-taken `if`
  - 'dead_else'   : inject an SSA-phi / dead-else branch (tl.where / ct.zeros / T.clear)
  - 'opaque_loop' : wrap compute body in a runtime-opaque 1-trip loop
  - 'if_and_loop' : combine dead_else + opaque_loop
  - 'switch_cfg'  : block-uniform 3-way CFG diamond via `(pid * pid + 1) % 3` in {1, 2} (never 0),
                    stressing SimplifyCFG switch formation, struct-PHI splitting, and CFG layout merging
"""
import ast

EMI_MODES = ("none", "opaque_if", "dead_else", "opaque_loop", "if_and_loop", "switch_cfg")

_TL_DECL_CALLS = frozenset((
    "alloc_fragment",
    "alloc_shared",
    "alloc_local",
    "alloc_var",
    "alloc_barrier",
    "alloc_tmem",
    "annotate_layout",
    "annotate_padding",
    "use_swizzle",
    "set_max_nreg",
    "disable_warp_group_reg_alloc",
    "no_set_max_nreg",
))


def _indent_lines(lines: list, spaces: int) -> list:
    pad = " " * spaces
    return [(pad + ln) if ln.strip() else ln for ln in lines]


def _decorator_matches(dec, module: str, attr: str) -> bool:
    node = dec.func if isinstance(dec, ast.Call) else dec
    return (
        isinstance(node, ast.Attribute)
        and node.attr == attr
        and isinstance(node.value, ast.Name)
        and node.value.id == module
    )


def _launched_kernels(tree: ast.AST, backend: str) -> list:
    mod, attr = ("triton", "jit") if backend == "triton" else ("ct", "kernel")
    kernels = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and any(_decorator_matches(d, mod, attr) for d in node.decorator_list)
    ]
    if backend == "triton":
        used = {
            inner.id
            for node in kernels
            for inner in ast.walk(node)
            if isinstance(inner, ast.Name) and inner.id != node.name
        }
        kernels = [n for n in kernels if n.name not in used]
    return kernels


def _has_return(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Return) for n in ast.walk(node))


def _is_load_assign(stmt: ast.stmt, module: str):
    """If `stmt` is `name = <module>.load(...)`, return `name`, else None."""
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Attribute)
        and isinstance(stmt.value.func.value, ast.Name)
        and stmt.value.func.value.id == module
        and stmt.value.func.attr == "load"
    ):
        return stmt.targets[0].id
    return None


def _rewrite_triton_or_cutile(code: str, mode: str, backend: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    kernels = _launched_kernels(tree, backend)
    if not kernels:
        return code

    lines = code.splitlines()
    mod = "tl" if backend == "triton" else "ct"
    bid_expr = "tl.program_id(0)" if backend == "triton" else "ct.bid(0)"

    # Apply edits bottom-to-top so earlier line indices remain valid.
    for fn in sorted(kernels, key=lambda n: n.lineno, reverse=True):
        if not fn.body:
            continue
        start_idx = fn.body[0].lineno - 1
        end_idx = fn.body[-1].end_lineno  # exclusive
        if start_idx < fn.lineno or end_idx is None:
            continue
        col = fn.body[0].col_offset
        pad = " " * col
        body_lines = lines[start_idx:end_idx]

        # Avoid wrapping kernels that already contain EMI markers.
        if any("_emi_" in ln for ln in body_lines):
            continue

        # Build dead-else or multi-branch switch-CFG injection inside body_lines.
        want_switch = mode == "switch_cfg"
        want_dead = mode in ("dead_else", "if_and_loop")
        want_if = mode == "opaque_if"
        want_loop = mode in ("opaque_loop", "if_and_loop") and not _has_return(fn)

        if want_switch:
            load_stmt = next((s for s in fn.body if _is_load_assign(s, mod)), None)
            if load_stmt is not None and load_stmt.end_lineno is not None:
                var = _is_load_assign(load_stmt, mod)
                rel = load_stmt.end_lineno - start_idx
                if backend == "triton":
                    b2 = f"{pad}    {var} = tl.where(_emi_k > 0, {var}, {var})"
                    b0 = f"{pad}    {var} = tl.where(_emi_k == 0, {var}, {var})"
                else:
                    b2 = f"{pad}    {var} = {var}"
                    b0 = f"{pad}    {var} = ct.zeros({var}.shape, dtype={var}.dtype)"
                ladder = [
                    f"{pad}if _emi_k == 1:",
                    f"{pad}    {var} = {var}",
                    f"{pad}elif _emi_k == 2:",
                    b2,
                    f"{pad}else:",
                    b0,
                ]
                body_lines = body_lines[:rel] + ladder + body_lines[rel:]
            else:
                body_lines = [f"{pad}if _emi_k != 0:"] + _indent_lines(body_lines, 4)

        if want_dead:
            load_stmt = next((s for s in fn.body if _is_load_assign(s, mod)), None)
            if load_stmt is not None and load_stmt.end_lineno is not None:
                var = _is_load_assign(load_stmt, mod)
                rel = load_stmt.end_lineno - start_idx
                if backend == "triton":
                    else_stmt = f"{pad}    {var} = tl.where(_emi_c, {var}, {var})"
                else:
                    else_stmt = f"{pad}    {var} = ct.zeros({var}.shape, dtype={var}.dtype)"
                diamond = [
                    f"{pad}if _emi_c:",
                    f"{pad}    {var} = {var}",
                    f"{pad}else:",
                    else_stmt,
                ]
                body_lines = body_lines[:rel] + diamond + body_lines[rel:]
            else:
                want_if = True

        if want_loop:
            if backend == "triton":
                loop_hdr = [f"{pad}_emi_n = tl.where(_emi_c, 1, 0)", f"{pad}for _emi_i in range(0, _emi_n):"]
            else:
                loop_hdr = [f"{pad}_emi_n = 1 if _emi_c else 0", f"{pad}for _emi_i in range(_emi_n):"]
            body_lines = loop_hdr + _indent_lines(body_lines, 4)

        if want_if:
            body_lines = [f"{pad}if _emi_c:"] + _indent_lines(body_lines, 4)

        if want_switch:
            prelude = [
                f"{pad}_emi_bid = {bid_expr}",
                f"{pad}_emi_k = (_emi_bid * _emi_bid + 1) % 3",
            ]
        else:
            prelude = [
                f"{pad}_emi_bid = {bid_expr}",
                f"{pad}_emi_c = (_emi_bid * _emi_bid + 1) > 0",
            ]
        lines[start_idx:end_idx] = prelude + body_lines

    return "\n".join(lines) + ("\n" if code.endswith("\n") else "")


def _tl_kernel_with_nodes(tree: ast.AST) -> list:
    """Find all `with T.Kernel(...) as <var>:` blocks inside @T.prim_func."""
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.With) or not node.items:
            continue
        item = node.items[0]
        call = item.context_expr
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "T"
            and call.func.attr == "Kernel"
        ):
            opt = item.optional_vars
            bid = None
            if isinstance(opt, ast.Name) and opt.id != "_":
                bid = opt.id
            elif isinstance(opt, (ast.Tuple, ast.List)) and opt.elts and isinstance(opt.elts[0], ast.Name):
                if opt.elts[0].id != "_":
                    bid = opt.elts[0].id
            if bid:
                out.append((node, bid))
    return out


def _is_tl_decl(stmt: ast.stmt):
    """True if stmt is a leading TileLang buffer allocation/annotation/swizzle statement."""
    call = None
    if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
        call = stmt.value
    elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        call = stmt.value
    if (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "T"
        and call.func.attr in _TL_DECL_CALLS
    ):
        return True
    # Also treat simple scalar constant bindings (e.g., `c = 0`) before allocations as decls.
    return False


def _first_tl_clearable_buf(stmts: list):
    """Return name of first `T.alloc_fragment` or `T.alloc_shared` buffer in `stmts`, or None."""
    for stmt in stmts:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Attribute)
            and isinstance(stmt.value.func.value, ast.Name)
            and stmt.value.func.value.id == "T"
            and stmt.value.func.attr in ("alloc_fragment", "alloc_shared")
        ):
            return stmt.targets[0].id
    return None


def _has_tl_ws_or_return(stmts: list) -> bool:
    for stmt in stmts:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Return):
                return True
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "T"
                and node.attr in ("ws", "WarpSpecialized")
            ):
                return True
    return False


def _rewrite_tilelang(code: str, mode: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    blocks = _tl_kernel_with_nodes(tree)
    if not blocks:
        return code

    lines = code.splitlines()
    for with_node, bid in sorted(blocks, key=lambda pair: pair[0].lineno, reverse=True):
        body = with_node.body
        if not body:
            continue
        # Keep leading allocations / layout annotations outside control flow.
        split = 0
        while split < len(body) and _is_tl_decl(body[split]):
            split += 1
        if split >= len(body):
            continue
        tail = body[split:]
        start_idx = tail[0].lineno - 1
        end_idx = tail[-1].end_lineno
        if end_idx is None:
            continue
        col = tail[0].col_offset
        pad = " " * col
        tail_lines = lines[start_idx:end_idx]
        if any("_emi_" in ln for ln in tail_lines):
            continue

        cond = f"(({bid} * {bid}) + 1) > 0"
        clearable = _first_tl_clearable_buf(body[:split])
        want_switch = mode == "switch_cfg"
        want_loop = mode in ("opaque_loop", "if_and_loop") and not _has_tl_ws_or_return(tail)
        want_dead = mode in ("dead_else", "if_and_loop")
        want_if = mode in ("opaque_if", "dead_else", "if_and_loop")

        transformed = list(tail_lines)
        if want_switch:
            # ((bid * bid) + 1) % 3 is always 1 or 2 (never 0) -> nested CFG branch without duplicating body.
            k_expr = f"((({bid} * {bid}) + 1) % 3)"
            wrapped = [f"{pad}if {k_expr} > 0:"] + _indent_lines(transformed, 4)
            if clearable:
                wrapped += [f"{pad}elif {k_expr} == 0:", f"{pad}    T.clear({clearable})"]
            transformed = wrapped
        if want_loop:
            transformed = [f"{pad}for _emi_i in T.serial(T.if_then_else({cond}, 1, 0)):"] + _indent_lines(
                transformed, 4
            )
        if want_if:
            wrapped = [f"{pad}if {cond}:"] + _indent_lines(transformed, 4)
            if want_dead and clearable:
                wrapped += [f"{pad}else:", f"{pad}    T.clear({clearable})"]
            transformed = wrapped

        lines[start_idx:end_idx] = transformed

    return "\n".join(lines) + ("\n" if code.endswith("\n") else "")


def emi_rewrite(code: str, mode: str, backend: str) -> str:
    """Apply semantics-preserving GPU Tile-EMI rewrite for `mode` and `backend`."""
    if not mode or mode == "none":
        return code
    if mode not in EMI_MODES:
        raise ValueError(f"Unknown cfg_emi mode: {mode!r}")
    if backend == "tilelang":
        return _rewrite_tilelang(code, mode)
    if backend in ("triton", "cutile"):
        return _rewrite_triton_or_cutile(code, mode, backend)
    return code
