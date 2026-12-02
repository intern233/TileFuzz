"""Markdown REPORT.md renderer for localized slice failures."""
import json

from tilefuzz.program import SliceProgram
from tilefuzz.slices.minimize import core

_BOLD = {"passes": "**passes**", "different failure": "*different failure*"}


def _cell(text, limit=160):
    text = " ".join(str(text).split())
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text.replace("|", "\\|")


def _program_summary(program: SliceProgram) -> str:
    knobs = ", ".join(f"`{k}={v}`" for k, v in sorted(core(program).items()))
    return (
        f"feature slice `{program.slice}` on {program.backend}; "
        f"core knobs away from simplest: {knobs or 'none'}"
    )


def render(result, program: SliceProgram) -> str:
    lines = []
    failure = result.failure or {}
    title = failure.get("bucket") or "failure"
    lines += [f"# {title}: {result.layer}", ""]
    versions = ", ".join(f"{k} {v}" for k, v in result.versions.items() if v)
    rows = [
        ("Backend", f"{result.backend} ({versions})"),
        ("Program", _program_summary(program)),
        ("Target", result.target),
        ("Failure", f"{failure.get('bug_type', '?')} / {failure.get('root_cause', '?')}"),
        (
            "Bucket",
            f"`{failure.get('bucket', '')}`"
            + (
                f" (reduced program: `{failure['reduced_bucket']}`)"
                if failure.get("reduced_bucket") and failure.get("reduced_bucket") != failure.get("bucket")
                else ""
            ),
        ),
        ("Location", failure.get("location", "") or "-"),
        ("Responsible layer", f"**{result.layer}** ({result.confidence} confidence)"),
    ]
    lines += ["| | |", "|---|---|"] + [f"| {k} | {_cell(v, 400)} |" for k, v in rows] + [""]
    if not result.reproduced:
        lines += ["The failure did not reproduce: the program passed when re-run.", ""]
    lines += ["## Why", ""] + [f"- {reason}" for reason in result.reasons] + [""]
    if failure.get("key"):
        lines += [
            "## Failure",
            "",
            f"Key: `{failure['key']}`",
            "",
            "```text",
            failure.get("reduced_message") or failure.get("message", ""),
            "```",
            "",
        ]
    if result.reduced:
        r = result.reduced
        lines += ["## Reduction", "", f"{r.get('method', '')}: {r.get('tests', 0)} tests."]
        if r.get("discarded"):
            lines.append("The reduced program failed differently and was discarded; probes use the original.")
        if "core_before" in r:
            lines.append(
                f"Core knobs before: `{json.dumps(r['core_before'])}`; after: `{json.dumps(r['core_after'])}`."
            )
        lines.append("")
    if result.outcomes:
        lines += [
            "## Probes",
            "",
            "Each probe re-runs the (reduced) program with one compilation layer changed. "
            "*passes* implicates that layer; *same failure* exonerates it.",
            "",
            "| Probe | Layer changed | Settings | Outcome | Detail |",
            "|---|---|---|---|---|",
        ]
        for o in result.outcomes:
            detail = o.bucket if o.status in ("different failure", "rejected") else ""
            if o.status == "rejected" and o.message:
                detail = o.message.splitlines()[-1]
            lines.append(
                f"| `{o.probe}` | {_cell(o.layer)} | {_cell(o.changes, 120)} | "
                f"{_BOLD.get(o.status, o.status)} | {_cell(detail)} |"
            )
        lines.append("")
    if result.twins:
        lines += [
            "## Cross-DSL twins",
            "",
            "The same semantic plan emitted in other DSLs and checked against the exact reference.",
            "",
            "| DSL | Outcome | Knobs changed by legalization | Detail |",
            "|---|---|---|---|",
        ]
        for t in result.twins:
            detail = t.bucket or (t.message.splitlines()[-1] if t.message else "")
            lines.append(
                f"| {t.probe} | {_BOLD.get(t.status, t.status)} | {_cell(t.changes, 160)} | {_cell(detail)} |"
            )
        lines.append("")
    if getattr(result, "differences", None):
        lines += [
            "## DSLs without a twin",
            "",
            "Their legalized program computes a different semantic plan; first differing harness lines:",
            "",
        ]
        for backend, (mine, other) in result.differences.items():
            lines += [f"- {backend}:", "  ```text", f"  {mine[:800]}", f"  {other[:800]}", "  ```"]
        lines.append("")
    lines += ["## Reproduce", "", "```bash", "python repro.py    # the (reduced) failing harness"]
    for o in result.outcomes:
        if o.probe in ("rerun", "dump"):
            continue
        env = " ".join(
            part.strip()
            for part in o.changes.split(", ")
            if "=" in part and not part.strip().startswith(("tl.", "cuda."))
        )
        script = f"probes/{o.probe}.py" if any(c.startswith("tl.") for c in o.changes.split(", ")) else "repro.py"
        prefix = f"{env} " if env and script == "repro.py" else ""
        lines.append(f"{prefix}python {script}    # {o.probe}: {o.status}")
    for t in result.twins:
        lines.append(f"python twins/{t.probe}.py    # {t.probe} twin: {t.status}")
    lines += ["```", ""]
    dumps = [a for o in result.outcomes if o.probe == "dump" for a in o.artifacts]
    if dumps:
        lines += ["## Artifacts", "", f"{len(dumps)} files from the dump probe (first 60):", ""]
        lines += [f"- `{a}`" for a in dumps[:60]] + [""]
    lines += [
        "Files: `repro.py`, `original.py`, `program.json`, `original.json`, `localize.json`, `probes/`, `twins/`.",
        "",
    ]
    return "\n".join(lines)
