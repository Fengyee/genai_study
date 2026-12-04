#!/usr/bin/env python3
"""Conservatively repair common GitHub Markdown math formatting issues.

The default mode prints a unified diff without changing files. Pass --write to
apply only the transformations documented below. Ambiguous Markdown contexts
and mathematical meaning are not inferred; run check_docs.py afterward and
review the diff before committing.
"""
from __future__ import annotations

import argparse
import difflib
from pathlib import Path
import re
import sys

import check_docs

INLINE_MATH = re.compile(r"(?<!\\)\$`([^`\n]+)`\$(?!\$)")
LEGACY_MATH = re.compile(
    r"(?<!\\)\$(?!\$)((?:\\.|[^$\\\n])*)(?<!\\)\$(?!\$)"
)
OPERATORNAME = re.compile(r"(?<!\\)\\operatorname\{([A-Za-z]+)\}")
PROTECTED = re.compile(
    r"<!--[\s\S]*?(?:-->|\Z)"
    r"|(?<!`)(?P<ticks>`+)(?!`)[\s\S]*?(?<!`)(?P=ticks)(?!`)"
    r"|</?[A-Za-z][A-Za-z0-9:-]*(?=[\s/>])(?:[^>\"']|\"[^\"]*\"|'[^']*')*>"
    r"|\\."
    r"|(?<!\\)\$\$(?!\$)[\s\S]*?(?<!\\)\$\$(?!\$)"
    r"|(?<!\\)\$`[^`\n]+`\$(?!\$)"
    r"|(?<!\\)\$(?!\$)(?:\\.|[^$\\\n])*(?<!\\)\$(?!\$)",
    re.MULTILINE,
)
FENCE = re.compile(r"^ {0,3}(?P<marker>`{3,}|~{3,})(?P<info>[^\n]*)(?:\n|$)")


def _looks_like_math(payload: str) -> bool:
    """Avoid rewriting likely currency or prose that happens to use dollars."""
    if re.search(r"\\[A-Za-z]+|[_^=<>≤≥≠≈±×÷∈∉∝]", payload):
        return True
    compact = payload.strip()
    return bool(
        re.fullmatch(r"[A-Za-z]", compact)
        or re.fullmatch(r"[A-Za-z]\([A-Za-z0-9_,{}\\]+\)", compact)
    )


def _repair_payload(payload: str, *, display: bool, table: bool) -> str:
    payload = OPERATORNAME.sub(
        lambda match: rf"\mathop{{\mathrm{{{match.group(1)}}}}}\nolimits",
        payload,
    )
    if table and payload.count(r"\|") >= 2:
        payload = payload.replace(r"\|", r"\Vert")
    if display:
        payload = re.sub(r"(?<!\\)<", lambda _: r"\lt ", payload)
    return payload


def _repair_prose(text: str) -> str:
    """Rewrite inline math while preserving code, comments, tags and escapes."""
    output: list[str] = []
    position = 0
    for match in PROTECTED.finditer(text):
        output.append(text[position:match.start()])
        token = match.group()
        line_start = text.rfind("\n", 0, match.start()) + 1
        is_table = text[line_start:match.start()].lstrip().startswith("|")
        canonical = INLINE_MATH.fullmatch(token)
        if canonical:
            payload = _repair_payload(canonical.group(1), display=False, table=is_table)
            output.append(f"$`{payload}`$")
        else:
            legacy = LEGACY_MATH.fullmatch(token)
            if legacy and _looks_like_math(legacy.group(1)):
                payload = _repair_payload(legacy.group(1), display=False, table=is_table)
                output.append(f"$`{payload}`$")
            else:
                output.append(token)
        position = match.end()
    output.append(text[position:])
    return "".join(output)


def _repair_display(body: str) -> str:
    body = _repair_payload(body, display=True, table=False)
    lines = body.splitlines(keepends=True)
    result: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        content = line.rstrip("\r\n")
        if (content.rstrip().endswith("\\\\") and index + 1 < len(lines)
                and lines[index + 1].strip()):
            ending = "\r\n" if line.endswith("\r\n") else "\n" if line.endswith("\n") else ""
            next_line = lines[index + 1]
            result.append(content.rstrip() + " " + next_line.lstrip())
            index += 2
            continue
        result.append(line)
        index += 1
    return "".join(result)


def repair_text(text: str) -> str:
    """Apply deterministic formatting fixes without changing non-math regions."""
    output: list[str] = []
    plain: list[str] = []

    def flush_plain() -> None:
        if plain:
            output.append(_repair_prose("".join(plain)))
            plain.clear()

    lines = text.splitlines(keepends=True)
    index = 0
    while index < len(lines):
        opening = FENCE.match(lines[index])
        if not opening:
            plain.append(lines[index])
            index += 1
            continue

        flush_plain()
        marker = opening.group("marker")
        info = opening.group("info").strip().split()
        closing_pattern = re.compile(
            rf"^ {{0,3}}{re.escape(marker[0])}{{{len(marker)},}}[ \t]*(?:\r?\n|$)"
        )
        closing = index + 1
        while closing < len(lines) and not closing_pattern.match(lines[closing]):
            closing += 1
        output.append(lines[index])
        body = "".join(lines[index + 1:closing])
        if info and info[0] == "math":
            output.append(_repair_display(body))
        else:
            output.append(body)
        if closing < len(lines):
            output.append(lines[closing])
            index = closing + 1
        else:
            index = len(lines)

    flush_plain()
    return "".join(output)


def markdown_files(root: Path):
    return sorted(
        path for path in root.rglob("*.md")
        if not any(part in check_docs.EXCLUDED for part in path.relative_to(root).parts)
        and path.resolve().is_relative_to(root)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--write", action="store_true",
        help="apply the safe transformations (default: print a dry-run diff)",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    changed = 0

    for path in markdown_files(root):
        original = path.read_bytes().decode("utf-8")
        repaired = repair_text(original)
        if repaired == original:
            continue
        changed += 1
        relative = path.relative_to(root)
        if args.write:
            path.write_bytes(repaired.encode("utf-8"))
            print(f"updated {relative}")
        else:
            diff = difflib.unified_diff(
                original.splitlines(keepends=True),
                repaired.splitlines(keepends=True),
                fromfile=str(relative),
                tofile=str(relative),
            )
            sys.stdout.writelines(diff)

    print(f"{'Updated' if args.write else 'Would update'} {changed} Markdown file(s).")
    remaining = []
    for path in markdown_files(root):
        text = path.read_bytes().decode("utf-8")
        if not args.write:
            text = repair_text(text)
        remaining.extend(
            f"{path.relative_to(root)}:{line}: {message}"
            for line, message in check_docs.math_format_issues(text)
        )
    if remaining:
        print("Manual review or unsupported format issues remain:", file=sys.stderr)
        print("\n".join(remaining), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
