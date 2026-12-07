"""Lightweight static validator for LaTeX manuscripts and BibTeX bibliographies.

Checks:
1. Balanced curly braces ``{`` and ``}`` outside verbatim/comments/escaped braces.
2. Matching ``\\begin{env}`` / ``\\end{env}`` nesting.
3. Every ``\\cite{...}`` / ``\\citep{...}`` / ``\\citet{...}`` key exists in ``references.bib``.
4. Every ``\\ref{...}`` / ``\\eqref{...}`` target has a matching ``\\label{...}``.
5. Every ``\\includegraphics{...}`` file exists relative to ``paper/`` (allowing omitted ``.pdf``/``.png`` extensions).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys


def _strip_latex_comments(text: str) -> str:
    lines: list[str] = []
    for line in text.splitlines():
        out: list[str] = []
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "\\" and i + 1 < len(line):
                out.append(ch)
                out.append(line[i + 1])
                i += 2
                continue
            if ch == "%":
                break
            out.append(ch)
            i += 1
        lines.append("".join(out))
    return "\n".join(lines)


def _check_balanced_braces(text: str) -> list[str]:
    errors: list[str] = []
    depth = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                errors.append(f"Unmatched closing brace '}}' near offset {i}")
                return errors
        i += 1
    if depth != 0:
        errors.append(f"Unclosed opening braces remaining at EOF: depth={depth}")
    return errors


def _check_environments(text: str) -> list[str]:
    errors: list[str] = []
    stack: list[str] = []
    for m in re.finditer(r"\\(begin|end)\{([A-Za-z0-9_*]+)\}", text):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            if not stack:
                errors.append(f"Unexpected \\end{{{env}}} with empty environment stack")
                return errors
            top = stack.pop()
            if top != env:
                errors.append(f"Mismatched environment: opened '{top}', closed '{env}'")
                return errors
    if stack:
        errors.append(f"Unclosed LaTeX environments: {stack}")
    return errors


def _parse_bib_keys(bib_text: str) -> set[str]:
    return set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_text))


def validate_manuscript(tex_path: str | Path, bib_path: str | Path | None = None) -> list[str]:
    """Return list of human-readable LaTeX / BibTeX errors (empty when valid)."""
    tex_file = Path(tex_path)
    if not tex_file.is_file():
        return [f"Missing TeX file: {tex_file}"]

    raw_tex = tex_file.read_text(encoding="utf-8")
    clean_tex = _strip_latex_comments(raw_tex)

    errors: list[str] = []
    errors.extend(_check_balanced_braces(clean_tex))
    errors.extend(_check_environments(clean_tex))

    in_align_env = False
    for lineno, line in enumerate(clean_tex.splitlines(), 1):
        if re.search(r"\\begin\{(?:tabular|array|align\*?|aligned|cases|matrix|pmatrix|bmatrix)\}", line):
            in_align_env = True
        if not in_align_env and re.search(r"(?<!\\)&", line):
            errors.append(f"Unescaped '&' outside tabular/align environment at line {lineno}")
        if re.search(r"\\end\{(?:tabular|array|align\*?|aligned|cases|matrix|pmatrix|bmatrix)\}", line):
            in_align_env = False

    labels = set(re.findall(r"\\label\{([^}]+)\}", clean_tex))
    refs = re.findall(r"\\(?:eq)?ref\{([^}]+)\}", clean_tex)
    for ref_key in refs:
        if ref_key not in labels:
            errors.append(f"Undefined \\ref target: {ref_key}")

    resolved_bib = Path(bib_path) if bib_path is not None else (tex_file.parent / "references.bib")
    if not resolved_bib.is_file():
        errors.append(f"Missing BibTeX file: {resolved_bib}")
    else:
        bib_keys = _parse_bib_keys(resolved_bib.read_text(encoding="utf-8"))
        for cite_group in re.findall(r"\\cite[pt]?\{([^}]+)\}", clean_tex):
            for key in cite_group.split(","):
                k = key.strip()
                if k and k not in bib_keys:
                    errors.append(f"Missing BibTeX entry for \\cite{{{k}}}")

    for fig_raw in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean_tex):
        fig_rel = fig_raw.strip()
        cand = tex_file.parent / fig_rel
        found = cand.is_file() or any((tex_file.parent / f"{fig_rel}{ext}").is_file() for ext in (".pdf", ".png", ".jpg"))
        if not found:
            errors.append(f"Missing \\includegraphics asset: {fig_rel} (searched from {tex_file.parent})")

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate LaTeX manuscript & references.bib.")
    parser.add_argument("--tex", type=Path, default=Path("paper/main.tex"))
    parser.add_argument("--bib", type=Path, default=Path("paper/references.bib"))
    args = parser.parse_args(argv)

    errs = validate_manuscript(args.tex, args.bib)
    if errs:
        for err in errs:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"OK: {args.tex} and {args.bib} validated with 0 errors.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
