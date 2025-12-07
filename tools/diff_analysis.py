"""Lightweight diff counter for two files or directories."""
from __future__ import annotations

import argparse
import difflib
from pathlib import Path
from typing import Dict, List


def collect(path: Path) -> Dict[str, Path]:
    if path.is_file():
        return {path.name: path}
    files: Dict[str, Path] = {}
    for p in path.rglob("*"):
        if p.is_file():
            files[str(p.relative_to(path))] = p
    return files


def read_lines(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        return f.readlines()


def diff_counts(a_lines: List[str], b_lines: List[str]) -> tuple[int, int]:
    added = removed = 0
    for line in difflib.ndiff(a_lines, b_lines):
        if line.startswith("+ "):
            added += 1
        elif line.startswith("- "):
            removed += 1
    return added, removed


def complexity_score(lines: List[str]) -> int:
    """Approximate cyclomatic complexity by counting branch keywords."""
    keywords = ("if", "elif", "for", "while", "and", "or", "case", "except")
    score = 1  # baseline path
    for line in lines:
        stripped = line.strip()
        for kw in keywords:
            if stripped.startswith(f"{kw} "):
                score += 1
    return score


def main() -> None:
    parser = argparse.ArgumentParser(description="Count diff additions/removals between two paths")
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument(
        "--with-complexity",
        action="store_true",
        help="Also report approximate cyclomatic complexity for each side",
    )
    args = parser.parse_args()

    files_a = collect(args.a)
    files_b = collect(args.b)
    keys = set(files_a) | set(files_b)

    total_added = total_removed = 0
    total_complexity_a = total_complexity_b = 0
    changed_files = 0
    for key in sorted(keys):
        if key in files_a and key in files_b:
            a_lines = read_lines(files_a[key])
            b_lines = read_lines(files_b[key])
            added, removed = diff_counts(a_lines, b_lines)
            total_complexity_a += complexity_score(a_lines)
            total_complexity_b += complexity_score(b_lines)
            changed_files += int(added > 0 or removed > 0)
        elif key in files_a:
            a_lines = read_lines(files_a[key])
            added, removed = 0, len(a_lines)
            total_complexity_a += complexity_score(a_lines)
            changed_files += 1
        else:
            b_lines = read_lines(files_b[key])
            added, removed = len(b_lines), 0
            total_complexity_b += complexity_score(b_lines)
            changed_files += 1
        total_added += added
        total_removed += removed

    print(f"added={total_added} removed={total_removed} changed_files={changed_files}")
    if args.with_complexity:
        print(f"complexity_a={total_complexity_a} complexity_b={total_complexity_b}")


if __name__ == "__main__":
    main()
