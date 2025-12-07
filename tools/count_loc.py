"""Count non-empty lines of code for given paths."""
from __future__ import annotations

import argparse
import os
from pathlib import Path


def count_file(path: Path) -> int:
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            return sum(1 for line in f if line.strip())
    except IsADirectoryError:
        return 0


def iter_files(target: Path):
    if target.is_file():
        yield target
    elif target.is_dir():
        for root, _, files in os.walk(target):
            for file in files:
                yield Path(root) / file


def main() -> None:
    parser = argparse.ArgumentParser(description="Count non-empty LOC")
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--per-file", action="store_true", help="Print per-file LOC instead of only total")
    args = parser.parse_args()

    total = 0
    for path in args.paths:
        for file in iter_files(path):
            loc = count_file(file)
            total += loc
            if args.per_file:
                print(f"{file}: {loc}")
    print(f"total_loc={total}")


if __name__ == "__main__":
    main()
