#!/usr/bin/env python3
"""Pre-commit and release gate, usable directly from a source checkout."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Keep the standalone gate independent of the training stack and package imports.
sys.path.insert(0, str(ROOT / "meshforge" / "sequence"))
from sanitizer_v11 import Audit, load_denylist


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=ROOT, help="repository, export directory or file"
    )
    parser.add_argument("--deep", action="store_true", help="also audit the index and Git history")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--history", action="store_true", help="run --deep over the full history of HEAD"
    )
    scope.add_argument(
        "--since", help="limit Git commit inspection to commits after this revision"
    )
    parser.add_argument(
        "--extra-denylist",
        type=Path,
        action="append",
        default=[],
        help="external file of literal or re: rules, one per line",
    )
    args = parser.parse_args(argv)
    if args.history:
        if not (args.root / ".git").exists():
            parser.error("--history requires a Git checkout")
        args.deep = True
    if args.since and not args.deep:
        parser.error("--since requires --deep")
    try:
        audit = Audit(rule for path in args.extra_denylist for rule in load_denylist(path))
    except (OSError, UnicodeError, re.error):
        parser.error("cannot load extra denylist")
    violations = audit.scan(args.root, deep=args.deep, since=args.since)
    if args.deep:
        print(f"Inspected {audit.files} files and {audit.commits} commits.")
    if violations:
        print("SANITIZE CHECK FAILED — forbidden or unverified content:", file=sys.stderr)
        for violation in violations:
            print("  " + violation, file=sys.stderr)
        return 1
    print("SANITIZE CHECK PASSED (0 leaks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
