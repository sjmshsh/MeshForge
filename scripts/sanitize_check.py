#!/usr/bin/env python3
"""Pre-commit / CI sanitization gate: blocks any internal IPs, proxy domains, or private paths."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

FORBIDDEN_PATTERNS = [
    (r"\b172\.(1[6-9]|2[0-9]|3[01])\.\d{1,3}\.\d{1,3}\b", "Private RFC1918 172.16-31.x.x IP"),
    (r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", "Private RFC1918 10.x.x.x IP"),
    (r"nioint\.com|nevint\.com|nio\.feishu\.cn", "Internal corporate domain"),
    (r"/cfsprod/|/data-algorithm|/perception-hl|/device-engineering", "Internal cluster mount path"),
    (r"xinyang\.li3", "Personal internal username"),
    (r"tke-hl-pro5000|tke-pro5000|ad-hl-proxy|nts-proxy", "Internal proxy hostname"),
]

SKIP_FILES = {"scripts/sanitize_check.py"}
TEXT_EXTS = {
    ".py", ".md", ".yaml", ".yml", ".toml", ".json", ".sh", ".txt", ".cfg", ".ini", ".env",
}


def iter_files(root: Path) -> list[Path]:
    try:
        out = subprocess.check_output(["git", "ls-files"], cwd=root, text=True)
        tracked = [root / line for line in out.splitlines() if line.strip()]
        untracked = subprocess.check_output(
            ["git", "ls-files", "--others", "--exclude-standard"], cwd=root, text=True
        )
        all_files = tracked + [root / line for line in untracked.splitlines() if line.strip()]
        return [p for p in all_files if p.is_file()]
    except (subprocess.SubprocessError, OSError):
        return [p for p in root.rglob("*") if p.is_file() and ".git" not in p.parts]


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    violations: list[str] = []
    for path in iter_files(root):
        rel = path.relative_to(root).as_posix()
        if rel in SKIP_FILES:
            continue
        if path.suffix.lower() not in TEXT_EXTS and path.name not in {"Makefile", "Dockerfile"}:
            continue
        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for lineno, line in enumerate(content.splitlines(), start=1):
            for pat, reason in FORBIDDEN_PATTERNS:
                if re.search(pat, line, flags=re.IGNORECASE):
                    violations.append(f"{rel}:{lineno}: [{reason}] -> {line.strip()[:120]}")

    if violations:
        print("SANITIZE CHECK FAILED — forbidden internal strings detected:", file=sys.stderr)
        for v in violations:
            print("  " + v, file=sys.stderr)
        return 1
    print("SANITIZE CHECK PASSED (0 leaks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
