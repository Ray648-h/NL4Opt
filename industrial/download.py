"""Download MIPLIB-NL into ``industrial/miplib_nl/``.

Tries the upstream GitHub URL first, then a China-accessible mirror, and
skips if the directory already exists (idempotent).

Usage::

    python download.py [target_dir]

Default target is ``./miplib_nl`` (relative to this script's directory).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/optsuite/MIPLIB-NL.git"
MIRRORS = (
    "https://gh-proxy.com/https://github.com/optsuite/MIPLIB-NL.git",
    "https://gitclone.com/github.com/optsuite/MIPLIB-NL.git",
)


def _clone(url: str, target: Path) -> bool:
    print(f"Cloning {url} -> {target}")
    proc = subprocess.run(
        ["git", "clone", "--depth", "1", url, str(target)],
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0:
        return True
    print(f"  failed: {proc.stderr.strip().splitlines()[-1] if proc.stderr else proc.returncode}")
    return False


def main() -> int:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "miplib_nl"
    if (target / "dataset").is_dir():
        print(f"{target} already exists; skipping download.")
        return 0

    for url in (REPO, *MIRRORS):
        if _clone(url, target):
            print(f"Done: {target}")
            return 0
        if target.exists():
            # Remove a partially-cloned directory before the next attempt.
            for p in sorted(target.rglob("*"), reverse=True):
                p.unlink(missing_ok=True)
            target.rmdir()

    print("All clone URLs failed. Download MIPLIB-NL manually and place it at", target)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
