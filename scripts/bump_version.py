#!/usr/bin/env python3
"""Bump the version in pyproject.toml and __init__.py: bump_version.py [major|minor|patch]."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PARTS = ("major", "minor", "patch")
FILES = {
    ROOT / "pyproject.toml": re.compile(r'^(version = ")([^"]+)(")', re.M),
    ROOT / "__init__.py": re.compile(r'^(__version__ = ")([^"]+)(")', re.M),
}

part = sys.argv[1] if len(sys.argv) > 1 else "patch"
if part not in PARTS:
    sys.exit(f"PART must be one of {', '.join(PARTS)}, not {part!r}")

found = {f: rx.search(f.read_text()) for f, rx in FILES.items()}
versions = {m.group(2) for m in found.values() if m}
if len(versions) != 1 or not all(found.values()):
    sys.exit("version missing or mismatched: "
             + ", ".join(f"{f.name}={m and m.group(2)}" for f, m in found.items()))

old = versions.pop()
nums = [int(n) for n in old.split(".")]
i = PARTS.index(part)
new = ".".join(map(str, nums[:i] + [nums[i] + 1] + [0] * (2 - i)))
for f, rx in FILES.items():
    f.write_text(rx.sub(lambda m: m.group(1) + new + m.group(3), f.read_text(), count=1))
    print(f"{f.name}: {old} -> {new}")
