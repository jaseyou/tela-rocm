#!/usr/bin/env python3
"""Verify exported C ABI symbols of libtela and libtela_w4a4 against sorted manifests.

Cross-platform stdlib-only gate: uses `nm -D --defined-only` on POSIX and `dumpbin /exports`
on Windows MSVC. Fails on any removed v5 symbol OR any unexpected leaked non-ABI symbol.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

POSIX_LINKER_SYMS = frozenset({"_init", "_fini", "_edata", "_end", "__bss_start", "_GLOBAL_OFFSET_TABLE_"})
WIN_RUNTIME_SYMS = frozenset({"NvOptimusEnablementCuda"})
DUMPBIN_ROW_RE = re.compile(r"^\s*\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(\S+)")


def read_manifest(path: Path) -> list[str]:
    syms = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not syms:
        raise RuntimeError(f"empty ABI export manifest: {path}")
    if syms != sorted(set(syms)):
        raise RuntimeError(f"ABI export manifest must be sorted and unique: {path}")
    return syms


def exports_posix(lib: Path) -> set[str]:
    nm = shutil.which("nm")
    if not nm:
        raise RuntimeError("nm not found on PATH")
    out = subprocess.check_output([nm, "-D", "--defined-only", "--extern-only", str(lib)], text=True)
    syms: set[str] = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        sym = parts[-1].split("@", 1)[0]
        if sym in POSIX_LINKER_SYMS or sym.startswith("__"):
            continue
        syms.add(sym)
    return syms


def exports_windows(lib: Path) -> set[str]:
    dumpbin = shutil.which("dumpbin")
    if not dumpbin:
        raise RuntimeError("dumpbin not found on PATH (run from MSVC Developer Command Prompt)")
    out = subprocess.check_output([dumpbin, "/nologo", "/exports", str(lib)], text=True)
    syms: set[str] = set()
    in_table = False
    for line in out.splitlines():
        if "ordinal" in line and "hint" in line and "RVA" in line:
            in_table = True
            continue
        if in_table:
            if line.strip().startswith("Summary"):
                break
            m = DUMPBIN_ROW_RE.match(line)
            if m:
                sym = m.group(1).split("=", 1)[0]
                if sym not in WIN_RUNTIME_SYMS:
                    syms.add(sym)
    return syms


def check_pair(lib: Path, manifest: Path) -> bool:
    if not lib.is_file():
        print(f"ABI CHECK FAILED: shared library not found: {lib}", file=sys.stderr)
        return False
    expected = set(read_manifest(manifest))
    actual = exports_windows(lib) if os.name == "nt" else exports_posix(lib)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        print(f"ABI CHECK FAILED for {lib.name} (manifest {manifest.name}):", file=sys.stderr)
        if missing:
            print(f"  MISSING ({len(missing)}): {', '.join(missing)}", file=sys.stderr)
        if extra:
            print(f"  UNEXPECTED LEAKED ({len(extra)}): {', '.join(extra)}", file=sys.stderr)
        return False
    print(f"ABI CHECK OK: {lib.name} exports exact {len(expected)}/{len(expected)} manifest symbols")
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify shared library exported C ABI symbols against manifests")
    ap.add_argument("--lib", action="append", required=True, help="Path to shared library (.so / .dll)")
    ap.add_argument("--manifest", action="append", required=True, help="Path to sorted symbol manifest (.txt)")
    args = ap.parse_args(argv)
    if len(args.lib) != len(args.manifest):
        print("ERROR: --lib and --manifest must be paired 1:1", file=sys.stderr)
        return 2
    ok = True
    for lib_s, man_s in zip(args.lib, args.manifest):
        ok = check_pair(Path(lib_s), Path(man_s)) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
