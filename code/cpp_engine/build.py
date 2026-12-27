"""Cross-platform build & P0 unit-test script for BitCol-Engine C++20 AVX2 library.

Compiler resolution order:
  1. Environment variable BITCOL_CXX (space-separated command, e.g. "clang++-18")
  2. On Windows: bundled `python -m ziglang c++` (MinGW/GNU ABI), then `clang++`, then `g++`
  3. On Linux/macOS: system `clang++`, then `g++`, then `python -m ziglang c++`

Usage:
  python code/cpp_engine/build.py          # Build shared library (.so / .dll)
  python code/cpp_engine/build.py --test   # Build shared library + compile & run P0 unit tests
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple


COMMON_FLAGS = [
    "-std=c++20",
    "-O3",
    "-mavx2",
    "-mfma",
    "-mpopcnt",
    "-mbmi2",
    "-mf16c",
    "-fno-math-errno",
]


def _resolve_compiler() -> Tuple[List[str], bool]:
    """Return (compiler_cmd_prefix, is_ziglang)."""
    env_cxx = os.environ.get("BITCOL_CXX", "").strip()
    if env_cxx:
        parts = shlex.split(env_cxx)
        return parts, ("ziglang" in env_cxx or "zig" in Path(parts[0]).name.lower())

    has_zig = importlib.util.find_spec("ziglang") is not None
    sys_clang = shutil.which("clang++")
    sys_gxx = shutil.which("g++")

    if os.name == "nt":
        if has_zig:
            return [sys.executable, "-m", "ziglang", "c++"], True
        if sys_gxx:
            return [sys_gxx], False
        if sys_clang:
            return [sys_clang], False
    else:
        if sys_clang:
            return [sys_clang], False
        if sys_gxx:
            return [sys_gxx], False
        if has_zig:
            return [sys.executable, "-m", "ziglang", "c++"], True

    raise RuntimeError(
        "No supported C++20 compiler found (checked clang++, g++, and Python package 'ziglang').\n"
        "Install Clang 16+ / GCC 11+, or run `pip install ziglang` for a zero-config C++20 toolchain."
    )


def build(verbose: bool = True) -> Path:
    here = Path(__file__).resolve().parent
    src = here / "engine_api.cpp"
    out = here / ("bitcol_engine.dll" if os.name == "nt" else "libbitcol_engine.so")

    cc_prefix, is_zig = _resolve_compiler()
    cmd = list(cc_prefix)
    if os.name == "nt" and is_zig:
        cmd += ["-target", "x86_64-windows-gnu"]
    elif os.name != "nt":
        cmd.append("-fPIC")

    cmd += COMMON_FLAGS + [
        "-shared",
        f"-I{here}",
        str(src),
        "-o",
        str(out),
    ]
    if os.name != "nt":
        cmd.append("-lpthread")

    t0 = time.perf_counter()
    if verbose:
        print("Compiling BitCol-Engine C++20 AVX2 shared library...")
        print("Command:", " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        print("Compilation FAILED:")
        print(res.stdout)
        print(res.stderr)
        raise RuntimeError(f"C++20 compiler failed with exit code {res.returncode}")
    if verbose:
        if res.stderr.strip():
            print("Warnings:\n", res.stderr.strip())
        print(f"Built {out} ({out.stat().st_size / 1024:.1f} KB) in {dt:.2f}s")
    return out


def build_and_run_p0_tests(verbose: bool = True) -> None:
    here = Path(__file__).resolve().parent
    src = here / "test_p0_bounds_k65536.cpp"
    exe = here / ("test_p0_bounds_k65536.exe" if os.name == "nt" else "test_p0_bounds_k65536")

    cc_prefix, is_zig = _resolve_compiler()
    cmd = list(cc_prefix)
    if os.name == "nt" and is_zig:
        cmd += ["-target", "x86_64-windows-gnu"]
    cmd += COMMON_FLAGS + [
        f"-I{here}",
        str(src),
        "-o",
        str(exe),
    ]
    if os.name != "nt":
        cmd.append("-lpthread")

    t0 = time.perf_counter()
    if verbose:
        print("\nCompiling P0 bounds & K_c=65,536 unit test binary...")
        print("Command:", " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("Test compilation FAILED:")
        print(res.stdout)
        print(res.stderr)
        raise RuntimeError(f"Test compilation failed with exit code {res.returncode}")
    if verbose:
        print(f"Compiled {exe.name} in {time.perf_counter() - t0:.2f}s. Running unit tests...\n")

    run_res = subprocess.run([str(exe)], capture_output=False, text=True)
    if run_res.returncode != 0:
        raise RuntimeError(f"P0 unit tests failed with exit code {run_res.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build BitCol-Engine C++20 AVX2 library.")
    parser.add_argument(
        "--test",
        action="store_true",
        help="Also compile and execute test_p0_bounds_k65536 unit tests.",
    )
    args = parser.parse_args()
    build(verbose=True)
    if args.test:
        build_and_run_p0_tests(verbose=True)


if __name__ == "__main__":
    main()
