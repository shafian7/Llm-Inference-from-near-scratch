"""Builds the C++ port for the tests that need it. Both fixtures return a build directory.

The sanitizer build uses Homebrew's LLVM when present. With Apple clang 17 on macOS 26,
any program built with AddressSanitizer hangs before main(), so Apple's compiler gets
UndefinedBehaviorSanitizer only.
"""

from __future__ import annotations

import fcntl
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BREW_CLANG = Path("/opt/homebrew/opt/llvm/bin/clang++")


def build(directory: str, *flags: str) -> Path:
    if shutil.which("cmake") is None:
        pytest.skip("cmake not installed")
    out = ROOT / "cpp" / directory
    out.mkdir(exist_ok=True)
    with open(out / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # several pytest processes may run at once
        for cmd in (["cmake", "-S", ROOT / "cpp", "-B", out, *flags], ["cmake", "--build", out, "-j"]):
            r = subprocess.run(cmd, capture_output=True, text=True)
            assert r.returncode == 0, r.stdout + r.stderr
    return out


@pytest.fixture(scope="session")
def release():
    return build("build")


@pytest.fixture(scope="session")
def sanitized():
    if BREW_CLANG.exists():
        return build("build-asan", "-DLLM_SANITIZE=address,undefined", f"-DCMAKE_CXX_COMPILER={BREW_CLANG}")
    return build("build-ubsan", "-DLLM_SANITIZE=undefined")
