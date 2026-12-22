"""C++ port, stage 1: the safetensors loader.

The C++ `inspect` tool runs as a subprocess. Real tensors are compared byte for byte
with the official `safetensors` library. Damaged files go to a build with sanitizers
on, so a memory error in the parser fails the test even when it happens not to crash.
(Reads just past the end of the memory-mapped file are the exception: the sanitizer
doesn't track mappings. The "gap", "overlap" and "past EOF" cases cover those checks.)

The sanitizer build uses Homebrew's LLVM when present. With Apple clang 17 on macOS 26,
any program built with AddressSanitizer hangs before main(), so Apple's compiler gets
UndefinedBehaviorSanitizer only.
"""

from __future__ import annotations

import json
import random
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "qwen2.5-0.5b-instruct"
MODEL = MODEL_DIR / "model.safetensors"

pytestmark = pytest.mark.skipif(shutil.which("cmake") is None, reason="cmake not installed")


def build(directory: str, *flags: str) -> Path:
    out = ROOT / "cpp" / directory
    for cmd in (["cmake", "-S", ROOT / "cpp", "-B", out, *flags], ["cmake", "--build", out, "-j"]):
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
    return out / "inspect"


@pytest.fixture(scope="session")
def release():
    return build("build")


@pytest.fixture(scope="session")
def sanitized():
    brew = Path("/opt/homebrew/opt/llvm/bin/clang++")
    if brew.exists():
        return build("build-asan", "-DLLM_SANITIZE=address,undefined", f"-DCMAKE_CXX_COMPILER={brew}")
    return build("build-ubsan", "-DLLM_SANITIZE=undefined")


def run(tool: Path, *args) -> subprocess.CompletedProcess:
    return subprocess.run([tool, *args], capture_output=True, timeout=30)


def st_bytes(header, data: bytes = b"") -> bytes:
    hdr = header if isinstance(header, bytes) else json.dumps(header).encode()
    return struct.pack("<Q", len(hdr)) + hdr + data


def entry(begin, end, shape, dtype="U8"):
    return {"dtype": dtype, "shape": shape, "data_offsets": [begin, end]}


@pytest.mark.skipif(not MODEL.exists(), reason="model not downloaded")
def test_every_tensor_matches_reference_bit_exact(release):
    torch = pytest.importorskip("torch")
    from safetensors import safe_open

    listing = run(release, MODEL_DIR)
    assert listing.returncode == 0, listing.stderr
    lines = listing.stdout.decode().splitlines()
    assert lines[-1] == "all 290 shapes match config.json"
    listed = [line.split()[0] for line in lines[:-2]]

    with safe_open(str(MODEL), framework="pt") as ref:
        assert listed == sorted(ref.keys())
        for name in listed:
            r = ref.get_tensor(name)
            raw = run(release, MODEL, "--raw", name).stdout
            f32 = run(release, MODEL, "--f32", name).stdout
            assert raw == r.view(torch.int16).numpy().tobytes(), name
            assert f32 == r.float().numpy().tobytes(), name


def test_all_bf16_values_widen_exactly(sanitized, tmp_path):
    """All 65,536 bit patterns, NaNs included, starting at an odd file offset."""
    bits = np.arange(1 << 16, dtype="<u2")
    header = json.dumps({"x": entry(0, 1 << 17, [1 << 16], "BF16")}).encode()
    header += b" " * (len(header) % 2 == 0)  # odd length puts the tensor at an odd address
    path = tmp_path / "t.st"
    path.write_bytes(st_bytes(header, bits.tobytes()))
    r = run(sanitized, path, "--f32", "x")
    assert r.returncode == 0, r.stderr
    assert r.stdout == (bits.astype("<u4") << 16).tobytes()


@pytest.mark.parametrize("ensure_ascii", [True, False])
def test_json_strings_decode_like_python(sanitized, tmp_path, ensure_ascii):
    names = ['q"uo\\te/', "é", "中", "🙂", "\u07ff\u0800\uffff\U00010000\U0010ffff"]
    header = {n: entry(i, i + 1, [1]) for i, n in enumerate(names)}
    path = tmp_path / "t.st"
    path.write_bytes(st_bytes(json.dumps(header, ensure_ascii=ensure_ascii).encode(), bytes(range(len(names)))))
    for i, n in enumerate(names):
        r = run(sanitized, path, "--raw", n)
        assert (r.returncode, r.stdout) == (0, bytes([i])), (n, r.stderr)


def test_empty_and_scalar_tensors(sanitized, tmp_path):
    path = tmp_path / "t.st"
    # The empty tensor shares its offset with "a" and is listed after it.
    path.write_bytes(st_bytes({"a": entry(0, 4, [], "F32"), "empty": entry(0, 0, [0, 7], "F32")},
                              struct.pack("<f", 1.5)))
    assert run(sanitized, path, "--f32", "a").stdout == struct.pack("<f", 1.5)
    r = run(sanitized, path, "--f32", "empty")
    assert (r.returncode, r.stdout) == (0, b""), r.stderr


BAD = {
    "empty file": (b"", "too small"),
    "header past EOF": (struct.pack("<Q", 50) + b"{}", "implausible header size"),
    "header size wraps": (struct.pack("<Q", 2**64 - 4) + b"{}", "implausible header size"),
    "gap": (st_bytes({"a": entry(0, 1, [1]), "b": entry(2, 3, [1])}, bytes(3)), "gap or overlap"),
    "overlap": (st_bytes({"a": entry(0, 2, [2]), "b": entry(1, 3, [2])}, bytes(3)), "gap or overlap"),
    "size mismatch": (st_bytes({"a": entry(0, 4, [2], "F32")}, bytes(4)), "shape*dtype"),
    "trailing data": (st_bytes({"a": entry(0, 1, [1])}, bytes(2)), "buffer is"),
    "data past EOF": (st_bytes({"a": entry(0, 9, [9])}, bytes(1)), "buffer is"),
    # 2^32 * 2^32 wraps to 0 in 64 bits, which would match the empty range.
    "shape overflow": (st_bytes({"a": entry(0, 0, [2**32, 2**32])}), "overflows"),
    "negative": (st_bytes({"a": entry(-1, 0, [1])}), "negative"),
    "reversed": (st_bytes({"a": entry(1, 0, [1])}, bytes(1)), "shape*dtype"),
    "dtype": (st_bytes({"a": entry(0, 1, [1], "Q9")}, bytes(1)), "unsupported dtype"),
    "duplicate": (st_bytes(b'{"a":%b,"a":%b}' % ((json.dumps(entry(0, 1, [1])).encode(),) * 2), bytes(1)),
                  "duplicate tensor"),
    "deep nesting": (st_bytes(b"[" * 1_000_000), "nested too deeply"),
    "huge integer": (st_bytes(b'{"a":99999999999999999999}'), "64 bits"),
    "lone surrogate": (st_bytes(rb'{"\ud800":1}'), "surrogate"),
    "trailing comma": (st_bytes(b'{"a":1,}'), "string key"),
    "not an object": (st_bytes(b"[]"), "not an object"),
}


@pytest.mark.parametrize("name", BAD)
def test_rejects_bad_file(sanitized, tmp_path, name):
    data, message = BAD[name]
    path = tmp_path / "t.st"
    path.write_bytes(data)
    r = run(sanitized, path)
    assert r.returncode == 1 and message in r.stderr.decode(), r.stderr.decode()


def test_random_damage_is_handled_cleanly(sanitized, tmp_path):
    rng = random.Random(0)
    good = st_bytes({"__metadata__": {"format": "pt"}, "a": entry(0, 8, [2], "F32"), "b": entry(8, 11, [3])}, bytes(11))
    path = tmp_path / "t.st"
    codes = set()
    for _ in range(300):
        data = bytearray(good)
        for _ in range(rng.randint(1, 3)):
            data[rng.randrange(len(data))] = rng.choice(b'0123456789{}[]",:\\-\x00\xff')
        if rng.random() < 0.3:
            del data[rng.randrange(len(data)):]
        path.write_bytes(data)
        r = run(sanitized, path)
        assert r.returncode in (0, 1) and b"Sanitizer" not in r.stderr and b"runtime error" not in r.stderr, (
            bytes(data), r.stderr.decode())
        codes.add(r.returncode)
    assert codes == {0, 1}  # the damage was mild enough to reach both outcomes
