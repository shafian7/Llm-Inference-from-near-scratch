"""Phase 1 tests.

Unit tests build tiny safetensors files by hand (no library) to pin down the format.
The reference test compares every tensor in the real model, bit for bit, against
the official `safetensors` library. That library is used here as a referee only;
the engine never imports it.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.safetensors import SafeTensorsFile, bf16_to_f32  # noqa: E402

MODEL = ROOT / "models" / "qwen2.5-0.5b-instruct" / "model.safetensors"


def write_st(path: Path, header: dict, data: bytes) -> None:
    hdr = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + data)


def test_handbuilt_file_roundtrip(tmp_path):
    a = np.arange(6, dtype="<f4").reshape(2, 3)
    b = np.array([1, -2, 3], dtype="<i8")
    data = a.tobytes() + b.tobytes()
    write_st(
        tmp_path / "t.st",
        {
            "__metadata__": {"format": "pt"},
            "a": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]},
            "b": {"dtype": "I64", "shape": [3], "data_offsets": [24, 48]},
        },
        data,
    )
    with SafeTensorsFile(tmp_path / "t.st") as st:
        assert st.metadata == {"format": "pt"}
        np.testing.assert_array_equal(st.get("a"), a)
        np.testing.assert_array_equal(st.raw("b"), b)


def test_rejects_gap_between_tensors(tmp_path):
    write_st(
        tmp_path / "t.st",
        {
            "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            "b": {"dtype": "F32", "shape": [1], "data_offsets": [8, 12]},
        },
        b"\0" * 12,
    )
    with pytest.raises(ValueError, match="gap or overlap"):
        SafeTensorsFile(tmp_path / "t.st")


def test_rejects_size_mismatch(tmp_path):
    write_st(tmp_path / "t.st", {"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}, b"\0" * 4)
    with pytest.raises(ValueError, match="shape\\*dtype"):
        SafeTensorsFile(tmp_path / "t.st")


def test_bf16_widening_is_exact():
    x = np.array([0.0, 1.0, -2.5, 3.140625, 2.0**-100, np.inf, -np.inf], dtype=np.float32)
    top16 = (x.view(np.uint32) >> 16).astype(np.uint16)  # truncate f32 -> bf16
    np.testing.assert_array_equal(bf16_to_f32(top16), x)  # these values are exactly representable in bf16


@pytest.mark.skipif(not MODEL.exists(), reason="model not downloaded")
def test_matches_reference_library_bit_exact():
    torch = pytest.importorskip("torch")
    from safetensors import safe_open

    with SafeTensorsFile(MODEL) as mine, safe_open(str(MODEL), framework="pt") as ref:
        assert sorted(mine.keys()) == sorted(ref.keys())
        assert mine.metadata == (ref.metadata() or {})
        for name in ref.keys():
            r = ref.get_tensor(name)
            assert tuple(r.shape) == mine.tensors[name].shape, name
            # Compare raw bit patterns, not floats, so we'd catch even a NaN-payload difference.
            r_bits = r.view(torch.int16).numpy().view(np.uint16)
            np.testing.assert_array_equal(mine.raw(name), r_bits, err_msg=name)
            # And our bf16 -> f32 widening must equal torch's.
            np.testing.assert_array_equal(mine.get(name), r.float().numpy(), err_msg=name)
