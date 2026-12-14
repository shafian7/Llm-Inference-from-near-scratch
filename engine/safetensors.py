"""A from-scratch safetensors reader. Uses only the standard library and NumPy.

File layout (all integers little-endian):

    +---------------------+----------------------------+---------------------------+
    | u64: header_size N  | N bytes: UTF-8 JSON header | raw tensor bytes (buffer) |
    +---------------------+----------------------------+---------------------------+
      bytes [0, 8)          bytes [8, 8+N)               bytes [8+N, EOF)

The JSON header maps each tensor name to its metadata:

    {
      "model.embed_tokens.weight": {
          "dtype": "BF16",
          "shape": [151936, 896],
          "data_offsets": [0, 272269312]      # [begin, end), relative to buffer start
      },
      ...
      "__metadata__": {"format": "pt"}       # optional, string -> string only
    }

That is the whole format. The file holds no code and no pickle, so loading it
can't run anything. Tensors are stored row-major (C order) with no padding
between them. Because the layout is that simple, we can memory-map the file and
hand NumPy a view straight into the mapped bytes. Nothing is copied until we
ask for it.
"""

from __future__ import annotations

import json
import mmap
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# safetensors dtype string -> (numpy dtype used to *view* the raw bytes, bytes per element)
# BF16 has no native NumPy dtype, so we view it as uint16 and widen it ourselves.
_DTYPES: dict[str, tuple[np.dtype, int]] = {
    "F64": (np.dtype("<f8"), 8),
    "F32": (np.dtype("<f4"), 4),
    "F16": (np.dtype("<f2"), 2),
    "BF16": (np.dtype("<u2"), 2),
    "I64": (np.dtype("<i8"), 8),
    "I32": (np.dtype("<i4"), 4),
    "I16": (np.dtype("<i2"), 2),
    "I8": (np.dtype("i1"), 1),
    "U8": (np.dtype("u1"), 1),
    "BOOL": (np.dtype("?"), 1),
}

# The reference implementation refuses headers larger than this; we do too.
MAX_HEADER_SIZE = 100 * 1024 * 1024


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str  # safetensors dtype string, e.g. "BF16"
    shape: tuple[int, ...]
    begin: int  # byte offset into the data buffer
    end: int

    @property
    def nbytes(self) -> int:
        return self.end - self.begin

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n


def bf16_to_f32(raw: np.ndarray) -> np.ndarray:
    """Widen bfloat16 (stored as uint16) to float32.

    bfloat16 is simply the top 16 bits of a float32: same sign bit, same 8-bit
    exponent, mantissa truncated from 23 to 7 bits. So widening is exact: shift
    the bits into the high half of a uint32 and reinterpret as float32.
    """
    out = raw.astype(np.uint32)
    out <<= 16  # in place: one allocation per tensor, not two (freed temporaries stay
    return out.view(np.float32)  # counted against the process on macOS; see phase 6)


class SafeTensorsFile:
    """Read-only, memory-mapped view of a .safetensors file."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._fh = open(self.path, "rb")
        file_size = self.path.stat().st_size

        # 1. First 8 bytes: little-endian unsigned 64-bit header length.
        (header_size,) = struct.unpack("<Q", self._fh.read(8))
        if header_size > MAX_HEADER_SIZE or 8 + header_size > file_size:
            raise ValueError(f"implausible header size {header_size} for file of {file_size} bytes")

        # 2. Next header_size bytes: the JSON header.
        header = json.loads(self._fh.read(header_size).decode("utf-8"))
        self.metadata: dict[str, str] = header.pop("__metadata__", {}) or {}
        self.header_size = header_size
        self.data_start = 8 + header_size
        buffer_size = file_size - self.data_start

        # 3. Validate every entry, then check the tensors tile the buffer exactly.
        tensors: dict[str, TensorInfo] = {}
        for name, entry in header.items():
            dtype = entry["dtype"]
            if dtype not in _DTYPES:
                raise ValueError(f"{name}: unsupported dtype {dtype}")
            shape = tuple(int(d) for d in entry["shape"])
            begin, end = (int(x) for x in entry["data_offsets"])
            info = TensorInfo(name, dtype, shape, begin, end)
            expected = info.numel * _DTYPES[dtype][1]
            if info.nbytes != expected:
                raise ValueError(f"{name}: {info.nbytes} bytes on disk, shape*dtype says {expected}")
            tensors[name] = info

        # The spec requires no gaps and no overlaps: sorted by offset, each tensor
        # starts where the previous one ended, and the last one ends at EOF.
        cursor = 0
        for info in sorted(tensors.values(), key=lambda t: t.begin):
            if info.begin != cursor:
                raise ValueError(f"{info.name}: starts at {info.begin}, expected {cursor} (gap or overlap)")
            cursor = info.end
        if cursor != buffer_size:
            raise ValueError(f"tensors cover {cursor} bytes but the buffer is {buffer_size} bytes")

        self.tensors = tensors

        # 4. Memory-map the file. The OS pages bytes in lazily when we touch them.
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)

    # --- access -----------------------------------------------------------------

    def keys(self) -> list[str]:
        return list(self.tensors)

    def raw(self, name: str) -> np.ndarray:
        """Zero-copy view of the stored bytes, typed as stored (BF16 comes back as uint16)."""
        info = self.tensors[name]
        np_dtype, _ = _DTYPES[info.dtype]
        return np.frombuffer(
            self._mm, dtype=np_dtype, count=info.numel, offset=self.data_start + info.begin
        ).reshape(info.shape)

    def get(self, name: str, dtype: np.dtype | type = np.float32) -> np.ndarray:
        """Load a tensor into memory as `dtype` (default float32). This copies."""
        info = self.tensors[name]
        arr = self.raw(name)
        if info.dtype == "BF16":
            arr = bf16_to_f32(arr)
        return np.ascontiguousarray(arr, dtype=dtype)

    def close(self) -> None:
        self._mm.close()
        self._fh.close()

    def __enter__(self) -> "SafeTensorsFile":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


_NP_TO_ST = {np.dtype("<f4"): "F32", np.dtype("<f2"): "F16", np.dtype("i1"): "I8", np.dtype("u1"): "U8"}


def save_safetensors(path: str | Path, tensors: dict[str, np.ndarray], metadata: dict[str, str] | None = None) -> None:
    """Write a .safetensors file: the same three parts the reader parses.

    Tensors are laid out largest element size first (float32, then float16, then bytes),
    so with the header padded to 8 bytes every tensor starts at an offset that is a
    multiple of its element size and can be viewed in place without misalignment.
    """
    items = sorted(tensors.items(), key=lambda kv: -kv[1].dtype.itemsize)
    header: dict = {"__metadata__": dict(metadata)} if metadata else {}
    offset = 0
    for name, arr in items:
        if arr.dtype not in _NP_TO_ST:
            raise ValueError(f"{name}: dtype {arr.dtype} not supported by the writer")
        header[name] = {"dtype": _NP_TO_ST[arr.dtype], "shape": list(arr.shape),
                        "data_offsets": [offset, offset + arr.nbytes]}
        offset += arr.nbytes
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hb += b" " * (-len(hb) % 8)  # pad with spaces to 8-byte alignment, as the format allows
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for _, arr in items:
            f.write(np.ascontiguousarray(arr).tobytes())
    tmp.replace(path)  # atomic: a half-written file never appears under the real name
