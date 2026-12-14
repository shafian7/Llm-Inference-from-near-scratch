"""Quantize the checkpoint once, offline, into models/<model>/model-<quant>.safetensors.

    .venv/bin/python scripts/quantize.py int8 int4 int4+int8head

Qwen2Model(model_dir, quant) then loads the small tensors straight from that file. Same
safetensors container as the original; each quantized matrix becomes two tensors:

    INT8   <name>.q       int8    [rows, cols]
           <name>.scale   float32 [rows]
    INT4   <name>.packed  uint8   [rows, cols/32, 16]   two 4-bit values per byte
           <name>.scale   float16 [rows, cols/32]
    other  <name>         float32 (norm gains, biases)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.quant import QUANT_TYPES, quantize, tensor_quant, to_tensors  # noqa: E402
from engine.safetensors import SafeTensorsFile, save_safetensors  # noqa: E402

MODEL_DIR = ROOT / "models" / "qwen2.5-0.5b-instruct"


def write_quantized(model_dir: Path, quant: str) -> Path:
    out = model_dir / f"model-{quant}.safetensors"
    tensors = {}
    with SafeTensorsFile(model_dir / "model.safetensors") as st:
        for name in st.keys():
            tensors |= to_tensors(name, quantize(st.get(name), tensor_quant(name, quant)))
    save_safetensors(out, tensors, {"quant": quant, "group_size": "32", "source": "model.safetensors"})
    return out


def main() -> int:
    quants = sys.argv[1:] or ["int8", "int4"]
    for q in quants:
        if q == "f32" or q not in QUANT_TYPES:
            raise SystemExit(f"quant must be one of {QUANT_TYPES[1:]}")
        t = time.perf_counter()
        out = write_quantized(MODEL_DIR, q)
        print(f"{q}: {out.name}  {out.stat().st_size / 2**20:.0f} MiB  ({time.perf_counter() - t:.1f} s)")
    src = MODEL_DIR / "model.safetensors"
    print(f"original bf16 checkpoint: {src.stat().st_size / 2**20:.0f} MiB (float32 in memory: 2x that)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
