"""Phase 1: open the raw weight file, print every tensor, and check it against config.json.

    .venv/bin/python scripts/inspect_model.py                # full listing
    .venv/bin/python scripts/inspect_model.py --compact      # layer 0 only + summary
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.config import Qwen2Config  # noqa: E402
from engine.safetensors import SafeTensorsFile  # noqa: E402

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "qwen2.5-0.5b-instruct"


def human(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TiB"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--compact", action="store_true", help="print layer 0 in full, summarise the rest")
    args = ap.parse_args()

    cfg = Qwen2Config.from_file(args.model / "config.json")
    path = args.model / "model.safetensors"

    with SafeTensorsFile(path) as st:
        file_size = path.stat().st_size
        print(f"file            {path.name}  ({human(file_size)}, {file_size:,} bytes)")
        print(f"header          8-byte length prefix + {st.header_size:,} bytes of JSON")
        print(f"data buffer     starts at byte {st.data_start:,}, {human(file_size - st.data_start)}")
        print(f"__metadata__    {st.metadata}")
        print(f"tensors         {len(st.tensors)}")
        print()

        # --- listing, in on-disk order --------------------------------------
        ordered = sorted(st.tensors.values(), key=lambda t: t.begin)
        print(f"{'name':<52} {'dtype':<5} {'shape':<14} {'offset':>13} {'size':>10}")
        print("-" * 98)
        for t in ordered:
            m = re.match(r"model\.layers\.(\d+)\.", t.name)
            if args.compact and m and m.group(1) != "0":
                continue
            print(f"{t.name:<52} {t.dtype:<5} {str(list(t.shape)):<14} {t.begin:>13,} {human(t.nbytes):>10}")
        if args.compact:
            print(f"... layers 1..{cfg.num_hidden_layers - 1} omitted (same structure as layer 0)")
        print()

        # --- parameter accounting --------------------------------------------
        groups: dict[str, int] = defaultdict(int)
        dtypes: dict[str, int] = defaultdict(int)
        for t in ordered:
            key = re.sub(r"model\.layers\.\d+\.", "layers.*.", t.name)
            key = re.sub(r"\.(weight|bias)$", "", key)
            groups[key] += t.numel
            dtypes[t.dtype] += t.numel
        total = sum(groups.values())
        print("parameters by component (summed over all layers)")
        for k, n in sorted(groups.items(), key=lambda kv: -kv[1]):
            print(f"  {k:<40} {n:>13,}  {100 * n / total:5.1f}%")
        print(f"  {'TOTAL':<40} {total:>13,}")
        print(f"  dtypes: {dict(dtypes)}")
        print(f"  float32 in RAM would be {human(total * 4)}; as stored it is {human(file_size)}")
        print()

        # --- check against config.json --------------------------------------
        expected = cfg.expected_shapes()
        missing = sorted(set(expected) - set(st.tensors))
        extra = sorted(set(st.tensors) - set(expected))
        wrong = [
            (n, expected[n], st.tensors[n].shape)
            for n in expected
            if n in st.tensors and st.tensors[n].shape != expected[n]
        ]
        print("config.json cross-check")
        print(
            f"  hidden={cfg.hidden_size} layers={cfg.num_hidden_layers} heads={cfg.num_attention_heads} "
            f"kv_heads={cfg.num_key_value_heads} head_dim={cfg.head_dim} ffn={cfg.intermediate_size} "
            f"vocab={cfg.vocab_size} tied_embeddings={cfg.tie_word_embeddings}"
        )
        print(f"  missing={missing or 'none'}  unexpected={extra or 'none'}  wrong_shape={wrong or 'none'}")
        ok = not (missing or extra or wrong)

        # --- touch the actual numbers ----------------------------------------
        # Shapes can be right while the bytes are garbage (wrong offset, wrong dtype decode).
        # Real matmul weights are finite, roughly zero-mean, small std. Norm weights are
        # learned per-channel gains and can be anything (layer 0's are ~0, the final norm's ~7).
        print()
        print("value sanity check (bf16 -> f32)")
        for name in (
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.q_proj.bias",
            "model.layers.0.input_layernorm.weight",
            f"model.layers.{cfg.num_hidden_layers - 1}.mlp.down_proj.weight",
            "model.norm.weight",
        ):
            w = st.get(name)
            finite = bool(np.isfinite(w).all())
            ok &= finite
            print(
                f"  {name:<52} mean={w.mean():+.4f} std={w.std():.4f} "
                f"min={w.min():+.3f} max={w.max():+.3f} finite={finite}"
            )

    print()
    print("PHASE 1 OK" if ok else "PHASE 1 FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
