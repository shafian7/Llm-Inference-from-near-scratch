"""Model hyperparameters, read from the Hugging Face config.json."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Qwen2Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool
    torch_dtype: str

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def kv_dim(self) -> int:
        # Grouped-query attention: K and V have fewer heads than Q.
        return self.num_key_value_heads * self.head_dim

    @classmethod
    def from_file(cls, path: str | Path) -> "Qwen2Config":
        raw = json.loads(Path(path).read_text())
        return cls(**{f: raw[f] for f in cls.__dataclass_fields__})

    def expected_shapes(self) -> dict[str, tuple[int, ...]]:
        """Every tensor name this architecture should have, with the shape implied by the config.

        Linear weights are stored PyTorch-style as [out_features, in_features],
        so y = x @ W.T.
        """
        h, i, kv, v = self.hidden_size, self.intermediate_size, self.kv_dim, self.vocab_size
        shapes: dict[str, tuple[int, ...]] = {
            "model.embed_tokens.weight": (v, h),
            "model.norm.weight": (h,),
        }
        if not self.tie_word_embeddings:
            shapes["lm_head.weight"] = (v, h)
        for n in range(self.num_hidden_layers):
            p = f"model.layers.{n}"
            shapes |= {
                f"{p}.input_layernorm.weight": (h,),
                f"{p}.self_attn.q_proj.weight": (h, h),
                f"{p}.self_attn.q_proj.bias": (h,),
                f"{p}.self_attn.k_proj.weight": (kv, h),
                f"{p}.self_attn.k_proj.bias": (kv,),
                f"{p}.self_attn.v_proj.weight": (kv, h),
                f"{p}.self_attn.v_proj.bias": (kv,),
                f"{p}.self_attn.o_proj.weight": (h, h),
                f"{p}.post_attention_layernorm.weight": (h,),
                f"{p}.mlp.gate_proj.weight": (i, h),
                f"{p}.mlp.up_proj.weight": (i, h),
                f"{p}.mlp.down_proj.weight": (h, i),
            }
        return shapes
