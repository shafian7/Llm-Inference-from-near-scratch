"""The interface bench/bench.py drives. Swap the internals each phase, keep this shape."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from engine.model import Qwen2Model, generate_greedy, generate_greedy_cached

STOP_IDS = frozenset({151645, 151643})  # <|im_end|>, <|endoftext|>


def load(model_dir: Path, quant: str) -> Qwen2Model:
    if quant != "f32":
        raise NotImplementedError(f"quant={quant} arrives in phase 6")
    return Qwen2Model(model_dir)


def generate(model: Qwen2Model, prompt_ids: list[int], max_new_tokens: int,
             use_cache: bool = True) -> Iterator[int]:
    # No stop ids: the benchmark wants exactly max_new_tokens of work every run.
    fn = generate_greedy_cached if use_cache else generate_greedy
    return fn(model, prompt_ids, max_new_tokens)
