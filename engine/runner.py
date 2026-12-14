"""The interface bench/bench.py drives. Swap the internals each phase, keep this shape."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from engine.model import Qwen2Model, generate_cached, generate_greedy
from engine.sampling import Sampler, SamplingParams

STOP_IDS = frozenset({151645, 151643})  # <|im_end|>, <|endoftext|>


def load(model_dir: Path, quant: str) -> Qwen2Model:
    if quant != "f32":
        raise NotImplementedError(f"quant={quant} arrives in phase 6")
    return Qwen2Model(model_dir)


def generate(model: Qwen2Model, prompt_ids: list[int], max_new_tokens: int,
             use_cache: bool = True, sampling: SamplingParams | None = None) -> Iterator[int]:
    # No stop ids: the benchmark wants exactly max_new_tokens of work every run.
    if not use_cache:
        if sampling is not None:
            raise ValueError("sampling is only wired into the cached path")
        return generate_greedy(model, prompt_ids, max_new_tokens)
    pick = Sampler(sampling) if sampling is not None else None
    return generate_cached(model, prompt_ids, max_new_tokens, pick=pick)
