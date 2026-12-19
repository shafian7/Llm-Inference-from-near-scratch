"""The interface bench/bench.py drives. Swap the internals each phase, keep this shape."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from engine.model import Qwen2Model, generate_cached, generate_greedy
from engine.sampling import Sampler, SamplingParams

STOP_IDS = frozenset({151645, 151643})  # <|im_end|>, <|endoftext|>


def load(model_dir: Path, quant: str, device: str = "cpu", max_len: int = 2048):
    """device "cpu": the NumPy engine. device "gpu": the Metal decode path (engine/gpu.py)."""
    if device == "gpu":
        from engine.gpu import GPUModel

        return GPUModel(model_dir, quant, max_len=max_len)
    if device != "cpu":
        raise ValueError(f"unknown device {device!r}")
    return Qwen2Model(model_dir, quant)


def generate(model, prompt_ids: list[int], max_new_tokens: int,
             use_cache: bool = True, sampling: SamplingParams | None = None) -> Iterator[int]:
    # No stop ids: the benchmark wants exactly max_new_tokens of work every run.
    pick = Sampler(sampling) if sampling is not None else None
    if not isinstance(model, Qwen2Model):  # GPUModel: always cached
        from engine.gpu import generate_gpu

        return generate_gpu(model, prompt_ids, max_new_tokens, pick=pick)
    if not use_cache:
        if sampling is not None:
            raise ValueError("sampling is only wired into the cached path")
        return generate_greedy(model, prompt_ids, max_new_tokens)
    return generate_cached(model, prompt_ids, max_new_tokens, pick=pick)
