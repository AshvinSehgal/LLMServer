"""Temperature, top-k and top-p (nucleus) sampling for single rows of logits.

Greedy decoding stays the default everywhere: a request only samples when it carries a SamplingParams with temperature > 0.
Qwen3's thinking mode needs sampling (the model card warns that greedy decoding there causes endless repetition).
"""
from dataclasses import dataclass

import torch


@dataclass
class SamplingParams:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0  # 0 keeps every token
    seed: int | None = None

    def __post_init__(self):
        if self.temperature < 0:
            raise ValueError(f"temperature must be >= 0: {self.temperature}")
        if not 0 < self.top_p <= 1:
            raise ValueError(f"top_p must be in (0, 1]: {self.top_p}")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0: {self.top_k}")
        self.generator = None if self.seed is None else torch.Generator(device="cpu").manual_seed(self.seed)

    @property
    def greedy(self):
        return self.temperature <= 0


def sample_token(logits, params):
    """One token id from a [vocab] logits row."""
    if params is None or params.greedy:
        return int(torch.argmax(logits))
    scores = logits.float() / params.temperature
    if 0 < params.top_k < scores.shape[-1]:
        scores = scores.masked_fill(scores < torch.topk(scores, params.top_k).values[-1], float("-inf"))
    probabilities = torch.softmax(scores, dim=-1)
    if params.top_p < 1:
        ordered, indices = torch.sort(probabilities, descending=True)
        before = torch.cumsum(ordered, dim=-1) - ordered  # probability mass ahead of each token: the first token past top_p is kept
        ordered = ordered.masked_fill(before >= params.top_p, 0.0)
        probabilities = torch.zeros_like(probabilities).scatter_(0, indices, ordered)
    return int(torch.multinomial(probabilities.cpu(), 1, generator=params.generator))
