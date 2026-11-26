import asyncio
import pytest
import torch
from utils.batch import PrefillBatch
from utils.engine import Engine
from test_paged_decode import tiny_model, FakeTokenizer
from test_interleave import PROMPTS, run_staggered


def make_engine(mixed, force=True):
    model = tiny_model(layers=3)
    engine = Engine(model, FakeTokenizer(PROMPTS), max_new_tokens=12, max_batch_size=4, max_num_batched_tokens=64, kv_cache_num_blocks=64, kv_cache_block_size=4,
                    stream_text=False, ignore_eos=True, mixed_step=mixed)
    if force:  # the batched cache path is CUDA-only by default; the CPU torch ops it uses work the same
        engine.kv_cache.batched_prefill = True
        engine.kv_cache.vectorized_prefill_write = True
        for layer in engine.model.layers:
            layer.self_attn.use_sdpa = True
    return engine


def test_prefill_batch_carries_decode_rows_as_one_token_chunks():
    engine = make_engine(False, force=False)
    decoding = engine.add_request("a")
    engine.step()
    engine.step()
    assert decoding.generated_token_ids and decoding.num_computed_tokens > 0
    fresh = engine.add_request("b")
    batch = PrefillBatch([fresh], engine.pad_token_id, torch.device("cpu"), torch.float32, chunk_lengths=[5], decode_requests=[decoding])
    assert batch.input_lens == [5, 1] and batch.start_pos[1] == decoding.num_computed_tokens
    assert batch.input_ids[1, 0].item() == decoding.generated_token_ids[-1] and batch.last_token_indices.tolist() == [4, 0]
    assert batch.pos_ids[1, 0].item() == decoding.num_computed_tokens


def test_mixed_step_gives_the_same_tokens_and_really_mixes():
    baseline = make_engine(False)
    first, second = asyncio.run(run_staggered(baseline))
    engine = make_engine(True)
    first_m, second_m = asyncio.run(run_staggered(engine))
    assert first_m.generated_token_ids == first.generated_token_ids
    assert second_m.generated_token_ids == second.generated_token_ids
    assert engine.step_profile["mixed_steps"] >= 1 and engine.step_profile["mixed_decode_rows"] >= 1
    assert baseline.step_profile["mixed_steps"] == 0


def test_mixing_is_skipped_when_the_padding_would_be_large(monkeypatch):
    import utils.engine as engine_module
    monkeypatch.setattr(engine_module, "MAX_MIXED_PADDED_TOKENS", 1)
    engine = make_engine(True)
    first, second = asyncio.run(run_staggered(engine))
    assert engine.step_profile["mixed_steps"] == 0 and len(first.generated_token_ids) == 12
