import asyncio
import threading
import pytest
import torch
from utils.engine import Engine
from utils.request import RequestStatus
from utils.stepped import SteppedCall
from test_paged_decode import tiny_model, FakeTokenizer


def test_stepped_call_runs_one_thread_at_a_time_and_returns_in_order():
    events = []

    def work(pause):
        events.append(("worker", threading.current_thread().name))
        pause()
        events.append("second")
        pause()
        events.append("third")

    call = SteppedCall(work)
    assert call.start() is False
    events.append("caller after first pause")
    assert call.resume() is False
    events.append("caller after second pause")
    assert call.resume() is True
    assert events == [("worker", "stepped-call"), "caller after first pause", "second", "caller after second pause", "third"]


def test_stepped_call_raises_the_workers_error_in_the_caller():
    def work(pause):
        pause()
        raise RuntimeError("boom")

    call = SteppedCall(work)
    assert call.start() is False
    with pytest.raises(RuntimeError, match="boom"):
        call.resume()


def test_stepped_call_close_ends_an_unfinished_worker():
    reached = []

    def work(pause):
        pause()
        reached.append("resumed")

    call = SteppedCall(work)
    call.start()
    call.close()
    assert reached == [] and not call._thread.is_alive()


PROMPTS = {"a": [5, 9, 3, 7, 11, 2], "b": [4, 8, 15, 16, 23, 42, 7, 9, 12, 5, 6, 3, 9, 14, 20, 21, 22, 23, 24, 25]}


def make_engine(interleave, layers=4):
    model = tiny_model(layers=layers)
    return Engine(model, FakeTokenizer(PROMPTS), max_new_tokens=12, max_batch_size=4, max_num_batched_tokens=64, kv_cache_num_blocks=64, kv_cache_block_size=4,
                  stream_text=False, ignore_eos=True, prefill_interleave_layers=interleave)


async def run_staggered(engine, cancel_b=False):
    """a starts decoding; b arrives while a decodes, so b's prefill pass can pause for a's decode steps."""
    first = engine.add_request("a")
    driver = asyncio.create_task(engine.run())
    while len(first.generated_token_ids) < 3:
        await asyncio.sleep(0)
    second = engine.add_request("b")
    if cancel_b:
        while engine.step_profile["prefill_pauses"] < 1:
            await asyncio.sleep(0)
        engine.cancel_request(second.request_id)
    await driver
    return first, second


def test_interleaved_prefill_gives_the_same_tokens_and_really_interleaves():
    baseline = make_engine(0)
    first, second = asyncio.run(run_staggered(baseline))
    engine = make_engine(2)
    first_i, second_i = asyncio.run(run_staggered(engine))
    assert first_i.generated_token_ids == first.generated_token_ids
    assert second_i.generated_token_ids == second.generated_token_ids
    assert engine.step_profile["prefill_pauses"] >= 1 and engine.step_profile["interleaved_decode_steps"] >= 1
    assert baseline.step_profile["prefill_pauses"] == 0


def test_cancelling_a_request_while_its_prefill_is_paused_is_safe():
    baseline = make_engine(0)
    first, _ = asyncio.run(run_staggered(baseline))
    engine = make_engine(2)
    free_before = engine.kv_cache.num_free_blocks + len(engine.kv_cache.idle_lru)
    first_i, second_i = asyncio.run(run_staggered(engine, cancel_b=True))
    assert second_i.status == RequestStatus.CANCELLED
    assert first_i.generated_token_ids == first.generated_token_ids
    assert engine.inflight_prefill == set() and engine.deferred_releases == []
    assert engine.kv_cache.num_free_blocks + len(engine.kv_cache.idle_lru) == free_before  # every block came back, including the cancelled pass's


def test_negative_interleave_is_rejected():
    with pytest.raises(ValueError):
        make_engine(-1)
