import collections
import pytest
import torch
from utils.engine import Engine
from utils.sampling import SamplingParams, sample_token
from test_engine import Model, Tokenizer


def test_no_params_or_zero_temperature_is_greedy():
    logits = torch.tensor([0.1, 2.0, 0.5])
    assert sample_token(logits, None) == 1
    assert sample_token(logits, SamplingParams(temperature=0.0)) == 1


def test_top_k_one_and_tiny_top_p_reduce_to_argmax():
    logits = torch.tensor([0.1, 2.0, 1.9, 0.5])
    for _ in range(20):
        assert sample_token(logits, SamplingParams(temperature=1.5, top_k=1)) == 1
        assert sample_token(logits, SamplingParams(temperature=1.5, top_p=1e-6)) == 1


def test_top_k_and_top_p_only_allow_the_kept_tokens():
    logits = torch.tensor([3.0, 2.9, 0.0, -1.0, -2.0])
    seen = {sample_token(logits, SamplingParams(temperature=1.0, top_k=2)) for _ in range(200)}
    assert seen == {0, 1}
    probabilities = torch.softmax(logits, dim=-1)
    top_p = float(probabilities[0] + 0.01)  # needs the second token to reach the threshold; a third is never needed
    seen = {sample_token(logits, SamplingParams(temperature=1.0, top_p=top_p)) for _ in range(200)}
    assert seen == {0, 1}


def test_samples_follow_the_softmax_distribution():
    torch.manual_seed(0)
    logits = torch.tensor([1.0, 0.0, -1.0])
    counts = collections.Counter(sample_token(logits, SamplingParams(temperature=1.0)) for _ in range(4000))
    expected = torch.softmax(logits, dim=-1)
    for token in range(3):
        assert abs(counts[token] / 4000 - float(expected[token])) < 0.04


def test_a_seed_makes_the_sequence_reproducible():
    logits = torch.randn(50)
    first = SamplingParams(temperature=1.0, seed=7)
    second = SamplingParams(temperature=1.0, seed=7)
    assert [sample_token(logits, first) for _ in range(10)] == [sample_token(logits, second) for _ in range(10)]


def test_invalid_parameters_are_rejected():
    for kwargs in ({"temperature": -1}, {"top_p": 0}, {"top_p": 1.5}, {"top_k": -1}):
        with pytest.raises(ValueError):
            SamplingParams(**kwargs)


def test_engine_samples_only_the_rows_that_ask_for_it():
    engine = Engine(model=Model(token_ids_by_call=[]), tokenizer=Tokenizer(bos_token_id=3), max_new_tokens=20, max_batch_size=2, max_num_batched_tokens=20)
    greedy = engine.add_request("Hello")
    sampled = engine.add_request("Hello", sampling=SamplingParams(temperature=1.0, top_k=2, seed=1))
    zero = engine.add_request("Hello", sampling=SamplingParams(temperature=0.0))
    assert greedy.sampling is None and zero.sampling is None and sampled.sampling is not None
    logits = torch.tensor([[0.0, 5.0, 4.9, -9.0]] * 3)
    outcomes = {tuple(engine.sample_batch(logits, [greedy, sampled, zero])) for _ in range(60)}
    assert {outcome[0] for outcome in outcomes} == {1} and {outcome[2] for outcome in outcomes} == {1}
    assert {outcome[1] for outcome in outcomes} == {1, 2}
    assert engine.sample_batch(logits) == [1, 1, 1]
