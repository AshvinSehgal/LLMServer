"""Single-stream decode speed on this machine, step by step, to see what limits tokens/s.

    python diag_mac_decode.py --model Qwen/Qwen3-4B --quantize int4

Runs the same short prompt several times (so run-to-run variation shows) and reports per-step decode time (device synchronised) as
min / median / p90 / max, the tokens/s it implies, the weight bytes read per token and the bandwidth that implies, and swap use.
"""
import argparse
import math
import statistics
import subprocess
import time

import torch
from transformers import AutoTokenizer

from utils.engine import Engine
from utils.model_loader import model_loader


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def swap_used():
    try:
        return subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return "n/a"


def weight_bytes(model):
    return sum(tensor.numel() * tensor.element_size() for tensor in list(model.parameters()) + list(model.buffers()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--quantize", default=None, choices=[None, "int8", "int4", "int4lite"])
    parser.add_argument("--max-context", type=int, default=2048)
    parser.add_argument("--new-tokens", type=int, default=96)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--filler-words", type=int, default=0, help="pad the question with this many words of context to time a longer prefill")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.float16 if torch.backends.mps.is_available() else torch.float32
    model = model_loader(args.model, dtype=dtype, quantize=args.quantize)
    device = next(iter(model.layers[0].state_dict().values())).device  # a decoder layer, not the embedding table (which can stay on the CPU)
    engine = Engine(model, tokenizer, max_new_tokens=args.new_tokens, max_batch_size=2, max_num_batched_tokens=2048,
                    kv_cache_num_blocks=math.ceil(args.max_context / 16) * 2, kv_cache_block_size=16, stream_text=False)
    layer_bytes = sum(tensor.numel() * tensor.element_size() for tensor in model.layers[0].state_dict().values())
    print(f"{args.model} quantize={args.quantize} device={device} | layer state {layer_bytes / 1e6:.1f} MB x {len(model.layers)} | all weights {weight_bytes(model) / 1e9:.2f} GB | swap before: {swap_used()}")
    def make_ids(run):
        text = tokenizer.apply_chat_template([{"role": "user", "content": f"[{run}] Which is the biggest country in the world?" + (" Background: " + "the quick brown fox jumps over the lazy dog. " * (args.filler_words // 9) if args.filler_words else "")}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return tokenizer(text, add_special_tokens=False)["input_ids"]
    for run in range(args.runs + 1):  # the first run is a warm-up
        ids = make_ids(run)
        request = engine.add_request(None, prompt_token_ids=ids)
        decode_times, first = [], None
        start = time.perf_counter()
        while engine.scheduler.waiting or engine.scheduler.running:
            step_start = time.perf_counter()
            output = engine.schedule_step()
            had_decode = bool(getattr(output, "decode_requests", None))
            engine.process_decode_batch(output)
            engine.remove_finished_and_cancelled_requests()
            engine.process_prefill_batch(output)
            engine.remove_finished_and_cancelled_requests()
            sync(device)
            elapsed = time.perf_counter() - step_start
            if first is None:
                first = time.perf_counter() - start
            elif had_decode:
                decode_times.append(elapsed)
        if run == 0:
            print(f"warm-up ({len(ids)} prompt tokens): first token {first * 1000:.0f} ms, {len(decode_times)} decode steps")
            continue
        ordered = sorted(decode_times)
        median = statistics.median(ordered)
        print(f"run {run} ({len(ids)} prompt tokens): first token {first * 1000:6.0f} ms | decode steps {len(ordered)} | ms/step min {ordered[0] * 1000:5.1f} median {median * 1000:5.1f} p90 {ordered[int(len(ordered) * 0.9)] * 1000:5.1f} max {ordered[-1] * 1000:6.1f}"
              f" | {1 / median:5.1f} tok/s at the median | swap: {swap_used()}")


if __name__ == "__main__":
    main()
