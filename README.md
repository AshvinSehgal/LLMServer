# LLMServer

LLMServer is an educational LLM inference engine built from scratch with Python and PyTorch. The goal is to understand and implement the pieces hidden by high-level APIs such as `model.generate()`, progressing from a manual generation loop toward continuous batching, KV-cache management and paged attention.

It runs Qwen3, Qwen2/2.5, Llama and Mistral models on Apple Silicon (MPS) and NVIDIA GPUs (CUDA, with custom Triton kernels), and uses Hugging Face only for the tokenizer, configuration, reference model and pretrained weights.

New to the code? [docs/overview.md](docs/overview.md) explains how it fits together, what changed after v7 and how each kernel works; [docs/results.md](docs/results.md) has every measurement.

## Current features

- Custom RMSNorm, rotary embeddings, grouped-query self-attention, MLP and decoder layers
- Full custom transformer forward pass with Hugging Face weight loading
- Meta-device model construction and direct assignment of pretrained weights to avoid a second CPU weight copy
- Component and end-to-end parity tests against `Qwen/Qwen3-1.7B`
- Greedy decoding with EOS and maximum-length stopping
- Incremental text streaming through `asyncio.Queue`
- Waiting and running request queues
- Padded prefill batches and single-token decode batches
- Packed initial prefill for imbalanced requests up to 512 tokens, with length bucketing as the fallback
- Continuous batching with batch-size and token-budget limits, chunked prefill and cache-aware admission
- Recompute preemption when running requests need more KV-cache blocks
- Request cancellation and lifecycle tracking
- Bounded, time-limited summaries for completed requests
- Paged KV cache with per-request block tables, shared physical blocks and reference counts
- Complete-block prefix caching with chained hashes, longest-prefix lookup and LRU eviction of idle blocks
- Direct paged-cache reads during decode, integrated across the engine, model layers and grouped-query attention
- Batched cached decode for equal-length and mixed-length requests on the gather-plus-SDPA path
- Shared-KV-head single-request decode and a no-concatenation read for consecutive KV blocks
- Fused Q/K/V and gate/up projections (default; `fuse_projections=False` to disable)
- Joint Q/K RMSNorm and rotary embedding in one pass, SDPA prefill by default, and a mask-free causal SDPA path with grouped KV heads for each request's first prefill chunk
- Optional weight-only int8 quantization (`model_loader(..., quantize="int8")`, `benchmark.py --quantize int8`): per-output-channel scales and PyTorch's `_weight_int8pack_mm`, which halves weight memory and roughly 1.8x's batch-1 decode on MPS; it is lossy, so outputs can diverge from the fp16 reference
- Experimental int4 mode (`quantize="int4"`, MPS only): group-wise int4 decoder weights for 1-2 row decode steps, with an int8 copy for larger batches and prefill because MPS's int4 kernel is slow beyond a few rows; `lm_head` stays int8. About 25% faster than int8 at batch 1 but uses more memory than int8 and is noticeably lossy (perplexity about +22% on the test text), so it is off by default
- `quantize="int4lite"` (`--quantize int4lite`, MPS only; both int4 modes use a Metal matrix-vector kernel from `utils/metal_int4.py`, about 8 to 10% faster decode than Apple's int4 kernel, and fall back to Apple's kernel where `torch.mps.compile_shader` is missing): the same int4 decoder weights without the int8 copy, about half the weight memory (Qwen3-4B 7.1 to 3.4 GB, Qwen3-8B 6.2 GB, which fits a 16 GB Mac). Decode is as fast or faster; prefill is slower because the int4 kernel is a matrix-vector kernel (a 527-token prompt takes 8.5 s instead of 1.4 s, a 24-token one 0.65 s on the 8B). Use it when the model does not fit comfortably, or for chat with short prompts.

- CUDA path (measured on an H200, see [docs/results.md](docs/results.md)): tensor-core split-KV paged-attention Triton kernels that read per-request block tables on the device, one fused kernel for Q/K RMSNorm + rotary + KV write, fused residual-add + RMSNorm and SiLU*up kernels, CUDA-graph replay of the whole decode step per batch-size bucket, batched prefill (one cache scatter and one causal attention call per batch, including chunks that resume after a cached prefix), and a weight-only int8 matmul kernel for decode (`utils/paged_attention.py`, `utils/fused_ops.py`, `utils/quant_kernels.py`, `utils/cuda_graph.py`); pure-PyTorch references for every kernel keep the logic testable on CPU/MPS, and contexts beyond `paged_context_limit` fall back to the gather path. On Qwen3-1.7B/8B/14B it decodes at 0.88x to 1.17x of vLLM 0.11 and answers the first token faster at short prompts
- `benchmark_cuda.py`: Hugging Face vs this engine vs vLLM on identical token IDs, one process per library, with optional ablations and a kernel profile; also `bench_attention.py`/`bench_gemm.py` (kernel microbenchmarks), `bench_spec.py` (speculative decoding), `eval_quality.py` (WikiText-2 perplexity), `agreement_check.py` (scores greedy divergences against a float32 model) and `serve_bench.py` (open-loop load test of any OpenAI-compatible server); `chtc/` holds the HTCondor submit files and job script

Prefill writes each request's keys and values into blocks referenced by its block table. Later decode steps process only the newest token and read the previously cached history directly from those blocks. Finished and cancelled requests release their block references; complete, unreferenced prompt blocks remain cached until memory pressure evicts them.

## Project structure

```text
utils/
├── engine.py           # Run loop, request lifecycle, paged decode, prefix-cache bookkeeping
├── scheduler.py        # Continuous batching and token budgeting
├── request.py          # Request state and lifecycle
├── batch.py            # Prefill (padded and packed) and decode batch construction
├── model.py            # Decoder layer and complete transformer model
├── attention.py        # Grouped-query self-attention and its prefill/decode paths
├── layers.py           # RMSNorm, RoPE, MLP, int8 and int4 linear layers
├── kv_cache.py         # Paged KV cache and prefix-cache blocks
├── model_loader.py     # Streams Hugging Face weights in layer by layer
├── weights.py          # Memory-mapped safetensors reader
├── architecture.py     # Describes a Hugging Face model; refuses unsupported families
├── paged_attention.py  # Triton split-KV paged decode attention (CUDA)
├── fused_ops.py        # Triton add+RMSNorm, SiLU*up, Q/K norm + rotary + KV write (CUDA)
├── quant_kernels.py    # Triton int8 weight-only matmul (CUDA)
├── metal_int4.py       # Metal int4 matrix-vector kernel (MPS)
├── cuda_graph.py       # CUDA-graph replay of the decode step
├── prefix_attention.py # cuDNN / flash attention for long prompts
├── speculative.py      # Draft-model speculative decoding
├── sampling.py         # Temperature, top-k, top-p, seed
└── tool_calls.py       # Tool-call parsing for the chat server

server.py, web/         # OpenAI-compatible API and chat UI
benchmark*.py, bench_*.py, serve_bench.py, diag_*.py, eval_quality.py, agreement_check.py   # Benchmarks and diagnostics
chtc/                   # HTCondor submit files and the job script
tests/                  # Unit, kernel and Hugging Face parity tests
```

## Installation

Create a virtual environment and install the current dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch transformers safetensors pytest pytest-asyncio fastapi uvicorn
```

The first model-parity test run downloads `Qwen/Qwen3-1.7B` through Hugging Face unless it is already cached.

## Running the tests

Run the complete suite:

```bash
python -m pytest -q
```

Run only the fast scheduler, engine, batch and KV-cache tests:

```bash
python -m pytest -q tests/test_request.py tests/test_scheduler.py tests/test_batch.py tests/test_engine.py tests/test_kv_cache.py tests/test_cached_model.py
```

To run a sample prompt through the complete engine and measure its speed:

```bash
python benchmark.py --prompt "Explain what a KV cache does in one sentence." --max-new-tokens 32
```

The script reports model-loading time separately from generation time, along with time to first token and tokens per second. It runs on CPU when neither MPS nor CUDA is available; the CPU result will be much slower than a GPU result.
Use `--repeats 3` to report median generation, time-to-first-token and decode throughput without reloading each model. Each custom measurement uses a fresh engine so prefix-cache hits cannot affect the comparison. The benchmark also reports whether generated greedy token IDs match Hugging Face.

On MPS, use `--custom-dtype fp16` to benchmark both models in half precision. The benchmark prints each model's actual weight dtype and matches the Hugging Face dtype to the custom dtype by default. Use `--reference-dtype fp32` only when you intentionally want a cross-dtype comparison. The matrix command also reports allocated MPS model memory after loading:

```bash
python benchmark.py --matrix --custom-dtype fp16 --matrix-prompt-tokens 16,128 --matrix-output-tokens 32 --matrix-batch-sizes 1,2 --repeats 3
```

`--custom-dtype fp32` provides a matching full-precision baseline; the default `source` uses the dtype produced by the installed Transformers loader, which may be FP32 even if the checkpoint declares BF16. FP16 can change generated tokens, so compare output quality on your own prompts before using it as a default. For application code, pass `dtype=torch.float16` to `model_loader()` to select the same mode.

Q/K/V and gate/up projections are fused into one matmul each by default; `--no-fuse-projections` benchmarks the separate projections. The engine now packs initial mixed-length prefill chunks into one block-diagonal attention call when padding would otherwise add at least 50% extra token positions and the packed total is at most 512 tokens. Larger or resumed chunks use length bucketing. Pass `packed_prefill=False` or `prefill_bucketing=False` to disable either path. Compare padded, bucketed and packed modes with `python benchmark.py --mixed-prefill-tokens 16,128 --max-new-tokens 32 --repeats 3`.

RMSNorm uses PyTorch's native operation by default to reduce MPS dispatch overhead. Set `use_native=False` on an `RMSNorm` module to compare with the original explicit FP32-normalization implementation.

Qwen's ByteLevel tokenizer now streams decoded text incrementally, including UTF-8 characters that span tokens. Other tokenizer types retain the full-prefix decode fallback for correctness.

To inspect scheduling, prefill, decode and PyTorch operator costs, run:

```bash
python profile_engine.py --prompt "Explain what a KV cache does in one sentence." --max-new-tokens 32
```

The profiler also reports peak CUDA memory on CUDA devices. Profiling adds overhead, so use `benchmark.py` for timing comparisons.

On an Apple Silicon Mac, add `--mps-signposts` to `profile_engine.py` to record MPS operation signposts for Xcode Instruments. The profiler warms up on a separate engine instance, then profiles an uncached request on the same model. Keep the regular benchmark for throughput measurements.
The profiler also labels RMSNorm, paged-cache writes and reads, and direct paged decode attention separately. Their printed CPU total times include nested PyTorch operations; inspect MPS signposts for GPU dispatch timing.

The engine loop does not call `.item()`, `.cpu()` or print GPU tensors per token. Sampling converts one batch of selected token IDs to Python for stopping and streaming; this is an intentional device-to-host boundary. The benchmark synchronizes the device only at measurement boundaries.

Prefill uses PyTorch's scaled dot-product attention by default; `--no-sdpa` in `benchmark.py` selects the manual (eager) attention for comparison. Low-precision SDPA can differ slightly from the Hugging Face eager reference, which `agreement_check.py` scores against float32.
For decode attention, `--decode-attention gather_sdpa` selects a gather-plus-SDPA alternative. Use `--compare-decode-attention --repeats 3` to compare it with direct paged reads on one loaded custom model.
For a single request, this path shares each KV head across its query-head group instead of repeating cached K/V tensors. When the request's physical KV blocks are consecutive, the cache also returns a view instead of concatenating those blocks; fragmented or shared layouts keep the original fallback.
The gather-plus-SDPA decode path is now the default when `model_loader()` targets MPS. It matched Hugging Face greedy token IDs and reached 11.27 median decode tokens/s versus 9.93 for direct paged reads in a three-run test on one prompt. CPU keeps direct paged reads by default and CUDA uses the Triton paged kernel; `--decode-attention direct` overrides the MPS choice.

## Development status

The single-request model, custom transformer implementation, multi-request scheduler, paged KV cache, chunked prefill, prefix caching, speculative decoding, CUDA kernels and an OpenAI-compatible server (streaming, tool calling) are implemented. Everything is benchmarked against Hugging Face and vLLM on an H200 in [docs/results.md](docs/results.md): decode is 0.88x to 1.17x of vLLM, first-token time is level at short prompts and 0.6x to 0.9x at 16k to 32k tokens, and serving under load trails vLLM on time per token (each prefill step stalls decoding; two attempts to fix it did not help and were removed).

This repository is a learning project rather than a production-ready inference server. It runs on one GPU (no tensor parallelism), decodes greedily by default with optional sampling, and supports the decoder families listed below.


## Running the GPU comparison on CHTC

The job files follow the pattern of the working CS771 jobs (docker universe, input directories transferred directly, one results tarball back).

```bash
chtc/transfer_to_chtc.sh <user@submit-node>     # rsync the repo (skips .env, conversation.md, caches, tarballs)
# then, on the submit node, from the repo root:
condor_submit chtc/smoke.sub                    # minutes: GPU unit tests + a tiny Hugging Face / custom run + kernel profile
condor_submit chtc/bench.sub                    # full Hugging Face vs custom vs vLLM comparison (Qwen3-1.7B)
condor_submit chtc/bench_large.sub              # the same grid for Qwen3-8B and Qwen3-14B
condor_submit chtc/bench_spec.sub               # speculative decoding with a draft model (engine and vLLM)
condor_submit chtc/bench_quant.sub              # int8 weight-only: GEMM microbenchmark, perplexity, end-to-end
condor_submit chtc/bench_serve.sub              # Poisson-arrival load test: server.py vs vllm serve
condor_submit chtc/bench_long.sub               # 4k / 16k / 32k-token prompts
condor_submit chtc/bench_families.sub           # Qwen2.5, Llama 3.1, Mistral
condor_submit chtc/bench_serve_any80.sub        # the serving test on any 80 GB A100/H100 (only 5 H200 slots exist)
condor_submit chtc/bench_diag.sub               # long-context decode and prefill-attention diagnostics
condor_submit chtc/bench_prefillstep.sub        # where one prefill step's time goes (Python, launches, GPU)
# fetch results: chtc/fetch_results.sh <user@submit-node>
```

Jobs from the multi-model files write `llmserver_results_<tag>.tar.gz`. `STATUS.txt` starts with `code version:` (the `VERSION` file) so a stale sync is obvious.

Each job returns `llmserver_results.tar.gz` containing `results/STATUS.txt` (summary and tables), `gpu_tests.txt` (Triton and CUDA-graph unit tests), `bench/report.md`, `bench/profile.txt` (kernel profile) and raw JSON per library. vLLM is installed into its own virtualenv inside the job so its pinned PyTorch cannot affect the other two libraries. Run `python benchmark_cuda.py --help` for options; locally it also works on MPS/CPU for the Hugging Face and custom backends.

## Chat interface

`server.py` serves a ChatGPT-style web UI and an OpenAI-compatible API (`/v1/chat/completions`, streaming or not) from the engine:

```bash
python server.py --model Qwen/Qwen3-1.7B            # open http://127.0.0.1:8000
python server.py --model Qwen/Qwen3-1.7B --quantize int8 --max-context 8192
```

Under the text box, a toolbar switches between Qwen3 1.7B, Qwen3 4B and Llama 3.2 3B (the list is `MODEL_CATALOG` in `server.py`) and toggles Qwen3's thinking mode. Only one model fits in memory, so switching unloads the current one and loads the next (about 15 s for a cached model; a first use downloads it, and Llama needs `HF_TOKEN` with the license accepted). The KV cache is sized for `--max-batch-size` (default 2) full-length conversations; raise it only if you have the memory.

The UI (`web/index.html`, no build step) keeps conversations in the browser, streams tokens, shows tokens/s and time to first token, supports stop, regenerate, a system prompt, and Qwen3's optional thinking mode. Run it with the Python 3.12 environment (torch 2.14, transformers 4.56): under torch 2.11 + transformers 5.5 the output degenerates into repeated `!` and the server prints a warning. Decoding is greedy unless a request sets `temperature` above 0; `temperature`, `top_p`, `top_k` and `seed` then sample (`utils/sampling.py`), and the web UI sends 0.6 / 0.95 / 20 by default (Qwen's recommendation for thinking mode; set temperature 0 in Settings for greedy). Sampled requests use the gather decode path and skip speculative decoding and CUDA graphs. The API also supports tool calling: pass OpenAI-style `tools` and the model's call comes back as `tool_calls` with `finish_reason: "tool_calls"` (Hermes/Qwen `<tool_call>` blocks and Llama-style JSON replies are parsed; `tool_choice: "none"` disables it; streaming holds back the call text and sends it as one `tool_calls` delta); send tool results back as `role: "tool"` messages. See `utils/tool_calls.py`. Follow-up messages reuse the KV blocks of earlier turns through the engine's prefix cache. Run `tests/test_server.py` for the API tests (they use a stub engine).

## Supported models

The engine implements one decoder family (pre-norm layers, grouped-query attention, rotary embeddings, gated MLP, RMSNorm) with switches for what differs between models: Q/K normalization, which projections carry biases, the activation, and the rotary frequency schedule (default, linear, Llama-3 and YaRN scaling). `utils/architecture.py` reads these from the Hugging Face model and refuses anything else with a message.

| Verified against Hugging Face logits (`tests/test_architectures.py`) | Notes |
|---|---|
| Qwen3 (0.6B, 1.7B, 4B, ...) | Q/K norm |
| Qwen2 / Qwen2.5 | Q/K/V biases, no Q/K norm |
| Llama 1/2/3.x, SmolLM | including Llama-3 rope scaling and untied embeddings |
| Mistral (without sliding window) | |

Not supported: sliding-window attention, attention/logit soft-capping, partial rotary, dynamic or long-context RoPE, fused qkv/gate_up checkpoints (Phi-3) and families with extra norms or embedding scaling (Gemma). Unlisted families are refused unless you pass `allow_unverified=True` to `model_loader`; check their output yourself. Gated models (Llama) need `HF_TOKEN` and an accepted license.
