# Puli 30B on NVIDIA Jetson Thor

**[Matthew Rogers](https://github.com/RamboRogers) · [@matthewrogers on X](https://x.com/matthewrogers)**

Run [LoyalAI’s Puli 30B](https://huggingface.co/LoyalAI/Loyal-Puli-30B/tree/4050012f91e3fb088446b4938b4fbb3553564bc0) locally on Jetson AGX Thor. The updated runner processes **1,937.4 input tokens/s at 1,024 tokens**, up from 683.2 on the same prompt length. It supports **131,072 tokens** of combined input and output.

![Puli on Thor. Prefill peaks at 1,937 tokens per second and reaches 1,204.5 at 131,071 inputs.](benchmarks/thor.png)

At the longest input, the first prediction took 108.8 seconds and peak allocated GPU memory reached 13.06 GB. On a separate 64-token prime-list prompt, DFlash 2 delivered **108.78 decode tok/s** and **78.60 output tok/s including prefill**. Speculative speed depends on how often Puli accepts the draft.

## Quick start

Tested on Jetson AGX Thor (SM110a), L4T R39.2.2, Docker with the NVIDIA runtime and at least 20 GiB of available unified memory. The pinned ARM64 image supplies CUDA 13.2, PyTorch 2.14.0, Triton 3.8 and Transformers 5.24.1.

```bash
git clone https://github.com/RamboRogers/puli-30b-thor.git
cd puli-30b-thor
bash run.sh fetch
bash fetch-draft.sh

# Generate a response
bash run.sh --draft --draft-fp4 --guesses 7 --tokens 128 \
  --prompt 'Explain how Blackwell Tensor Cores accelerate low-bit matrix multiplication in large language models, covering memory bandwidth, register decoding, and speculative verification.'

```

For target-only inference, skip the draft download and run `bash run.sh --native --tokens 64`. The fetch scripts download weights and upstream Python code into `~/thor-hf-cache`. Review the upstream terms and code before use. The scripts verify pinned hashes and mount code and checkpoints read-only. Offline runs disable container networking.

## Local chat API

After fetching both checkpoints, run `bash run.sh serve`. Docker publishes the OpenAI-compatible endpoint on loopback only. It accepts text and function calls, processes one generation at a time, and buffers the answer before sending the content in streaming mode. Run this in another terminal once startup completes.

```bash
curl http://127.0.0.1:8011/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"puli-30b","messages":[{"role":"user","content":"What is a ternary weight?"}],"max_tokens":512}'
```

Stop the server with `docker stop puli-chat` before running benchmarks to free its memory.

## Reproduce the benchmarks

```bash
bash run.sh --draft --draft-fp4 --prefill-prec fp4 \
  --prefill 64 256 512 1024 2048 4096 8192 16384 32768 65536 131071
bash run.sh --draft --draft-fp4 --guesses 7 --prefill-prec fp4 \
  --context-sweep 4096 16384 65536 131072 --tokens 128
bash run.sh --draft --draft-fp4 --sweep --tokens 64
```

## Prefill scaling · December 23, 2026

The runner repeats and trims the tokenized prime prompt to each input length. Effective prefill divides input tokens by the time through the first prediction, including cache setup and excluding loading and tokenization. Each length starts with a warmup. The final row leaves room for one prediction. The previous runner stopped at 2,047 input tokens.

[Chart data](benchmarks/prefill.csv) · [Previous results and raw samples](benchmarks/baseline.md)

| Prompt tokens | Previous BF16 expand tok/s | **New SM110a fused + NVFP4 tok/s** | Speedup | First token (ms) | Peak GB |
|---:|---:|---:|---:|---:|---:|
| 64 | 81.1 | **269.6** | **3.32×** | 237.4 | 10.50 |
| 256 | 300.6 | **1,120.3** | **3.73×** | 228.5 | 10.64 |
| 512 | 523.2 | **1,744.1** | **3.33×** | 293.6 | 10.72 |
| 1,024 | 683.2 | **1,937.4** | **2.84×** | 528.6 | 10.87 |
| 2,048 | 953.3 *(2,047)* | **1,913.9** | **2.01×** | 1,070.1 | 11.22 |
| 4,096 | *(2K cap)* | **1,872.0** | — | 2,188.1 | 11.30 |
| 8,192 | *(2K cap)* | **1,823.2** | — | 4,493.2 | 11.30 |
| 16,384 | *(2K cap)* | **1,755.6** | — | 9,332.5 | 11.41 |
| 32,768 | *(2K cap)* | **1,645.0** | — | 19,919.6 | 11.70 |
| 65,536 | *(2K cap)* | **1,467.5** | — | 44,659.0 | 12.15 |
| 131,071 | *(2K cap)* | **1,204.5** | — | 108,819.8 | 13.06 |

## Long-context retrieval

Puli returned the code hidden near the midpoint in all four synthetic prompts. Repeated text tokenizes differently when joined, so the actual prompt counts are below the requested targets. These tests used seven guesses per step.

| Target context | Actual prompt | Needle retrieved | Prefill tok/s | DFlash 2 decode tok/s | Draft / Verify ms | Peak GB |
|---:|---:|:---:|---:|---:|---:|---:|
| 4K | 3,957 | **PASS** | 1,853.8 | **58.87** | 15.1 / 64.2 | 11.40 |
| 16K | 15,861 | **PASS** | 1,466.9 *(1,755.6 idle)* | 24.59 *(contended)* | 32.2 / 139.4 | 11.48 |
| 64K | 63,477 | **PASS** | 1,117.8 *(1,467.5 idle)* | **34.28** | 14.8 / 109.4 | 12.26 |
| 128K | 125,942 | **PASS** | **1,210.6** | **23.00** | 13.3 / 143.2 | 13.00 |

## Single-stream decode

The prompt “List the first 50 prime numbers.” produces 64 input tokens with the chat template. Each run generated 64 tokens. At 15 guesses the time to first token fell from 788.42 ms to 235.0 ms. The separate prefill sweep measured 237.4 ms at the same length.

| Guesses | Accepted / proposed | TTFT (ms) | Decode tok/s | **End-to-end tok/s (incl. prefill)** |
|---|---:|---:|---:|---:|
| None (`0`) | — | 234.6 | 18.95 | 17.98 |
| 3 | 45 / 54 | 234.8 | 52.02 | 44.26 |
| 5 | 49 / 66 | 234.9 | 66.63 | 54.22 |
| 7 | 52 / 70 | 234.6 | 84.94 | 65.55 |
| 11 | 55 / 84 | 234.9 | 99.21 | 73.57 |
| 15 | 56 / 105 | 235.0 | **108.78** | **78.60** |

All 64 tokens matched native greedy output in this sweep. The expanded BF16 reference check covers the first eight tokens. This short-prompt check does not establish BF16 parity for quantized long prompts.

## How the kernels work

- **Short inputs and decode.** For up to 128 rows the SM110a kernels unpack 2-bit ternary weights in registers and use BF16 Tensor Core operations. The output head uses packed 4-bit weights.
- **Long prefill.** The runner fuses the 512-point Walsh–Hadamard transform with NVFP4 conversion for eligible ternary projections. Vectorized RMSNorm and chunked prefill reduce memory traffic. Compare `--prefill-prec fp4` (default) with `fp8` or `bf16`. The default chunk size is 2,048 tokens.
- **Hybrid cache.** 39 layers use a sliding window of 2,048 tokens. The other 13 attend to the full context. The DFlash 2 draft model uses a rolling cache with 4,096 slots.
- **Speculative decoding.** [Z Lab’s DFlash 2 checkpoint](https://huggingface.co/z-lab/Muse-Glimmer-30B-DFlash2/tree/b54ffdd11fa9cfe2af370012e5763d492c904128) proposes up to 15 tokens. Puli verifies them in one pass and keeps the matching prefix. Use `--draft` for BF16 draft weights or add `--draft-fp4` for NVFP4.

Run `python3 test_repack.py` and `python3 -m unittest test_protocol` for CPU checks.

## Credits

Built by [Matthew Rogers](https://x.com/matthewrogers) for Jetson Thor. Thanks to [LoyalAI](https://huggingface.co/LoyalAI/Loyal-Puli-30B) for the target and runtime and [Z Lab](https://huggingface.co/z-lab/Muse-Glimmer-30B-DFlash2) for DFlash 2. The adapted draft implementation retains Z Lab’s MIT notice in `draft.py`. Both checkpoints are downloaded separately under their upstream terms.
