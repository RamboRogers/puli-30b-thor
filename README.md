# Puli 30B on NVIDIA Jetson Thor

**[Matthew Rogers](https://github.com/RamboRogers) · [@matthewrogers on X](https://x.com/matthewrogers)**

Run [LoyalAI’s ternary Puli 30B](https://huggingface.co/LoyalAI/Loyal-Puli-30B/tree/4050012f91e3fb088446b4938b4fbb3553564bc0) locally on Jetson Thor. The CUDA kernels read packed 2-bit weights and unpack them inside GPU registers for Blackwell BF16 Tensor Cores. A small NVFP4 draft model proposes several tokens at once. Puli checks them in one pass and keeps the matching prefix.

![Jetson Thor benchmark by Matthew Rogers](benchmarks/thor.png)

**Prompt choice matters.** In the original sweep, the predictable prime list reached **108.32 decode tok/s** with 15 guesses. On a technical explanation with seven guesses, the same engine produced **49.02 decode tok/s**. Those runs differed in prompt, output length and draft width. See the acceptance counts below.

## Run it

Tested on Jetson Thor (SM110a), L4T R39.2.2, Docker with the NVIDIA runtime and at least 20 GiB of available unified memory. The ARM64 image supplies CUDA 13.2, PyTorch 2.14.0, Triton 3.8 and Transformers 5.24.1. The scripts compile kernels at startup and run directly in Python without starting a server.

```bash
git clone https://github.com/RamboRogers/puli-30b-thor.git
cd puli-30b-thor
bash run.sh fetch
bash fetch-draft.sh

# Generate a response
bash run.sh --draft --draft-fp4 --guesses 7 --tokens 128 \
  --prompt 'Explain how Blackwell Tensor Cores accelerate low-bit matrix multiplication in large language models, covering memory bandwidth, register decoding, and speculative verification.'

# Compare native greedy and speculative decoding on the prime list
bash run.sh --draft --draft-fp4 --guesses 15 --tokens 64 --repeat 3

# Measure prefill at fixed input lengths
bash run.sh --draft --draft-fp4 --prefill 64 256 512 1024 2047 --repeat 3

# Sweep draft widths or measure aggregate throughput without a drafter
bash run.sh --draft --draft-fp4 --sweep --tokens 64
bash run.sh --native-batch --batches 4 8 16 --tokens 16 --repeat 1
```

For target-only inference skip the draft download and use `bash run.sh --native --tokens 64`. Keep prompt and output within 2,048 tokens combined.

The fetch scripts download model files and upstream Python code to `~/thor-hf-cache`. Review the upstream code and model terms before use. The launcher checks the target manifest (including a separate pinned hash for the updated README) and the draft config and weights. Inference uses read-only mounts and disabled networking. Use `docker stop puli-bench` to stop a run.

Tested image tag `vllm/vllm-openai:qwen4-arm64-cu132` • digest `sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67`.

## How prefill scales with prompt length

A separate single-stream run repeated and truncated the tokenized prime prompt to each exact length. DFlash 2 was loaded with NVFP4 and target hidden-state capture enabled. Each trial built a fresh KV cache and stopped at the first prediction. The longest input leaves one slot in the 2,048-token window. Each row shows the median of three trials after one warmup. [Raw measurements](benchmarks/prefill.jsonl)

| Input tokens | Effective prefill tok/s | First token (ms) |
|---:|---:|---:|
| 64 | 81.10 | 789.14 |
| 256 | 300.60 | 851.64 |
| 512 | 523.15 | 978.68 |
| 1,024 | 683.18 | 1,498.87 |
| 2,047 | 953.28 | 2,147.32 |

## Single-stream rerun • December 23, 2026

“List the first 50 prime numbers.” With low reasoning and the chat template, that gives 64 input tokens. Each mode generated 64 tokens per run after one warmup. The table reports medians of three runs per mode. [Timed samples](benchmarks/prime.jsonl)

| Mode | Prefill tok/s | First token (ms) | Decode tok/s | End-to-end output tok/s |
|---|---:|---:|---:|---:|
| Native greedy | 82.79 | 773.05 | 19.03 | 15.67 |
| DFlash 2 · NVFP4 · 15 guesses | 81.18 | 788.42 | 107.19 | 46.51 |

The draft model stayed loaded in both modes. PyTorch reported 11.24 GB peak allocated across the run. All 64 output tokens matched greedy in each trial. The expanded BF16 check covers the first eight.

**Effective prefill** divides input tokens by elapsed time through the first prediction, including cache setup and the output head. CUDA synchronization brackets the measurement. Model loading, repacking and tokenization are excluded. Decode counts the remaining 63 tokens. End-to-end output counts all 64 including first-token time. Speculation speeds up decoding after prefill, so the 5.63× decode gain translates to 2.97× overall on this prompt.

## SM110a Tensor Core kernels and speculative decoding

Use `--native` for a single greedy stream, `--draft` (optionally with `--draft-fp4`) for one speculative stream, or `--native-batch` for independent equal-length rows. The original Triton runner remains available without these flags. All modes use the same 2,048-token window.

### Architecture (Blackwell `sm_110a`)

- **Fused 2-bit ternary register decode + BF16 Tensor Core MMA (`native.cu`, `repack.c`)**: Weights stay 2-bit packed in DRAM (`Q_mma` 16×128 warp tiles, coalesced 128-bit `ld.global.cs.v4.u32` loads + coalesced 64-byte `Meta` tiles). Each lane decodes 2-bit trits directly to BF16 (`{-1, 0, +1}`) in registers using a 9-instruction `LOP3` + `fma.rn.bf16x2` / `sub.rn.bf16x2` sequence and executes `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`. Per-16 gains and per-128 log-scales remain in FP32 with zero activation quantization. On Thor's 20 SMs (~250 GB/s DRAM ceiling), this achieves **~220 GB/s** (`0.168–0.171 ms` for `19968×6656` across `B=1..8`, **1.77× faster** than materialized CUTLASS NVFP4 at `0.299 ms` and **half the weight RAM**).
- **Why fused 2-bit -> BF16 MMA beats materialized NVFP4 for ternary weights**: Materializing ternary weights as NVFP4 (`e2m1` + `ue4m3` per-16 scales) doubles weight bandwidth (`4.5` vs `2.25` bits/weight, `74.8 MB` vs `37.4 MB` per MLP projection), adds ~7 GB RAM, quantizes BF16 activations to 4-bit, and loses scale precision in `ue4m3` (3 mantissa bits). Keeping 2-bit weights in DRAM and decoding on the fly into BF16 Tensor Cores preserves exact greedy parity while cutting DRAM traffic in half.
- **Native 4-bit Tensor Core MMA (`lm_head`, `k_proj`, `v_proj`)**: Repacks 4-bit unsigned weights into 16×64 MMA tiles and decodes `(nibble - 7.5)` losslessly to BF16 (`(64 + v) - 71.5`) via `LOP3` + `sub.rn.bf16x2`. On `lm_head` (`202048×6656`, 714 MB), this hits **243 GB/s (`2.93 ms` for `B=1..4`)**, eliminating the previous 37 ms (`B=3` draft) and 16 ms (`B=4` verify) Triton fallbacks.
- **Fused `(x * d)` + 512-point Walsh-Hadamard Transform -> `X_pack`**: Replaces 417 per-step FP32 `512×512` Hadamard matmuls with a single warp-shuffle WHT kernel (`~10 us` per call) that writes activations directly into coalesced MMA `B`-operand layout (`X_pack`).
- **Pre-fused protected INT8 `v_proj` + fused `F.rms_norm`**: The 18 protected `256×6656` INT8 `v_proj` layers (~61 MB total) are pre-fused with WHT-512 and `d` into BF16 at load time (`~6 us` cuBLAS), and Python-looped `MuseGlimmerRMSNorm` layers use fused `F.rms_norm`.
- **DFlash 2 drafter (`draft.py`, `--draft-fp4`)**: Requires [Z Lab's DFlash 2 checkpoint](https://huggingface.co/z-lab/Muse-Glimmer-30B-DFlash2/tree/b54ffdd11fa9cfe2af370012e5763d492c904128) (`bash fetch-draft.sh` once). Supports `--guesses` from `1` to `15` (full `block_size=16`) in one target verification pass. Optional `--draft-fp4` quantizes the 5.1 GB BF16 draft linear weights to NVFP4 (`vllm._custom_ops.cutlass_scaled_fp4_mm`) at load time, cutting draft latency from ~27 ms to ~12.5 ms and peak memory from 14.4 GB to 11.2 GB with greedy output matching in this test.

In generation benchmarks without a custom prompt, `--draft` compares every generated token to a native greedy run and checks the first eight against an exact expanded BF16 reference (`FastMatrix.reference_mode`). Run `python3 test_repack.py` for CPU packing tests covering both legacy 2-bit and SM110a MMA tile layouts.

## SM110a Tensor Core results on 2026-12-23

On Jetson Thor with two other models resident, using the 64-token prime-list prompt, low reasoning, greedy decoding, one warmup, and one timed 64-token output. The benchmark checks all 64 tokens against native greedy and the first eight against expanded BF16. Load and repack took 7.01 seconds in the prefill sweep and 97.03 seconds in the decode rerun. Throughput excludes startup.

### DFlash 2 with NVFP4 drafter (`--draft --draft-fp4 --sweep --tokens 64`, 11.24 GB peak)

| Guesses | Accepted / proposed | Target steps | Draft ms | Verify ms | Decode tok/s | Including prefill tok/s |
|---|---:|---:|---:|---:|---:|---:|
| None (`0`) | — | 63 | — | 53.6 | 18.66 | 15.42 |
| 3 | 46 / 51 (90.2%) | 17 | 12.24 | 55.17 | **54.86** | 33.02 |
| 5 | 49 / 66 (74.2%) | 14 | 12.50 | 55.42 | **66.11** | 36.72 |
| 7 | 53 / 70 (75.7%) | 10 | 12.59 | 56.31 | **91.25** | 43.25 |
| 11 | 54 / 95 (56.8%) | 9 | 12.86 | 66.77 | **87.73** | 42.43 |
| 15 | 56 / 105 (53.3%) | 7 | 13.22 | 69.73 | **108.32** | 46.66 |

### DFlash 2 with BF16 drafter (`--draft --sweep --tokens 64`, 14.39 GB peak)

| Guesses | Accepted / proposed | Target steps | Draft ms | Verify ms | Decode tok/s | Including prefill tok/s |
|---|---:|---:|---:|---:|---:|---:|
| None (`0`) | — | 63 | — | 53.9 | 18.54 | 14.57 |
| 3 | 46 / 51 (90.2%) | 17 | 27.21 | 56.64 | 44.04 | 28.81 |
| 5 | 49 / 66 (74.2%) | 14 | 27.24 | 56.73 | 53.39 | 32.48 |
| 7 | 52 / 77 (67.5%) | 11 | 27.41 | 57.69 | 67.05 | 36.99 |
| 11 | 55 / 84 (65.5%) | 8 | 27.62 | 68.33 | 81.77 | 40.99 |
| 15 | 55 / 120 (45.8%) | 8 | 27.64 | 71.49 | 79.20 | 40.40 |

### Non-repetitive technical prose check (`--tokens 128`, 83-token prompt, `guesses=7`)

Prompt: *"Explain how Blackwell Tensor Cores accelerate low-bit matrix multiplication in large language models, covering memory bandwidth, register decoding, and speculative verification."* Both runs generated the exact same 128 tokens.

| Draft precision | Accepted / proposed | Target steps | Draft ms | Verify ms | Decode tok/s | Total tok/s | Peak GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| NVFP4 (`--draft-fp4`) | 92 / 245 (37.6%, 3.63 tok/step) | 35 | 15.43 | 57.71 | **49.02** | 35.50 | 10.81 |
| BF16 (`--draft`) | 88 / 273 (32.2%, 3.26 tok/step) | 39 | 32.35 | 58.57 | 35.48 | 25.08 | 14.41 |

### Standalone native batch throughput (`--native-batch --batches 4 8 16 --tokens 16 --repeat 1`)

The paired two-row reference check passed. Each row has 64 input tokens. Aggregate prefill equals the total input tokens across all rows divided by time to first token. These rates combine concurrent requests.

| Batch | First token (ms) | Aggregate prefill tok/s | Decode tok/s | Total tok/s | Peak GB |
|---:|---:|---:|---:|---:|---:|
| 4 | 851.5 | 300.65 | **74.94** | 38.74 | 8.861 |
| 8 | 981.5 | 521.65 | **146.87** | 71.17 | 8.917 |
| 16 | 1506.5 | 679.72 | **234.74** | 101.23 | 9.027 |

## Credits

Built by [Matthew Rogers](https://x.com/matthewrogers) for Jetson Thor. Thanks to [LoyalAI](https://huggingface.co/LoyalAI/Loyal-Puli-30B) for the target and runtime and [Z Lab](https://huggingface.co/z-lab/Muse-Glimmer-30B-DFlash2) for DFlash 2. The adapted draft implementation retains Z Lab’s MIT notice in `draft.py`. Both checkpoints are downloaded separately under their upstream terms.
