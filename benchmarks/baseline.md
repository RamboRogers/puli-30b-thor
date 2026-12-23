# Previous 2K runner

These historical runs used the [previous code](https://github.com/RamboRogers/puli-30b-thor/tree/d4c8dbd).

## How prefill scales with prompt length

A separate single-stream run repeated and truncated the tokenized prime prompt to each exact length. DFlash 2 was loaded with NVFP4 and target hidden-state capture enabled. Each trial built a fresh KV cache and stopped at the first prediction. The longest input leaves one slot in the 2,048-token window. Each row shows the median of three trials after one warmup. [Raw measurements](prefill.jsonl)

| Input tokens | Effective prefill tok/s | First token (ms) |
|---:|---:|---:|
| 64 | 81.10 | 789.14 |
| 256 | 300.60 | 851.64 |
| 512 | 523.15 | 978.68 |
| 1,024 | 683.18 | 1,498.87 |
| 2,047 | 953.28 | 2,147.32 |

## Single-stream rerun • December 23, 2026

“List the first 50 prime numbers.” With low reasoning and the chat template, that gives 64 input tokens. Each mode generated 64 tokens per run after one warmup. The table reports medians of three runs per mode. [Timed samples](prime.jsonl)

| Mode | Prefill tok/s | First token (ms) | Decode tok/s | End-to-end output tok/s |
|---|---:|---:|---:|---:|
| Native greedy | 82.79 | 773.05 | 19.03 | 15.67 |
| DFlash 2 · NVFP4 · 15 guesses | 81.18 | 788.42 | 107.19 | 46.51 |

The draft model stayed loaded in both modes. PyTorch reported 11.24 GB peak allocated across the run. All 64 output tokens matched greedy in each trial. The expanded BF16 check covers the first eight.

**Effective prefill** divides input tokens by elapsed time through the first prediction, including cache setup and the output head. CUDA synchronization brackets the measurement. Model loading, repacking and tokenization are excluded. Decode counts the remaining 63 tokens. End-to-end output counts all 64 including first-token time. Speculation speeds up decoding after prefill, so the 5.63× decode gain translates to 2.97× overall on this prompt.

## SM110a Tensor Core results on 2026-12-23

On Jetson Thor using the 64-token prime-list prompt, low reasoning, greedy decoding, one warmup, and one timed 64-token output. The benchmark checks all 64 tokens against native greedy and the first eight against expanded BF16. Load and repack took 7.01 seconds in the prefill sweep and 97.03 seconds in the decode rerun. Throughput excludes startup.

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
