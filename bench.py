"""Fixed-work benchmark. Pass --prompt once per request for greedy inference."""

import argparse
import json
import time

import chat
import packed_ops
import torch
import unpack
from safetensors.torch import load
from streaming import Stream

from batch import Batch
from loader import install_mma_loader, make_reader
from packed import grouped, original


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


def run(model, head, ids, count, mode):
    if mode in ("native", "native_ref"):
        import native

        native.FastMatrix.reference_mode = mode == "native_ref"
    else:
        packed_ops.linear = grouped if mode == "grouped" else original
    batch, length = ids.shape
    limit = length + count
    torch.cuda.reset_peak_memory_stats()
    start = sync_time()
    if mode == "reference":
        stream = Stream(model, head, limit)

        def step(x):
            return head(stream._step(x)).argmax(-1)
        out = [step(ids)]
    else:
        b_obj = Batch(model, head, batch, limit)
        step = b_obj.step
        out = [b_obj.prefill(ids)]
    first = sync_time()
    for _ in range(count - 1):
        out.append(step(out[-1]))
    done = sync_time()
    prefill_s = first - start
    print(
        json.dumps(
            {
                "mode": mode,
                "batch": batch,
                "prompt": length,
                "output": count,
                "ttft_ms": round(1000 * prefill_s, 2),
                "prefill_tps": round(batch * length / prefill_s, 1),
                "decode_tps": round(batch * (count - 1) / (done - first), 2),
                "total_tps": round(batch * count / (done - start), 2),
                "peak_GB": round(torch.cuda.max_memory_allocated() / 1e9, 3),
            }
        )
    )
    return torch.cat(out, dim=1).tolist()


def read_weights(path, device="cpu"):
    # Avoid per-page file-backed CUDA copies on unified memory.
    return {k: v.to(device) for k, v in load(path.read_bytes()).items()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--two-bit", action="store_true")
    layout.add_argument("--native-batch", action="store_true")
    parser.add_argument("--prefill-prec", choices=["fp4", "fp8", "bf16"], default="fp4")
    parser.add_argument("--prompt", action="append")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 4, 8, 16])
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    tokenizer = chat.AutoTokenizer.from_pretrained("/model", local_files_only=True)
    prompts = args.prompt or ["List the first 50 prime numbers."]
    rows = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=True,
            return_dict=False,
            reasoning_strength="low",
            add_generation_prompt=True,
        )
        for p in prompts
    ]
    if len(set(map(len, rows))) != 1:
        parser.error("prompts must have equal token counts")
    batches = [len(rows)] if args.prompt else args.batches
    if not (
        2 <= args.tokens
        and len(rows[0]) + args.tokens <= 131072
        and min(batches) >= 1
        and max(batches) <= 16
        and args.repeat >= 1
    ):
        parser.error("require 2+ tokens, total length <=131072, batch 1..16, repeat >=1")
    ids = torch.tensor(rows, device="cuda")
    print("Loading packed weights", flush=True)
    engine = "native" if args.native_batch else "grouped"
    start = sync_time()
    if args.native_batch:
        import native

        native.FastMatrix.prefill_prec = args.prefill_prec
        native.build()
        install_mma_loader(chat, unpack)
        model, head = chat.load()
        head = native.install_fast_matrices(model, head, chat)
    else:
        chat.load_file = unpack.load_file = make_reader() if args.two_bit else read_weights
        model, head = chat.load()
    print("load_seconds", round(sync_time() - start, 2))
    if not args.prompt:
        # Distinct inputs expose lane swaps and cache leakage.
        pair = ids.repeat(2, 1)
        pair[1, 1] = tokenizer.encode("Hello", add_special_tokens=False)[0]
        reference = "native_ref" if args.native_batch else ("grouped" if args.two_bit else "reference")
        refs = [run(model, head, x[None], 4, reference)[0] for x in pair]
    if args.prompt:
        for row in run(model, head, ids, args.tokens, engine):
            end = next(
                (i for i, t in enumerate(row) if t in (200001, 200008)), len(row)
            )
            print(tokenizer.decode(row[:end]))
        return
    if run(model, head, pair, 4, engine) != refs:
        raise RuntimeError("greedy batch differs from independent reference runs")
    print("paired reference check passed")
    for b in batches:
        inputs = ids.expand(b, -1).contiguous()
        for mode in ["reference", engine] if b == 1 and not (args.native_batch or args.two_bit) else [engine]:
            print("warmup")
            run(model, head, inputs, 2, mode)
            for _ in range(args.repeat):
                result = run(model, head, inputs, args.tokens, mode)
                check = min(4, args.tokens)
                if result[0][:check] != refs[0][:check]:
                    raise RuntimeError("benchmark prefix differs from reference")
                if not all(row == result[0] for row in result):
                    raise RuntimeError("identical prompts yielded different rows")
                print(tokenizer.decode(result[0][:16]))


if __name__ == "__main__":
    main()
