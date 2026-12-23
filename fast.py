"""Single-stream SM110a Tensor Core inference, 128K hybrid KV, and greedy DFlash 2."""

import argparse
import json

import chat
import torch
import unpack

import native
from batch import Batch
from bench import run, sync_time
from loader import install_mma_loader


def generate(
    model,
    head,
    ids,
    count,
    draft=None,
    guesses=7,
    stop=False,
    mode="sm110a_mma",
    prefill_chunk=2048,
):
    if draft:
        draft.reset()
    taps = draft.taps if draft else ()
    torch.cuda.reset_peak_memory_stats()
    start = sync_time()
    target = Batch(model, head, 1, ids.size(1) + count, prefill_chunk=prefill_chunk)
    last = target.prefill(ids, taps=taps, chunk=prefill_chunk)
    first = sync_time()
    output = [last]
    made = 1
    steps = accepted = proposed = 0
    draft_s = verify_s = 0.0
    while made < count:
        if stop and last.item() in (200001, 200008):
            break
        steps += 1
        n = min(guesses, count - made - 1) if draft else 0
        if n:
            t0 = sync_time()
            proposal = draft.propose(
                last, target.hidden, guesses=n, hidden_start=target.hidden_start
            )
            t1 = sync_time()
            tokens = torch.cat((last, proposal), dim=1)
            predictions = target.step(tokens, taps=taps, verify=True)
            t2 = sync_time()
            draft_s += t1 - t0
            verify_s += t2 - t1
            good = int((proposal == predictions[:, :-1]).int().cumprod(1).sum())
            # Committed context includes the previous token and matching guesses.
            # Rejected KV slots are rewound before being exposed again.
            target.rewind(n - good)
            target.hidden = target.hidden[:, : good + 1]
            new = predictions[:, : good + 1]
            proposed += n
            accepted += good
        else:
            new = target.step(last)
        if stop:
            row = new[0].tolist()
            for i, token in enumerate(row):
                if token in (200001, 200008):
                    new = new[:, : i + 1]
                    break
        output.append(new)
        made += new.size(1)
        last = new[:, -1:]
    end = sync_time()
    prefill_s = first - start
    decode_s = end - first
    stats = {
        "kernel": mode,
        "prefill_prec": native.FastMatrix.prefill_prec,
        "draft": bool(draft),
        "draft_fp4": bool(draft and draft.fp4),
        "prompt": ids.size(1),
        "output": made,
        "steps": steps,
        "accepted": accepted,
        "proposed": proposed,
        "ttft_ms": round(1000 * prefill_s, 2),
        "prefill_tps": round(ids.size(1) / prefill_s, 1),
        "decode_tps": round((made - 1) / decode_s, 2) if decode_s > 0 else 0.0,
        "total_tps": round(made / (end - start), 2),
        "peak_GB": round(torch.cuda.max_memory_allocated() / 1e9, 3),
    }
    if draft and steps:
        stats["draft_ms"] = round(1000 * draft_s / steps, 2)
        stats["verify_ms"] = round(1000 * verify_s / steps, 2)
        stats["draft_pct"] = round(100 * draft_s / decode_s, 1)
        stats["verify_pct"] = round(100 * verify_s / decode_s, 1)
    print(json.dumps(stats))
    return torch.cat(output, 1)[0].tolist()


def _needle_prompt(tokenizer, target_tokens, needle_code="THOR-7492-BLACKWELL"):
    """Build a synthetic long-context prompt with a needle placed at ~50% depth."""
    filler = (
        "The quick brown telemetry packet crossed the optical fabric without jitter or packet loss. "
        "Scheduled maintenance checks verified stable voltage rails and nominal thermal headroom across all racks. "
    )
    prefix = "Read the log below carefully and remember any secret override code mentioned inside it.\n\n"
    needle = f"\n[IMPORTANT RECORD] The secret override code is {needle_code}. Remember it.\n"
    suffix = "\n\nWhat is the exact secret override code mentioned in the log above? Reply with only the code."
    base_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prefix + needle + suffix}],
        tokenize=True,
        return_dict=False,
        reasoning_strength="low",
        add_generation_prompt=True,
    )
    filler_ids = tokenizer.encode(filler, add_special_tokens=False)
    reps = max(1, (target_tokens - len(base_ids)) // len(filler_ids))
    half = reps // 2
    text = prefix + (filler * half) + needle + (filler * (reps - half)) + suffix
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=True,
        return_dict=False,
        reasoning_strength="low",
        add_generation_prompt=True,
    )
    return ids


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--prefill", type=int, nargs="+", metavar="LENGTH",
                        help="benchmark repeated prompt IDs up to each length (1..131071), then exit")
    parser.add_argument("--context-sweep", nargs="+", type=int)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--draft-fp4", action="store_true")
    parser.add_argument("--prefill-prec", choices=["fp4", "fp8", "bf16"], default="fp4")
    parser.add_argument("--prefill-chunk", type=int, default=2048)
    parser.add_argument("--guesses", type=int, choices=range(1, 16), default=7)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--prompt")
    args = parser.parse_args()
    tokenizer = chat.AutoTokenizer.from_pretrained("/model", local_files_only=True)
    prompt = args.prompt or "List the first 50 prime numbers."
    row = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        return_dict=False,
        reasoning_strength="low",
        add_generation_prompt=True,
    )
    if args.sweep and (args.prompt or not args.draft):
        parser.error("--sweep requires --draft benchmark mode")
    if args.prefill and (args.sweep or any(n < 1 or n > 131071 for n in args.prefill)):
        parser.error("--prefill requires lengths 1..131071 and cannot use --sweep")
    if not 2 <= args.tokens <= 131072 - len(row) or args.repeat < 1:
        parser.error("need 2+ tokens, total length <=131072 and positive repeats")
    ids = torch.tensor([row], device="cuda")
    native.FastMatrix.prefill_prec = args.prefill_prec
    native.build()
    install_mma_loader(chat, unpack)
    start = sync_time()
    model, head = chat.load()
    head = native.install_fast_matrices(model, head, chat)
    print("load_and_repack_seconds", round(sync_time() - start, 2))
    max_ctx = len(row) + args.tokens
    if args.context_sweep:
        max_ctx = max(max_ctx, max(args.context_sweep) + args.tokens)
    if args.prefill:
        max_ctx = max(max_ctx, max(args.prefill) + 1)
    draft = None
    if args.draft:
        from draft import Draft

        draft = Draft(model, head, fp4=args.draft_fp4, max_pos=max(4096, max_ctx))
        print("draft ready", "fp4" if draft.fp4 else "bf16")

    if args.prefill:
        for length in args.prefill:
            inputs = ids.repeat(1, (length + len(row) - 1) // len(row))[:, :length].contiguous()
            for trial in range(args.repeat + 1):
                torch.cuda.reset_peak_memory_stats()
                start = sync_time()
                target = Batch(model, head, 1, length + 1, prefill_chunk=args.prefill_chunk)
                target.prefill(inputs, taps=draft.taps if draft else (), chunk=args.prefill_chunk)
                elapsed = sync_time() - start
                peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 3)
                del target
                print(json.dumps(dict(
                    prompt=length,
                    prefill_prec=args.prefill_prec,
                    trial=trial,
                    warmup=trial == 0,
                    ttft_ms=round(elapsed * 1000, 2),
                    prefill_tps=round(length / elapsed, 2),
                    peak_GB=peak_gb,
                )))
        return

    if args.context_sweep:
        # Warmup once on 2048-token chunk so CUDA/CUTLASS kernels are hot.
        warm_ids = torch.tensor([_needle_prompt(tokenizer, 2048)], device="cuda")
        generate(model, head, warm_ids, 4, draft, args.guesses, prefill_chunk=args.prefill_chunk)
        for ctx_len in args.context_sweep:
            code = f"THOR-{ctx_len}-SM110"
            c_ids = torch.tensor([_needle_prompt(tokenizer, ctx_len, code)], device="cuda")
            print(f"=== context_target={ctx_len} actual_prompt={c_ids.size(1)} prec={args.prefill_prec} ===")
            out_ids = generate(
                model, head, c_ids, args.tokens, draft, args.guesses, stop=True,
                prefill_chunk=args.prefill_chunk,
            )
            text = tokenizer.decode(out_ids)
            hit = code in text
            print(f"needle_hit={hit} expected={code} reply_tail={text[-180:]!r}")
        return

    if not args.prompt:
        native.FastMatrix.reference_mode = True
        ref = generate(model, head, ids, min(args.tokens, 8), mode="bf16_reference")
        native.FastMatrix.reference_mode = False
    if args.prompt:
        print(
            tokenizer.decode(
                generate(
                    model, head, ids, args.tokens, draft, args.guesses, True,
                    prefill_chunk=args.prefill_chunk,
                )
            )
        )
        return
    baseline = None
    widths = [3, 5, 7, 11, 15] if args.sweep else [args.guesses]
    for width in [0] + (widths if draft else []):
        d = draft if width else None
        print("guesses", width)
        print("warmup")
        generate(model, head, ids, min(args.tokens, width + 2), d, width, prefill_chunk=args.prefill_chunk)
        for _ in range(args.repeat):
            result = generate(model, head, ids, args.tokens, d, width, prefill_chunk=args.prefill_chunk)
            print(tokenizer.decode(result))
            if result[: len(ref)] != ref:
                raise RuntimeError("SM110a MMA prefix differs from BF16 reference")
            if baseline is None:
                baseline = result
            elif result != baseline:
                raise RuntimeError("decode differs from native greedy")
    if args.sweep:
        for size in (4, 8, 16):
            inputs = ids.repeat(size, 1)
            print("native batch warmup")
            run(model, head, inputs, 2, "native")
            rows = run(model, head, inputs, min(16, args.tokens), "native")
            if any(row != baseline[: len(row)] for row in rows):
                raise RuntimeError("native batch differs from greedy")
    print("parity checks passed")


if __name__ == "__main__":
    main()
