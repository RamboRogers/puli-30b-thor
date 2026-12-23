"""Single-stream SM110a Tensor Core inference and greedy DFlash 2 verification."""

import argparse
import json

import chat
import torch
import unpack

import native
from batch import Batch
from bench import run, sync_time
from loader import install_mma_loader


def generate(model, head, ids, count, draft=None, guesses=7, stop=False, mode="sm110a_mma"):
    if draft:
        draft.reset()
    taps = draft.taps if draft else ()
    start = sync_time()
    target = Batch(model, head, 1, ids.size(1) + count)
    last = target.step(ids, taps=taps)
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
            proposal = draft.propose(last, target.hidden, guesses=n)
            t1 = sync_time()
            tokens = torch.cat((last, proposal), dim=1)
            predictions = target.step(tokens, taps=taps, verify=True)
            t2 = sync_time()
            draft_s += t1 - t0
            verify_s += t2 - t1
            good = int((proposal == predictions[:, :-1]).int().cumprod(1).sum())
            # Committed context includes the previous token and matching guesses.
            # Rejected KV slots are overwritten before being exposed again.
            target.pos -= n - good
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
    decode_s = end - first
    stats = {
        "kernel": mode,
        "draft": bool(draft),
        "draft_fp4": bool(draft and draft.fp4),
        "prompt": ids.size(1),
        "output": made,
        "steps": steps,
        "accepted": accepted,
        "proposed": proposed,
        "prefill_tps": round(ids.size(1) / (first - start), 2),
        "ttft_ms": round(1000 * (first - start), 2),
        "decode_tps": round((made - 1) / decode_s, 2),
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


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--draft-fp4", action="store_true")
    parser.add_argument("--guesses", type=int, choices=range(1, 16), default=7)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--prompt")
    parser.add_argument("--prefill", type=int, nargs="+", metavar="LENGTH",
                        help="benchmark repeated prompt IDs up to each length, then exit")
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
    if not 2 <= args.tokens <= 2048 - len(row) or args.repeat < 1:
        parser.error("need 2+ tokens, total length <=2048 and positive repeats")
    if args.prefill and (args.sweep or any(n < 1 or n > 2047 for n in args.prefill)):
        parser.error("--prefill requires lengths 1..2047 and cannot use --sweep")
    ids = torch.tensor([row], device="cuda")
    native.build()
    install_mma_loader(chat, unpack)
    start = sync_time()
    model, head = chat.load()
    head = native.install_fast_matrices(model, head, chat)
    print("load_and_repack_seconds", round(sync_time() - start, 2))
    if not args.prompt and not args.prefill:
        native.FastMatrix.reference_mode = True
        ref = generate(model, head, ids, min(args.tokens, 8), mode="bf16_reference")
        native.FastMatrix.reference_mode = False
    draft = None
    if args.draft:
        from draft import Draft

        draft = Draft(model, head, fp4=args.draft_fp4)
        print("draft ready", "fp4" if draft.fp4 else "bf16")
    if args.prefill:
        for length in args.prefill:
            inputs = ids.repeat(1, (length + len(row) - 1) // len(row))[:, :length].contiguous()
            for trial in range(args.repeat + 1):
                torch.cuda.reset_peak_memory_stats()
                start = sync_time()
                target = Batch(model, head, 1, length + 1)
                target.step(inputs, taps=draft.taps if draft else ())
                elapsed = sync_time() - start
                del target
                print(json.dumps(dict(prompt=length, trial=trial, warmup=trial == 0,
                                      ttft_ms=round(elapsed * 1000, 2),
                                      prefill_tps=round(length / elapsed, 2))))
        return
    if args.prompt:
        print(
            tokenizer.decode(
                generate(model, head, ids, args.tokens, draft, args.guesses, True)
            )
        )
        return
    baseline = None
    widths = [3, 5, 7, 11, 15] if args.sweep else [args.guesses]
    for width in [0] + (widths if draft else []):
        d = draft if width else None
        print("guesses", width)
        print("warmup")
        generate(model, head, ids, min(args.tokens, width + 2), d, width)
        for _ in range(args.repeat):
            result = generate(model, head, ids, args.tokens, d, width)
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
