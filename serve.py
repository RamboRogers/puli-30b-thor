"""Single-worker OpenAI chat adapter for the Thor Puli runner."""
import asyncio
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import chat
import torch
import unpack
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse

import native
from draft import Draft
from fast import generate
from loader import install_mma_loader
from protocol import prepare, parse

MODEL = "puli-30b"
CONTEXT = 131072
app = FastAPI(docs_url=None, redoc_url=None)
worker = ThreadPoolExecutor(max_workers=1)
gate = asyncio.Lock()


@torch.inference_mode()
def load():
    global tokenizer, model, head, draft
    tokenizer = chat.AutoTokenizer.from_pretrained("/model", local_files_only=True)
    native.FastMatrix.prefill_prec = "fp4"
    native.build()
    install_mma_loader(chat, unpack)
    model, head = chat.load()
    head = native.install_fast_matrices(model, head, chat)
    draft = Draft(model, head, fp4=True, max_pos=CONTEXT)


def encode(body):
    if body.get("model") != MODEL or body.get("n", 1) != 1:
        raise ValueError("Use puli-30b with one completion")
    messages, tools = prepare(body)
    row = tokenizer.apply_chat_template(
        messages, tools=tools or None, tokenize=True, return_dict=False,
        reasoning_strength="low", add_generation_prompt=True,
    )
    requested = body.get("max_completion_tokens") or body.get("max_tokens") or 1024
    if not isinstance(requested, int) or requested < 1 or len(row) >= CONTEXT:
        raise ValueError(f"Invalid output budget or prompt exceeds {CONTEXT-1} tokens")
    return row, tools, min(requested, CONTEXT - len(row))


@torch.inference_mode()
def complete(row, tools, count):
    ids = torch.tensor([row], device="cuda")
    tokens = generate(model, head, ids, count, draft, 7, True)
    ended = bool(tokens) and tokens[-1] in (200001, 200008)
    message = parse(tokenizer.decode(tokens, skip_special_tokens=False), tools)
    reason = "stop" if ended else "length"
    if message.get("tool_calls"):
        reason = "tool_calls"
    used = len(tokens)
    usage = dict(prompt_tokens=len(row), completion_tokens=used, total_tokens=len(row)+used)
    return message, reason, usage


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/v1/models")
def models():
    return dict(object="list", data=[dict(id=MODEL, object="model", created=0,
                                           owned_by="thor", max_model_len=CONTEXT)])


@app.post("/v1/chat/completions")
async def respond(body: dict):
    loop = asyncio.get_running_loop()
    try:
        inputs = await asyncio.to_thread(encode, body)
    except (ValueError, TypeError, KeyError, AttributeError):
        return JSONResponse({"error": {"message": "Invalid chat input or context exceeded",
                                       "type": "invalid_request_error"}}, status_code=400)
    meta = dict(id="chatcmpl-" + uuid.uuid4().hex, model=MODEL, created=int(time.time()))
    async with gate:
        result = loop.run_in_executor(worker, complete, *inputs)
        if not body.get("stream"):
            message, reason, usage = await result
            return dict(**meta, object="chat.completion", usage=usage,
                        choices=[dict(index=0, message=message, finish_reason=reason)])

    async def events():
        def chunk(choices, **extra):
            packet = dict(**meta, object="chat.completion.chunk", choices=choices, **extra)
            return "data: " + json.dumps(packet) + "\n\n"

        yield chunk([dict(index=0, delta={"role": "assistant"}, finish_reason=None)])
        while not result.done():
            await asyncio.wait([result], timeout=10)
            if not result.done():
                yield ": pending\n\n"
        message, reason, usage = await result
        message.pop("role", None)
        for i, call in enumerate(message.get("tool_calls", [])):
            call["index"] = i
        yield chunk([dict(index=0, delta=message, finish_reason=None)])
        yield chunk([dict(index=0, delta={}, finish_reason=reason)])
        if (body.get("stream_options") or {}).get("include_usage"):
            yield chunk([], usage=usage)
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


if __name__ == "__main__":
    worker.submit(load).result()
    uvicorn.run(app, host="0.0.0.0", port=8011, access_log=False, limit_concurrency=16)
