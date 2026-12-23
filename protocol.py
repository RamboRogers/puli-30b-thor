"""Bridge OpenAI chat messages and the pinned Glimmer ATEM template."""

import json
import re
from uuid import uuid4


def _function(item):
    if not isinstance(item, dict) or item.get("type", "function") != "function":
        raise ValueError("Expected a function tool")
    fn = item.get("function")
    name = fn.get("name") if isinstance(fn, dict) else None
    if not isinstance(name, str) or not re.fullmatch(r"[\w.-]+", name) or name in ("self", "user"):
        raise ValueError("Invalid or reserved function name")
    return fn


def prepare(body):
    """Normalize tool history without mutating input or replaying private channels."""
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
        raise ValueError("Expected a nonempty messages list")
    tools = []
    definitions = body.get("tools")
    if definitions is not None and not isinstance(definitions, list):
        raise ValueError("Expected a tools list")
    for item in definitions or []:
        fn = _function(item)
        schema = fn.get("parameters", {"type": "object", "properties": {}})
        if not isinstance(schema, dict) or not isinstance(schema.get("properties", {}), dict):
            raise ValueError("Invalid function schema")
        tools.append({"type": "function", "function": {
            "name": fn["name"], "description": fn.get("description") or "", "parameters": schema
        }})
    if body.get("tool_choice") == "none":
        tools = []

    messages = []
    names = {}
    for msg in body["messages"]:
        if not isinstance(msg, dict) or msg.get("role") not in ("system", "developer", "user", "assistant", "tool"):
            raise ValueError("Invalid chat message")
        role = msg["role"]
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict) or part.get("type") != "text" or not isinstance(part.get("text"), str):
                    raise ValueError("Puli only accepts text parts")
            content = "".join(p["text"] for p in content)
        if content is None and role == "assistant" and msg.get("tool_calls"):
            content = ""
        if not isinstance(content, str):
            raise ValueError("Expected text content")
        row = {"role": "system" if role == "developer" else role, "content": content}
        if role == "assistant" and msg.get("tool_calls"):
            calls = row["tool_calls"] = []
            if not isinstance(msg["tool_calls"], list):
                raise ValueError("Expected a tool_calls list")
            for call in msg["tool_calls"]:
                fn = _function(call)
                key = call.get("id")
                if not isinstance(key, str) or not key:
                    raise ValueError("Missing tool call id")
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                if not isinstance(args, dict):
                    raise ValueError("Expected object arguments")
                names[key] = fn["name"]
                calls.append({"id": key, "type": "function", "function": {**fn, "arguments": args}})
        if role == "tool":
            key = msg.get("tool_call_id")
            if not isinstance(key, str) or key not in names:
                raise ValueError("Unmatched tool_call_id")
            row.update(tool_call_id=key, name=names[key])
        messages.append(row)
    return messages, tools


# ATEM values are literal text, including whitespace, quotes and unescaped XML.
_INVOKE = re.compile(r'<atem:function_calls>\s*<atem:invoke name="([\w.-]+)">(.*?)</atem:invoke>\s*</atem:function_calls>', re.S)
_PARAM = re.compile(r'\s*<atem:parameter name="([^"]+)">(.*?)</atem:parameter>', re.S)
_HEADER = re.compile(r'(?:<\|start\|>assistant)?\s*to=([\w.-]+)<\|message\|>')


def _arguments(text, schema):
    args = {}
    while text.strip():
        match = _PARAM.match(text)
        if not match or match[1] in args:
            raise ValueError("Malformed ATEM parameter")
        key, value = match.groups()
        spec = schema.get("properties", {}).get(key, {})
        kind = spec.get("type") if isinstance(spec, dict) else None
        if kind != "string" and not (isinstance(kind, list) and "string" in kind):
            try:
                value = json.loads(value)
            except ValueError:
                if kind in ("boolean", "integer", "number", "object", "array", "null"):
                    raise ValueError("Malformed typed ATEM value") from None
        args[key] = value
        text = text[match.end():]
    return json.dumps(args, ensure_ascii=False, allow_nan=False)


def parse(raw, tools):
    """Return only user text or complete, declared ATEM calls. Never echo raw output."""
    if not isinstance(raw, str):
        raise ValueError("Expected decoded tokens")
    schemas = {fn["name"]: fn.get("parameters", {}) for fn in map(_function, tools or [])}
    empty = {"role": "assistant", "content": ""}
    calls = []
    turn = re.split(r"<\|(?:eot|end_of_text)\|>", raw, maxsplit=1)[0]
    for part in turn.split("<|eom|>"):
        header = _HEADER.match(part)
        if not header:
            return empty
        recipient = header[1]
        if recipient == "self":
            continue
        text = part[header.end():]
        if recipient == "user":
            if calls:
                return empty
            # A token budget may cut the visible answer short.
            return {**empty, "content": text.split("<|", 1)[0]}
        match = _INVOKE.fullmatch(text.strip())
        if not match or recipient not in schemas or match[1] != recipient:
            return empty
        args = _arguments(match[2], schemas[recipient])
        calls.append({"id": "call_" + uuid4().hex, "type": "function",
                      "function": {"name": recipient, "arguments": args}})
    if calls:
        return {"role": "assistant", "content": None, "tool_calls": calls}
    return empty
