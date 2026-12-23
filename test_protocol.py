import json
import unittest

from protocol import prepare, parse


TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": {
    "type": "object", "properties": {"code": {"type": "string"}, "items": {"type": "array"}}
}}}]
HIDDEN = " to=self<|message|>private<|eom|><|start|>assistant"
CALL = """ to=lookup<|message|><atem:function_calls>
<atem:invoke name="lookup">
<atem:parameter name="code">123</atem:parameter>
<atem:parameter name="items">[1,2]</atem:parameter>
</atem:invoke>
</atem:function_calls>"""


class ProtocolTest(unittest.TestCase):
    def test_roundtrip(self):
        reply = parse(HIDDEN + CALL + "<|eot|>", TOOLS)
        call = reply["tool_calls"][0]
        messages, tools = prepare({"messages": [reply, {
            "role": "tool", "tool_call_id": call["id"], "content": "result"
        }], "tools": TOOLS})
        self.assertEqual(messages[1]["name"], "lookup")
        self.assertEqual(messages[0]["tool_calls"][0]["function"]["arguments"], {"code": "123", "items": [1, 2]})
        self.assertIsInstance(call["function"]["arguments"], str)
        self.assertEqual(tools[0]["function"]["description"], "")
        self.assertNotIn("private", json.dumps(messages))

    def test_truncated_or_unknown(self):
        for raw in [HIDDEN, HIDDEN + CALL[:-3], CALL.replace("to=lookup", "to=other"),
                    CALL + "<|eom|><|start|>assistant" + CALL[:-2]]:
            self.assertEqual(parse(raw, TOOLS), {"role": "assistant", "content": ""})
        self.assertNotIn("tool_calls", parse(CALL, []))

    def test_visible(self):
        for end in ["", "<|eot|>", "<|end_of_text|>"]:
            self.assertEqual(parse(HIDDEN + " to=user<|message|>ok" + end, [])["content"], "ok")

    def test_parallel(self):
        calls = parse(CALL + "<|eom|><|start|>assistant" + CALL + "<|eot|>", TOOLS)["tool_calls"]
        self.assertNotEqual(calls[0]["id"], calls[1]["id"])

    def test_bad_request(self):
        for item in [None, {}, {"role": "user", "content": [{"type": "image"}]},
                     {"role": "tool", "content": "unmatched"}]:
            with self.assertRaises(ValueError):
                prepare({"messages": [item]})


if __name__ == "__main__":
    unittest.main()
