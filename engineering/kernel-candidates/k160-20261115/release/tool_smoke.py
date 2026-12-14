"""Small tool-call and plain-chat smoke test; bounded, no server mutation."""
import json
from pathlib import Path
import sys
import urllib.request

BASE = sys.argv[1]
OUT = Path(sys.argv[2])

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Return the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]


def post(path, body, timeout=180):
    req = urllib.request.Request(
        BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    return urllib.request.urlopen(req, timeout=timeout)


def chat(body):
    with post("/v1/chat/completions", body) as response:
        return json.load(response)


results = {}
# 1. non-stream tool call
try:
    value = chat(dict(model="dsv4-flash", messages=[
        dict(role="user", content="What is the weather in Reykjavik? Use the tool.")],
        tools=TOOLS, tool_choice="auto", max_tokens=256, temperature=0,
        chat_template_kwargs=dict(thinking=False)))
    choice = value["choices"][0]
    calls = choice["message"].get("tool_calls") or []
    results["nonstream_tool_call"] = bool(calls) and calls[0]["function"]["name"] == "get_weather"
    results["nonstream_finish"] = choice.get("finish_reason")
except Exception as exc:
    results["nonstream_tool_call"] = False
    results["nonstream_error"] = repr(exc)

# 2. stream tool call
try:
    body = dict(model="dsv4-flash", messages=[
        dict(role="user", content="What is the weather in Lisbon? Use the tool.")],
        tools=TOOLS, tool_choice="auto", max_tokens=256, temperature=0, stream=True,
        chat_template_kwargs=dict(thinking=False))
    names = []
    with post("/v1/chat/completions", body) as response:
        for raw in response:
            if not raw.startswith(b"data: ") or raw.strip().endswith(b"[DONE]"):
                continue
            obj = json.loads(raw[6:])
            for choice in obj.get("choices", []):
                for call in (choice.get("delta") or {}).get("tool_calls") or []:
                    if call.get("function", {}).get("name"):
                        names.append(call["function"]["name"])
    results["stream_tool_call"] = "get_weather" in names
except Exception as exc:
    results["stream_tool_call"] = False
    results["stream_error"] = repr(exc)

# 3. second turn uses the tool result
try:
    value = chat(dict(model="dsv4-flash", messages=[
        dict(role="user", content="What is the weather in Oslo? Use the tool."),
        dict(role="assistant", content=None, tool_calls=[dict(
            id="call_1", type="function",
            function=dict(name="get_weather", arguments="{\"city\": \"Oslo\"}"))]),
        dict(role="tool", tool_call_id="call_1", content="{\"temp_c\": 4, \"sky\": \"cloudy\"}")],
        tools=TOOLS, max_tokens=256, temperature=0,
        chat_template_kwargs=dict(thinking=False)))
    text = (value["choices"][0]["message"].get("content") or "").lower()
    results["second_turn_uses_result"] = ("4" in text) or ("cloudy" in text) or ("oslo" in text)
except Exception as exc:
    results["second_turn_uses_result"] = False
    results["second_turn_error"] = repr(exc)

# 4. plain chat
try:
    value = chat(dict(model="dsv4-flash", messages=[
        dict(role="user", content="Reply with the single word READY.")],
        max_tokens=16, temperature=0, chat_template_kwargs=dict(thinking=False)))
    text = (value["choices"][0]["message"].get("content") or "").strip().lower()
    results["plain_chat"] = "ready" in text
except Exception as exc:
    results["plain_chat"] = False
    results["plain_error"] = repr(exc)

results["all_ok"] = all(results[key] for key in (
    "nonstream_tool_call", "stream_tool_call", "second_turn_uses_result", "plain_chat"))
OUT.write_text(json.dumps(results, indent=2))
print("KP_TOOLS " + json.dumps(results), flush=True)
if not results["all_ok"]:
    raise RuntimeError("Tool/plain chat smoke gate failed")
