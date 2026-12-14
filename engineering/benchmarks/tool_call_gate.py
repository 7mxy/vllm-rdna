"""OpenAI-style tool-calling check for the DSV4 server. Usage: tool_call_gate.py [base_url] [out.json]
(defaults: $PROBE_BASE or http://127.0.0.1:18321, $ARM_OUT/kp-tool-calls.json).
Checks: (1) non-streaming chat with tools -> tool_calls with the right function and valid JSON arguments,
(2) the same streamed (delta.tool_calls accumulated), (3) second turn with the tool result -> a text answer that uses it,
(4) plain chat without tools still answers. Records everything; exit 0 only if 1-4 pass."""
import json, os, sys, urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('PROBE_BASE', 'http://127.0.0.1:18321')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.environ.get('ARM_OUT', '.'), 'kp-tool-calls.json')
MODEL = 'dsv4-flash'
TOOLS = [{'type': 'function', 'function': {
    'name': 'get_weather', 'description': 'Get the current weather for a city.',
    'parameters': {'type': 'object', 'properties': {'city': {'type': 'string', 'description': 'City name'},
                                                    'unit': {'type': 'string', 'enum': ['celsius', 'fahrenheit']}},
                   'required': ['city']}}}]
USER = {'role': 'user', 'content': 'What is the weather in Budapest right now? Use the tool.'}


def post(body, stream=False):
    req = urllib.request.Request(BASE + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    resp = urllib.request.urlopen(req, timeout=300)
    if not stream:
        return json.load(resp)
    calls, text, reasoning, finish = {}, '', '', None
    for raw in resp:
        line = raw.decode('utf-8', 'replace').strip()
        if not line.startswith('data:') or line.endswith('[DONE]'):
            continue
        choice = (json.loads(line[5:]).get('choices') or [{}])[0]
        delta = choice.get('delta') or {}
        text += delta.get('content') or ''
        reasoning += delta.get('reasoning_content') or delta.get('reasoning') or ''
        for tc in delta.get('tool_calls') or []:
            slot = calls.setdefault(tc.get('index', 0), dict(id=None, name='', arguments=''))
            slot['id'] = tc.get('id') or slot['id']
            fn = tc.get('function') or {}
            slot['name'] += fn.get('name') or ''
            slot['arguments'] += fn.get('arguments') or ''
        finish = choice.get('finish_reason') or finish
    return dict(tool_calls=[calls[k] for k in sorted(calls)], content=text, reasoning=reasoning, finish_reason=finish)


def good_call(name, arguments):
    try:
        args = json.loads(arguments)
    except Exception:
        return False
    return name == 'get_weather' and isinstance(args, dict) and 'budapest' in str(args.get('city', '')).lower()


def main():
    res, ok = {}, {}
    base = dict(model=MODEL, temperature=0, max_tokens=400)
    try:
        r = post(dict(base, messages=[USER], tools=TOOLS, tool_choice='auto'))
        msg = r['choices'][0]['message']
        calls = msg.get('tool_calls') or []
        res['nonstream'] = dict(finish_reason=r['choices'][0].get('finish_reason'), content=msg.get('content'),
                                reasoning=(msg.get('reasoning_content') or msg.get('reasoning') or '')[:300], tool_calls=calls)
        ok['nonstream_tool_call'] = bool(calls) and good_call(calls[0]['function']['name'], calls[0]['function']['arguments'])
    except Exception as exc:
        res['nonstream'] = dict(error=repr(exc)[:400]); ok['nonstream_tool_call'] = False; calls = []
    try:
        s = post(dict(base, messages=[USER], tools=TOOLS, tool_choice='auto', stream=True), stream=True)
        s['reasoning'] = s['reasoning'][:300]
        res['stream'] = s
        ok['stream_tool_call'] = bool(s['tool_calls']) and good_call(s['tool_calls'][0]['name'], s['tool_calls'][0]['arguments'])
    except Exception as exc:
        res['stream'] = dict(error=repr(exc)[:400]); ok['stream_tool_call'] = False
    try:
        call = calls[0] if calls else dict(id='call_0', type='function', function=dict(name='get_weather', arguments='{"city": "Budapest"}'))
        messages = [USER, dict(role='assistant', content=None, tool_calls=[call]),
                    dict(role='tool', tool_call_id=call.get('id') or 'call_0', content=json.dumps(dict(city='Budapest', temperature_c=7, condition='light rain')))]
        r = post(dict(base, messages=messages, tools=TOOLS))
        msg = r['choices'][0]['message']
        res['second_turn'] = dict(content=msg.get('content'), tool_calls=msg.get('tool_calls'))
        ok['second_turn_uses_result'] = bool(msg.get('content')) and ('7' in msg['content'] or 'rain' in msg['content'].lower())
    except Exception as exc:
        res['second_turn'] = dict(error=repr(exc)[:400]); ok['second_turn_uses_result'] = False
    try:
        r = post(dict(base, messages=[dict(role='user', content='Reply with exactly: OK')], max_tokens=64))
        msg = r['choices'][0]['message']
        res['plain_chat'] = dict(content=msg.get('content'), reasoning=(msg.get('reasoning_content') or msg.get('reasoning') or '')[:200])
        ok['plain_chat'] = bool(msg.get('content')) and 'OK' in msg['content']
    except Exception as exc:
        res['plain_chat'] = dict(error=repr(exc)[:400]); ok['plain_chat'] = False
    json.dump(dict(base=BASE, ok=ok, all_ok=all(ok.values()), results=res), open(OUT, 'w'), indent=1)
    print('KP_TOOLS', json.dumps(ok), flush=True)
    return 0 if all(ok.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
