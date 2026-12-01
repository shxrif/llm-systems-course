# Tool calling for Qwen3-8B (lesson 10.9): the prompt the chat template writes, what the server's parser does with the model's text,
# and our own check of each call. Standard library only. The thirteen outputs are written by hand; none comes from a real model.
import json, re

def jd(x): return json.dumps(x, ensure_ascii=False)
TOOLS = [
  {"type": "function", "function": {"name": "get_current_temperature", "description": "Get the current temperature at a location.",
    "parameters": {"type": "object", "properties": {
      "location": {"type": "string", "description": 'The location to get the temperature for, in the format "City, Country"'},
      "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "The unit to return the temperature in."}}, "required": ["location", "unit"]}}},
  {"type": "function", "function": {"name": "get_current_wind_speed", "description": "Get the current wind speed in km/h at a given location.",
    "parameters": {"type": "object", "properties": {
      "location": {"type": "string", "description": 'The location to get the wind speed for, in the format "City, Country"'}}, "required": ["location"]}}},
]
SYSTEM = "You are a bot that responds to weather queries. You should reply with the unit used in the queried location."
USER = "Hey, what's the temperature in Paris right now?"
CALL = {"name": "get_current_temperature", "arguments": {"location": "Paris, France", "unit": "celsius"}}
MSG1 = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}]
MSG2 = MSG1 + [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": CALL}]}, {"role": "tool", "content": "22"}]

def render(messages, tools):                      # the Qwen3-8B template, tool branches only
    o = ""
    system = messages[0]["content"] if messages[0]["role"] == "system" else None
    if tools:
        o += "<|im_start|>system\n" + (system + "\n\n" if system is not None else "")
        o += "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>"
        o += "".join("\n" + jd(t) for t in tools)
        o += '\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n'
    elif system is not None:
        o += "<|im_start|>system\n" + system + "<|im_end|>\n"
    for i, m in enumerate(messages):
        if m["role"] == "user":
            o += "<|im_start|>user\n" + m["content"] + "<|im_end|>\n"
        elif m["role"] == "assistant":
            o += "<|im_start|>assistant\n" + m["content"]
            for j, tc in enumerate(m.get("tool_calls", [])):
                if (j == 0 and m["content"]) or j > 0: o += "\n"
                f = tc["function"]
                o += '<tool_call>\n{"name": "' + f["name"] + '", "arguments": ' + (f["arguments"] if isinstance(f["arguments"], str) else jd(f["arguments"])) + "}\n</tool_call>"
            o += "<|im_end|>\n"
        elif m["role"] == "tool":
            if i == 0 or messages[i - 1]["role"] != "tool": o += "<|im_start|>user"
            o += "\n<tool_response>\n" + m["content"] + "\n</tool_response>"
            if i == len(messages) - 1 or messages[i + 1]["role"] != "tool": o += "<|im_end|>\n"
    return o + "<|im_start|>assistant\n"

none, one, r1, r2 = render(MSG1, None), render(MSG1, TOOLS[:1]), render(MSG1, TOOLS), render(MSG2, TOOLS)
print(f"prompt without tools: {len(none):,} chars; with two tools: {len(r1):,}; tools add {len(r1) - len(none):,} (first {len(one) - len(none):,}, second {len(r1) - len(one):,})")
print(f"second prompt (after the tool result): {len(r2):,} chars; it starts with the first prompt: {r2.startswith(r1)}; the first is {len(r1) / len(r2):.1%} of it")

TAG = re.compile(r"<tool_call>(.*?)</tool_call>|<tool_call>(.*)", re.DOTALL)   # vLLM's Hermes parser regex
def parse(out):                                    # the parser: any error means "no call, the whole text is content"
    if "<tool_call>" not in out: return None, "no tag"
    try:
        calls = [json.loads(a if a else b) for a, b in TAG.findall(out)]
        for c in calls: c["name"], c["arguments"]
        return calls, ""
    except Exception: return None, "bad json"

def check(call):                                   # our check, not vLLM's
    t = next((x for x in TOOLS if x["function"]["name"] == call["name"]), None)
    if t is None: return "unknown"
    a, ps = call["arguments"], t["function"]["parameters"]
    if not isinstance(a, dict) or any(r not in a for r in ps["required"]): return "args"
    for k, spec in ps["properties"].items():
        if k in a and ((spec["type"] == "string" and not isinstance(a[k], str)) or ("enum" in spec and a[k] not in spec["enum"])): return "args"
    return "ok"

def tag(body): return f"<tool_call>\n{body}\n</tool_call>"
def j(name, args): return f'{{"name": "{name}", "arguments": {args}}}'
T, GOOD = "get_current_temperature", '{"location": "Paris, France", "unit": "celsius"}'
cases = [
  ("clean call", tag(j(T, GOOD)), "right"),
  ("text, then a call", "I'll check.\n" + tag(j(T, GOOD)), "right"),
  ("two calls at once", tag(j(T, GOOD)) + "\n" + tag(j("get_current_wind_speed", '{"location": "Paris, France"}')), "right"),
  ("closing tag missing", "<tool_call>\n" + j(T, GOOD) + "\n", "right"),
  ("trailing comma", tag(j(T, '{"location": "Paris, France", "unit": "celsius",}')), "broken"),
  ("single quotes", tag("{'name': '" + T + "', 'arguments': {'location': 'Paris, France', 'unit': 'celsius'}}"), "broken"),
  ("cut off by max_tokens", '<tool_call>\n{"name": "' + T + '", "arguments": {"location": "Paris, Fr', "broken"),
  ("describes, no tag", "I would call get_current_temperature with location Paris, France.", "broken"),
  ("tool does not exist", tag(j("get_temperature", GOOD)), "broken"),
  ("required argument missing", tag(j(T, '{"location": "Paris, France"}')), "broken"),
  ("value not in the list", tag(j(T, '{"location": "Paris, France", "unit": "kelvin"}')), "broken"),
  ("arguments as a string", tag(j(T, json.dumps(GOOD))), "broken"),
  ("valid but wrong place", tag(j(T, '{"location": "Paris, Texas", "unit": "celsius"}')), "wrong"),
]
cats = []
for n, (label, text, truth) in enumerate(cases, 1):
    calls, why = parse(text)
    if calls is None: cat, k = "text", 0
    else:
        rs = [check(c) for c in calls]
        cat, k = next((r for r in rs if r != "ok"), "ok"), len(calls)
    cats.append((cat, truth))
    print(f"{n:2d} {cat:7s} calls={k}  {label}")
accepted = sum(c == "ok" for c, _ in cats)
print(f"flagged {len(cases) - accepted} of {len(cases)}; accepted {accepted}; truly right {sum(t == 'right' for _, t in cats)}")

for p in (0.99, 0.95, 0.90):                       # chance that one call is fine: ours to try, not measured
    print(f"p={p:.2f}: " + "  ".join(f"{n} calls {p ** n:.1%}" for n in (1, 3, 5, 10)))
