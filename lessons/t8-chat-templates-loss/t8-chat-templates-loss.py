# Chat templates and loss masks (lesson 8.2): render two chats the way the Qwen3-8B template does, find the tokens the model writes,
# and compare two ways of averaging the loss. Standard library only. The tokenizer is a toy (not Qwen's), the losses are made up.
import re

chat_a = [
    {"role": "user", "content": "Weather in Oslo?"},
    {"role": "assistant", "content": "", "tool_calls": [{"name": "get_weather", "arguments": {"city": "Oslo"}}]},
    {"role": "tool", "content": "4 C, light rain"},
    {"role": "assistant", "content": "It is 4 degrees in Oslo with light rain."},
]
chat_b = [
    {"role": "user", "content": "Name a colour."},
    {"role": "assistant", "content": "Blue."},
]

def tojson(d):
    return "{" + ", ".join(f'"{k}": "{v}"' for k, v in d.items()) + "}"

def render(msgs):                                  # our port of the template's branches these chats use (no system turn, no tools list)
    last_query = len(msgs) - 1
    for i in range(len(msgs) - 1, -1, -1):
        m = msgs[i]
        if m["role"] == "user" and not (m["content"].startswith("<tool_response>") and m["content"].endswith("</tool_response>")):
            last_query = i
            break
    out = ""
    for i, m in enumerate(msgs):
        c = m.get("content", "")
        if m["role"] == "user":
            out += "<|im_start|>user\n" + c + "<|im_end|>\n"
        elif m["role"] == "assistant":
            head = "<|im_start|>assistant\n"
            if i > last_query and i == len(msgs) - 1:
                out += head + "<think>\n" + "\n</think>\n\n" + c.lstrip("\n")
            else:
                out += head + c
            for j, tc in enumerate(m.get("tool_calls", [])):
                if (j == 0 and c) or j > 0:
                    out += "\n"
                out += '<tool_call>\n{"name": "' + tc["name"] + '", "arguments": ' + tojson(tc["arguments"]) + "}\n</tool_call>"
            out += "<|im_end|>\n"
        else:
            if i == 0 or msgs[i - 1]["role"] != "tool":
                out += "<|im_start|>user"
            out += "\n<tool_response>\n" + c + "\n</tool_response>"
            if i == len(msgs) - 1 or msgs[i + 1]["role"] != "tool":
                out += "<|im_end|>\n"
    return out

TOKEN_RE = re.compile(r"<\|im_start\|>|<\|im_end\|>|</?tool_call>|</?tool_response>|</?think>|\n|\w+|[^\w\s]")

def build(msgs):                                   # tokens, 1 = the model writes it (gets a label), 0 = ignored (label -100)
    text = render(msgs)
    toks = TOKEN_RE.findall(text)
    mask = [0] * len(toks)
    turns = []
    i = 0
    while i < len(toks):
        if toks[i] != "<|im_start|>":
            i += 1
            continue
        start, role = i, toks[i + 1]
        assert toks[i + 2] == "\n"
        i += 3
        asst = role == "assistant"
        while toks[i] != "<|im_end|>":
            mask[i] = 1 if asst else 0
            i += 1
        mask[i] = 1 if asst else 0
        i += 1
        end = i
        if i < len(toks) and toks[i] == "\n":
            i += 1
        body = toks[start:end]
        kind = ("call" if "<tool_call>" in body else "answer") if asst else ("tool" if body[3] == "<tool_response>" else "user")
        turns.append((kind, i - start, sum(mask[start:end])))
    ends = sum(1 for k, t in enumerate(toks) if t == "<|im_end|>" and mask[k])
    return text, toks, mask, turns, ends

x = 11                                             # Park-Miller random numbers, the same as the page's
def toy_losses(mask):                              # made-up losses, one per predicted token (every token except the first)
    global x
    total = kept = 0
    for i in range(1, len(mask)):
        x = x * 48271 % 2147483647
        loss = 500 + x % 4000                      # thousandths
        if mask[i]:
            total += loss
            kept += 1
    return total, kept

results = []
for name, chat in (("A", chat_a), ("B", chat_b)):
    text, toks, mask, turns, ends = build(chat)
    print(f"rendered {name}: " + text.replace("\n", "\\n"))
    print(f"chat {name}: {len(toks)} tokens, {sum(mask)} trained, {len(toks) - sum(mask)} not trained, {ends} end-of-turn labels")
    if name == "A":
        for kind, n, trained in turns:
            print(f"  {kind}: {trained} of {n} tokens trained")
    results.append((sum(mask),) + toy_losses(mask))

(ta, sa, ka), (tb, sb, kb) = results
per_example = (sa / ka / 1000 + sb / kb / 1000) / 2
per_token = (sa + sb) / (ka + kb) / 1000
print(f"toy loss, per-example mean: {per_example:.3f}; per-token mean: {per_token:.3f}")
print(f"one chat-B token weighs {ta / tb:.2f}x one chat-A token under per-example means, 1.00x under a per-token mean")
