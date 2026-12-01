# From HTTP to tokens (lesson 5.6): the chat template, a stop-string hold-back, streamed pieces, and what a cancel frees. Standard library only.
import json
messages = [("system", "You are a helpful assistant."), ("user", "Count to 10")]
def render(thinking):                              # a subset of Qwen3's template: system first, then user, then the generation prompt
    out = "".join(f"<|im_start|>{r}\n{c}<|im_end|>\n" for r, c in messages) + "<|im_start|>assistant\n"
    return out if thinking else out + "<think>\n\n</think>\n\n"
text, off = render(True), render(False)
print("prompt: " + json.dumps(text))
print(f"special markers: {text.count('<|im_start|>') + text.count('<|im_end|>')} ({text.count('<|im_start|>')} starts, {text.count('<|im_end|>')} ends)")
print(f"thinking off adds {len(off) - len(text)} characters: " + json.dumps(off[len(text):]))

stop, tokens = "###", ["Hello", " world", " #", "#", "#", " more"]
buffer, out, sent = len(stop) - 1, "", 0           # hold back the longest stop string minus one character
print(f"stop string {json.dumps(stop)}: hold back {buffer} characters")
for step, tok in enumerate(tokens, 1):
    out += tok
    at = out.find(stop)
    if at != -1:
        out = out[:at]
        print(f"step {step}: {json.dumps(tok)} -> sent {json.dumps(out[sent:])}, stop matched")
        break
    upto = len(out) - buffer
    delta = out[sent:upto] if upto > sent else ""
    sent = max(sent, upto)
    print(f"step {step}: {json.dumps(tok)} -> sent {json.dumps(delta)}, held {len(out) - sent}")
print(f"client received {json.dumps(out)}")

O, P, block = 129, 1020, 64                        # the chat of lesson 5.19; vLLM's default block size
def pieces(total, interval):
    offset = count = 0
    for n in range(1, total + 1):
        if n == total or offset == 0 or n - offset >= interval:
            count += 1; offset = n
    return count
for k in (1, 4, 16):
    print(f"stream interval {k}: {pieces(O, k)} pieces for {O} tokens")

per = 2 * 36 * 8 * 128 * 2                         # bytes of K and V per token: Qwen3-8B config, BF16
plain = 4.9274494853731345                         # ms: the floor of one decode step (lesson 5.28's math.js)
for n in (1, 64, O):
    tokens_held = P + n
    blocks = -(-tokens_held // block)
    print(f"cancel after {n} tokens: {blocks} blocks, {tokens_held * per / 1e6:.1f} MB, {O - n} steps not run ({(O - n) * plain:.1f} ms)")
