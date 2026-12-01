# Structured output for Qwen3-8B (lesson 5.29): the mask's size, a toy grammar run, and the CPU time for the mask. Standard library only.
import json, re
vocab = 151936                                    # Qwen3-8B config.json
words = -(-vocab // 32)                           # one bit per token, packed into 32-bit words
print(f"mask row: {words:,} words = {words * 4:,} bytes ({vocab / (words * 4):.0f}x smaller than a byte per token)")

# Toy: the reply must match {"a":<integer>}; the model picks at random among the tokens the grammar allows.
toks = ['{', '"', 'a', ':', '":', '{"a":', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '}', '12', '99', '"a"', '<eos>', 'abc', ',', '[', ']', 'x']
base, num = '{"a":', re.compile(r'0|[1-9][0-9]{0,3}')
def prefix_ok(s):                                 # can s still grow into a match?
    if len(s) <= len(base): return base.startswith(s)
    if not s.startswith(base): return False
    rest = s[len(base):]
    if rest.endswith('}'): return bool(num.fullmatch(rest[:-1])) and rest.count('}') == 1
    return bool(num.fullmatch(rest))
def done(s): return s.startswith(base) and s.endswith('}') and bool(num.fullmatch(s[len(base):-1]))
def parses(t):
    try: json.loads(t); return True
    except ValueError: return False
x, max_tokens, runs = 7, 6, 20000                 # Park-Miller random numbers, the same as the page's
ended = valid_ended = cut = valid_cut = 0
for _ in range(runs):
    text, why = '', 'cut'
    for _ in range(max_tokens):
        ok = [i for i, t in enumerate(toks) if (done(text) if t == '<eos>' else prefix_ok(text + t))]
        x = x * 48271 % 2147483647
        t = toks[ok[x % len(ok)]]
        if t == '<eos>': why = 'eos'; break
        text += t
    if why == 'eos': ended += 1; valid_ended += parses(text)
    else: cut += 1; valid_cut += parses(text)
print(f"ended by the grammar: {valid_ended:,} of {ended:,} parse; cut at {max_tokens} tokens: {cut - valid_cut:,} of {cut:,} do not")

k = 3                                             # guesses per round (lesson 5.28)
win = 6.093                                       # ms: floor of the target pass for 32 chats x 4 positions (the page's math.js)
for us in (40, 50, 200):                          # authors' per-row mask times, microseconds
    cpu = 32 * (k + 1) * us / 1000
    print(f"32 requests x {k + 1} rows x {us} us = {cpu:.2f} ms, {cpu / win:.0%} of a {win:.2f} ms target pass")
