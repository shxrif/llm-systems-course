# The agent loop (lesson 10.8): what one agent task costs in tokens and seconds, and a toy of tasks that finish or get stuck.
# Standard library only. Every size is an example, not a measurement; the seconds are floors (lesson 5.12), not real steps.
sys_, task, act, res, calls = 2000, 300, 100, 800, 10          # tokens: system prompt + tools, the task, a tool call, a tool result; model calls
context = 40960                                                # Qwen3-8B config.json: max_position_embeddings
prompt = lambda c: sys_ + task + c * (act + res)               # the prompt of call c = 0, 1, 2 ...
sent = lambda n: sum(prompt(c) for c in range(n))
new = lambda n: sys_ + task + (n - 1) * res
fit = (context - act - sys_ - task) // (act + res) + 1
print(f"{calls} calls: {sent(calls):,} tokens sent, {new(calls):,} new, {calls * act:,} written; {fit} calls fit in {context:,} tokens")

# Floors on one H100 SXM with Qwen3-8B in BF16 (the page's numbers: weights, KV bytes per token, bandwidth, dense speed).
weights, per_tok, bandwidth, dense = 16381470720, 147456, 3.35e12, 1979e12 / 2
params = weights / 2 - 151936 * 4096 * 2                       # parameters that do the per-token multiplications
def floor(tokens, kv_read, kv_write):
    return max(2 * tokens * params / dense, (weights + kv_read + kv_write) / bandwidth)
cold = sum(floor(prompt(c), 0, prompt(c) * per_tok) for c in range(calls))
warm = sum(floor(*((p, 0, p * per_tok) if c == 0 else (res, (p - res) * per_tok, res * per_tok))) for c, p in enumerate(prompt(c) for c in range(calls)))
write = sum(act * floor(1, (prompt(c) + act / 2) * per_tok, per_tok) for c in range(calls))
tools = (calls - 1) * 1.0                                      # one second per tool run: an assumption
print(f"floors, {calls} calls: prefill cold {cold:.2f} s, warm {warm:.2f} s, writing {write:.2f} s, tools {tools:.2f} s; task {warm + write + tools:.2f} s with the cache warm")

# Tasks: 5% are stuck for good (they repeat a call that cannot work); the others end each call with chance 20%. A cap ends any task.
x, runs, stuck_pm, done_pm = 7, 20000, 50, 200                 # Park-Miller random numbers, the same as the page's
tasks = []
for _ in range(runs):
    x = x * 48271 % 2147483647
    stuck, k = x % 1000 < stuck_pm, 0
    if not stuck:
        while True:
            k += 1
            x = x * 48271 % 2147483647
            if x % 1000 < done_pm: break
    tasks.append((stuck, k))
for cap in (5, 10, 20, 40):
    finished = total = stuck_total = 0
    for stuck, k in tasks:
        s = sent(cap if stuck else min(k, cap))
        total += s
        if stuck: stuck_total += s
        elif k <= cap: finished += 1
    print(f"cap {cap}: {finished / runs * 100:.1f}% finished, {total / runs:,.0f} tokens sent per task, {total / finished:,.0f} per finished task, stuck tasks sent {stuck_total / total * 100:.1f}% of all tokens")
