# Evaluating agents (lesson 10.9a): grade a toy refund agent on the end state, then pass^k, then cost per success. Standard library only.
from math import comb

# 1. State-based grading. Each task is one order; the policy: refund only a delivered order, otherwise change nothing.
tasks = ['delivered'] * 7 + ['processing'] * 3
def want(status): return 'refunded' if status == 'delivered' else status
agents = {
    'idle': lambda s: None,                                   # never calls a tool
    'careful': lambda s: 'refunded' if s == 'delivered' else None,
    'reckless': lambda s: 'refunded',                         # refunds whatever it is asked about
}
scores = {}
for name, act in agents.items():
    scores[name] = sum((act(s) or s) == want(s) for s in tasks)
print("refund grading: " + ", ".join(f"{n} {v} of {len(tasks)}" for n, v in scores.items()))

# 2. pass^k. A noisy agent with an assumed chance of success per task, 8 tries each. Park-Miller random numbers, the same as the page's.
p = [0.95, 0.95, 0.9, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4]
n, x = 8, 11
counts = []
for chance in p:
    c = 0
    for _ in range(n):
        x = x * 48271 % 2147483647
        c += x / 2147483647 < chance
    counts.append(c)
print("successes out of 8 tries per task: " + ",".join(map(str, counts)))
for k in (1, 2, 4, 8):
    pk = sum(comb(c, k) / comb(n, k) for c in counts) / len(p)
    pat = 1 - sum(comb(n - c, k) / comb(n, k) for c in counts) / len(p)
    avg = sum(q ** k for q in p) / len(p)
    print(f"pass^{k} = {pk:.3f}, pass@{k} = {pat:.3f}, average of p^{k} = {avg:.3f}")

# 3. Cost per success on Qwen3-8B, one H100: the decode floor per token from lessons 5.12 and 5.28 (4.9274495 ms), one chat.
step_ms = 4.9274495
for name, chance, tokens in [('small', 0.6, 2000), ('mid', 0.75, 3000), ('large', 0.9, 7000), ('wasteful', 0.75, 9000)]:
    per = tokens / chance
    print(f"{name}: {tokens:,} tokens per try, success {chance:.2f}: {per:,.0f} tokens per success, {per * step_ms / 1000:.1f} s of decode floor")
