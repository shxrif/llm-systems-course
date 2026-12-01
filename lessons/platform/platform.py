# The platform layer (lesson 5.45a): model sizes, the pod count of one slice, and a toy rollout of two roles. Standard library only.
# Nothing here talks to Kubernetes or a GPU; it is arithmetic, and the page's math.js prints the same lines.
q32, q8 = 65524246528, 16381470720      # weight bytes of the two models (lesson 5.38, from each model's safetensors index)
card, util, tp = 80e9, 0.92, 2          # an H100's decimal 80 GB, vLLM's default memory share, GPUs per group
def pool(w, n): return util * card - w / n        # bytes left for the KV cache on each GPU (an upper bound: nothing else reserved)
print(f"Qwen3-32B weights {q32 / 1e9:.2f} GB: one GPU leaves {pool(q32, 1) / 1e9:.2f} GB for KV; {tp} GPUs hold {q32 / tp / 1e9:.2f} GB each and leave {pool(q32, tp) / 1e9:.2f} GB each")
print(f"Qwen3-8B weights {q8 / 1e9:.2f} GB: one GPU leaves {pool(q8, 1) / 1e9:.2f} GB for KV")
per_pod = 1                                       # GPUs per pod: our setup choice
size = tp // per_pod                              # pods per group = the LeaderWorkerSet size
print(f"one slice: 1 router + {size} prefill + {size} decode = {1 + 2 * size} pods, 2 groups x {tp} GPUs = {2 * tp} GPUs")

# Toy: P prefill groups and D decode groups; a groups of prefill and b groups of decode carry the new revision.
P, D, runs, x = 4, 4, 20000, 7          # x is the seed of the Park-Miller random numbers, the same as the page's
def mixed_exact(a, b): return (a / P) * (1 - b / D) + (1 - a / P) * (b / D)
def matched(a, b): return min(P - a, D - b) + min(a, b)
def routable(a, b): return (P - a > 0 and D - b > 0) or (a > 0 and b > 0)
def simulate(a, b):
    global x
    m = 0
    for _ in range(runs):
        x = x * 48271 % 2147483647; i = x % P
        x = x * 48271 % 2147483647; j = x % D
        m += (i < a) != (j < b)
    return m / runs
seq = [(a, 0) for a in range(P + 1)] + [(P, b) for b in range(1, D + 1)]
lock = [(k, k) for k in range(P + 1)]
for name, states in (("one role after the other", seq), ("roles together", lock)):
    for a, b in states:
        print(f"{name}, new prefill {a} of {P}, new decode {b} of {D}: random pairs mix {mixed_exact(a, b):.1%} (simulated {simulate(a, b):.1%}); {matched(a, b)} matched groups; screener {'routes' if routable(a, b) else 'has no revision to route to'}")
print(f"decode alone {D} -> 6: {P} prefill / 6 decode = {P / 6:.2f} (was {P / D:.2f})")
