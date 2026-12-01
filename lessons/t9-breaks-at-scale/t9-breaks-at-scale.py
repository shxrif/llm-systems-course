# What breaks at scale (lesson 9.19): counts for three model sizes and a redundancy toy. Standard library only.
MODELS = [("GPT-2 small", 12, 12), ("Qwen3-8B", 36, 32), ("Chinchilla 70B", 80, 64)]   # layers, heads per layer (config files and the Lieberum paper)
PROMPTS = 128
NEED, LO, SPAN, GROUPS, SEED, SIZES = 10, 3, 8, 4000, 7, [1, 2, 3, 4, 6]   # the toy: a job needs strength NEED; heads draw LO .. LO + SPAN - 1
def fmt(n): return f"{n:,}"
for name, L, H in MODELS:
    n = L * H
    edges = (n * n - L * H * H) // 2
    pairs = n * (n - 1) // 2
    print(f"{name}: {L} layers x {H} heads = {fmt(n)} heads; {fmt(edges)} head pairs across layers; {fmt(pairs)} ways to remove two heads; {fmt(n * PROMPTS)} patches for {PROMPTS} prompts")
heads, mlps = 80 * 64, 80
print(f"Chinchilla 70B nodes: {fmt(heads)} heads + 80 MLPs = {fmt(heads + mlps)}; the paper's 45 nodes are {45 / (heads + mlps) * 100:.1f}% of them")
for r in SIZES:
    x = SEED
    def nxt():
        global x
        x = x * 48271 % 2147483647
        return x
    nh = fl = hid = rem = 0
    for _ in range(GROUPS):
        while True:
            s = [LO + nxt() % SPAN for _ in range(r)]
            if sum(s) >= NEED: break
        tot = sum(s)
        f = sum(1 for v in s if tot - v < NEED)
        nh += r; fl += f; hid += (f == 0)
        left, k = tot, 0
        for v in sorted(s, reverse=True):
            if left < NEED: break
            left -= v; k += 1
        rem += k
    print(f"toy, {r} heads share a job: single-head ablation flags {fl / nh * 100:.1f}% of heads; {hid / GROUPS * 100:.1f}% of groups show no flagged head; {rem / GROUPS:.2f} heads must be removed together to break the job")
