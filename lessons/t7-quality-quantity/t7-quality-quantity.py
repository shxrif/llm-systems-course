# Lesson 7.12: quality vs quantity. Numbers from the FineWeb paper, and a seeded simulation of keep-fraction against repeated passes. Standard library only.
raw, edu, n, d = 15e12, 1.3e12, 1.71e9, 350e9      # FineWeb pool, FineWeb-Edu pool, the 1.71 B ablation model and the 350 B tokens it trained on
def big(x):
    return f"{x / 1e12:.1f} T" if x >= 1e12 else f"{x / 1e9:.1f} B" if x >= 1e9 else f"{x / 1e6:.1f} M"
def sci(x):
    import math
    e = math.floor(math.log10(x)); m = f"{x / 10 ** e:.1f}"
    return f"{m[:-2] if m.endswith('.0') else m} x 10^{e}"

print(f"FineWeb-Edu keeps {edu / raw * 100:.1f}% of FineWeb; a {big(d)}-token run makes {d / edu:.2f} passes over it and {d / raw:.2f} over FineWeb")
print(f"ablation compute: 6 x N x D = {sci(6 * n * d)} FLOPs, the same for either pool")
print(f"classifier speed: {big(raw / 6000)} tokens per GPU hour")
print(f"relative gain: MMLU {(37 - 33) / 33 * 100:.1f}%, ARC {(57 - 46) / 46 * 100:.1f}%; Matrix needed {300 / 38:.1f} times the tokens")
print(f"phi-1-base against the plain-data run: {51 / 76:.2f} of the tokens, {770 / 1090:.2f} of the GPU hours")

# a pool of documents, each with a hidden quality; a noisy scorer ranks them; keep the top share (Park-Miller random numbers, the same as the page's)
x = 7
def rnd():
    global x
    x = x * 48271 % 2147483647
    return x / 2147483647
docs = []
for _ in range(10000):
    q = rnd(); e = rnd()
    docs.append((q, q + 0.35 * (2 * e - 1)))
by_score = sorted(range(len(docs)), key=lambda i: -docs[i][1])
by_true = sorted(range(len(docs)), key=lambda i: -docs[i][0])
mean = lambda idx: sum(docs[i][0] for i in idx) / len(idx)
print(f"mean quality of the whole pool: {mean(range(len(docs))):.3f}")
for f in (1, 0.5, 0.25, 0.1, 0.05):
    k = round(f * len(docs)); sel = by_score[:k]
    ep = 2 * len(docs) / k
    good = sum(1 for i in sel if docs[i][0] >= 0.8) / k
    print(f"keep {f * 100:.0f}%: mean quality {mean(sel):.3f} (perfect scorer {mean(by_true[:k]):.3f}), {good * 100:.1f}% truly good, {ep:.1f} passes{' (over the cap)' if ep > 4 else ''}")
print(f"smallest safe keep: {2 / 4 * 100:.1f}%")
