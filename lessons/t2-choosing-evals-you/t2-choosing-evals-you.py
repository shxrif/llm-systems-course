# Lesson 2.22: how much do small-run scores tell you? Two recipes, eight checkpoints, three question formats.
# Made-up accuracy curves, standard library only. Park-Miller random numbers, the same as the page's.
import math
seed, ckpts, a0, a_step, delta, seed_sd = 11, 8, 0.15, 0.1, 0.04, 0.03
chance, span, mcf_start, fg_start = 0.25, 0.5, 0.5, 0.55
early, final, trials, z95 = 2, 7, 2000, 1.96
ns, seed_counts, demo_n, demo_runs = (100, 1000, 10000), (1, 3, 5), 1000, 5
x = seed
def rng():
    global x
    x = x * 48271 % 2147483647
    return x
def z():
    s = 0
    for _ in range(12): s += rng() / 2147483647
    return s - 6                                   # sum of twelve uniforms, minus six: mean 0, sd 1
ability = lambda t: a0 + a_step * t
def p_of(f, a):
    if f == 'cf': return chance + span * a
    if f == 'mcf': return chance + span * max(0, (a - mcf_start) / (1 - mcf_start))
    return span * max(0, (a - fg_start) / (1 - fg_start))
def slope(f, a):
    if f == 'cf': return span
    if f == 'mcf': return span / (1 - mcf_start) if a > mcf_start else 0
    return span / (1 - fg_start) if a > fg_start else 0
se = lambda p, n: math.sqrt((p * (1 - p)) / n)
floor_of = {'cf': chance, 'mcf': chance, 'fg': 0}

for n in (100, 500, 1000, 5000, 10000):
    e = se(0.5, n)
    print(f"n={n}: standard error {e * 100:.2f} points, 95% range +-{z95 * e * 100:.1f}, gap to call real {z95 * math.sqrt(e * e + e * e) * 100:.1f}")

def run(f, t, n, shift):
    p = p_of(f, ability(t) + shift + seed_sd * z())
    return min(1, max(0, p + se(p, n) * z()))
demo = [run('cf', final, demo_n, 0) for _ in range(demo_runs)]
print(f"five cloze runs of one recipe, last checkpoint, {demo_n} questions: " + ' '.join(f"{v * 100:.1f}" for v in demo))
for f in ('cf', 'mcf', 'fg'):
    ps = [p_of(f, ability(t)) for t in range(ckpts)]
    above = sum(1 for p in ps if p - floor_of[f] > z95 * se(p, demo_n))
    print(f"{f}: " + ' '.join(f"{p * 100:.1f}" for p in ps) + f"; clearly above chance at {demo_n} questions: {above} of {ckpts}")
for f in ('cf', 'mcf', 'fg'):
    for t in (early, final):
        for n in ns:
            for seeds in seed_counts:
                wins2 = 0
                for _ in range(trials):
                    a = sum(run(f, t, n, 0) for _ in range(seeds)) / seeds
                    b = sum(run(f, t, n, delta) for _ in range(seeds)) / seeds
                    wins2 += 2 if b > a else 1 if b == a else 0
                print(f"{f} checkpoint {t}, {n} questions, {seeds} runs per recipe: B ranked above A in {(wins2 * 100 + trials) // (2 * trials)} of 100 trials")
for n in ns:
    a = ability(final); p = p_of('cf', a); sd = slope('cf', a) * seed_sd; q = se(p, n)
    print(f"cloze, last checkpoint, {n} questions, one run: seed noise {sd * 100:.1f}, question noise {q * 100:.1f}, one score {math.sqrt(sd * sd + q * q) * 100:.1f}, gap {slope('cf', a) * delta * 100:.1f}, wobble of the gap {math.sqrt(2 * (sd * sd + q * q)) * 100:.1f}")
for k in (1, 2, 4, 6):
    f = (1 + 2 / k) / 3
    print(f"K={k}: variance factor {f:.3f}, cut {1 - f:.3f}")
# Reporting rules: an interval over questions, a paired gap at assumed correlations, a range over assumed prompt-format shifts.
pf = p_of('cf', ability(final)); ef = se(pf, demo_n); gap_score = slope('cf', ability(final)) * delta
print(f"cloze, last checkpoint, {demo_n} questions: score {pf * 100:.1f}, standard error {ef * 100:.2f}, 95% range {(pf - z95 * ef) * 100:.1f} to {(pf + z95 * ef) * 100:.1f}, recipe gap {gap_score * 100:.1f}")
for rho in (0, 0.5, 0.8):
    half = z95 * math.sqrt(2 * ef * ef * (1 - rho))
    print(f"correlation {rho}: the gap must beat {half * 100:.1f} points, clears: {half < gap_score}")
scores = [pf + d for d in (-0.04, -0.01, 0, 0.02, 0.05)]
print(f"five prompt formats: {min(scores) * 100:.1f} to {max(scores) * 100:.1f}, spread {(max(scores) - min(scores)) * 100:.1f}")
