# Five ways to look inside (lesson 9.1): one tiny network with a used unit and a decoy unit, tried with each method. Standard library only.
seed, n = 11, 2000                                # Park-Miller random numbers, the same as the page's
x = seed
pairs = []
for _ in range(n):
    x = x * 48271 % 2147483647
    a = x % 10
    x = x * 48271 % 2147483647
    pairs.append((a, x % 10))

def units(a, b): return a + b, a - b             # h_sum (the output reads it), h_diff (the output ignores it)
def out(h_sum, h_diff): return 1 if h_sum >= 10 else 0

ones = sum(out(*units(a, b)) for a, b in pairs)
print(f"{n} pairs: the output is one for {ones} of {n} ({ones / n:.1%}); it equals the rule a + b >= 10 on all {n}: {all(out(*units(a, b)) == (a + b >= 10) for a, b in pairs)}")

# saliency: how much each unit moves when one input goes up by one
da = [abs(units(5 + 1, 5)[k] - units(5, 5)[k]) for k in (0, 1)]
db = [abs(units(5, 5 + 1)[k] - units(5, 5)[k]) for k in (0, 1)]
print(f"saliency, one step up: h_sum moves {da[0]} for a and {db[0]} for b; h_diff moves {da[1]} for a and {db[1]} for b")

# feature visualisation: the input that makes each unit largest
grid = [(a, b) for a in range(10) for b in range(10)]
top_sum = max(grid, key=lambda p: units(*p)[0])
top_diff = max(grid, key=lambda p: units(*p)[1])
print(f"most-liked input: h_sum peaks at a={top_sum[0]}, b={top_sum[1]} ({units(*top_sum)[0]}); h_diff peaks at a={top_diff[0]}, b={top_diff[1]} ({units(*top_diff)[1]})")

# probe: predict t = (a > b) from one unit with the best single threshold
t = [a > b for a, b in pairs]
base = max(sum(t), n - sum(t)) / n
def best(vals):
    top = 0
    for cut in range(-10, 21):
        hit = sum((v >= cut) == y for v, y in zip(vals, t))
        top = max(top, hit, n - hit)
    return top / n
p_diff, p_sum = best([units(a, b)[1] for a, b in pairs]), best([units(a, b)[0] for a, b in pairs])
print(f"probe for a > b: always the common answer {base:.1%}; from h_sum {p_sum:.1%}; from h_diff {p_diff:.1%}")

# patching: copy one unit's value from the next pair into this pair's run, then read the output
chg_sum = chg_diff = 0
for i in range(n):
    a, b = pairs[i]
    s, d = units(a, b)
    s2, d2 = units(*pairs[(i + 1) % n])
    base_out = out(s, d)
    chg_sum += out(s2, d) != base_out
    chg_diff += out(s, d2) != base_out
print(f"patching one unit from another run: h_diff changes the output {chg_diff} of {n} times; h_sum changes it {chg_sum} of {n} times ({chg_sum / n:.1%})")
