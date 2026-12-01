# Running out of data (lesson 7.11): what repeated tokens are worth, by the paper's decay formula and its fitted loss. Standard library only.
import math

def count(n):
    if n >= 1e12: return f"{n / 1e12:.2f}".rstrip('0').rstrip('.') + " trillion"
    if n >= 1e9: return f"{n / 1e9:.1f}".rstrip('0').rstrip('.') + " billion"
    return f"{n / 1e6:.0f} million"

E, A, B, alpha, beta = 1.87, 521, 1488, 0.353, 0.353         # the paper's fit on C4 (equation 20), as printed
RSTAR = 15                                                    # the paper's R_D*: about 15 repetitions
SIX = 6                                                       # FLOPs per parameter per token
U = 100e9                                                     # unique tokens we pretend to own (our choice)

effective = lambda u, reps, rstar=RSTAR: u + u * rstar * (1 - math.exp(-reps / rstar))
loss = lambda n, d: E + A / n ** alpha + B / d ** beta
n = (A / B) ** (1 / alpha) * U                                # the size equation 3 picks for U read once
print(f"model for {count(U)} unique tokens: {count(n)} parameters, {U / n:.1f} tokens per parameter; one pass costs {SIX * n * U:.2e} FLOPs")

prev = None
for e in (1, 2, 4, 8, 16, 32, 64):
    reps = e - 1; d = effective(U, reps); l = loss(n, d)
    gain = "" if prev is None else f", {(prev[1] - l) / (e - prev[0]):.4f} lower per extra pass"
    print(f"{e} passes: {count(e * U)} read, {count(d)} effective ({d / (e * U) * 100:.1f}% of it), loss {l:.3f}, next repeat worth {math.exp(-reps / RSTAR) * 100:.1f}%{gain}")
    prev = (e, l)

floor = U * (1 + RSTAR)
print(f"no number of passes can beat {count(floor)} fresh tokens: loss {loss(n, floor):.3f}; half-value point at {RSTAR * math.log(2):.1f} repeats")

print("the paper's hand example (one unit, constant 3, four repeats):",
      f"{effective(1, 4, 3):.2f} by the approximation, {1 + 0.75 * 4 * (1 - 0.75 ** 4):.2f} exact; a hundred repeats give {effective(1, 100, 3):.1f}")

for k in (1, 4, 16, 64, 256):
    print(f"budget {k}x the one-pass budget: {math.sqrt(k):.0f} passes, {count(math.sqrt(k) * U)} tokens, {count(math.sqrt(k) * n)} parameters")
