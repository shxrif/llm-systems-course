# Hiding the CPU (lesson 5.21a): how much a decode step shrinks when the CPU prepares step N+1 while the GPU runs step N. Standard library only.
g = 4.9274494853731345           # ms: floor of one Qwen3-8B decode step (the page's math.js, lesson 5.12's model)
gs = 0.38495063880597015         # ms: floor of one Qwen3-0.6B step (lesson 5.25's math.js)
speedup = 1.1                    # SGLang v0.4 release post: "a 1.1x speedup"
c = (speedup - 1) * g
print(f"GPU step {g:.2f} ms; a {speedup}x gain implies CPU work of {c:.2f} ms per step, {c / (c + g):.1%} of the serial step")
print(f"Qwen3-0.6B step {gs:.2f} ms: the same CPU work is {c / gs:.2f} times the GPU step, so overlap gives {(c + gs) / max(c, gs):.2f}x and hides {min(c, gs):.2f} ms")

steps, seed, sync_every = 2000, 7, 10          # Park-Miller random numbers, the same as the page's
for ratio in (0.1, 0.5, 1.0, 1.5):             # mean CPU time as a share of the GPU step
    x = seed
    serial = overlap = mixed = 0.0
    for i in range(steps):
        x = x * 48271 % 2147483647
        cpu = ratio * g * (0.5 + x / 2147483647)
        serial += cpu + g
        overlap += max(cpu, g)
        mixed += cpu + g if i % sync_every == 0 else max(cpu, g)
    print(f"CPU {ratio:.1f} x GPU: serial {serial:.1f} ms, overlap {overlap:.1f} ms ({serial / overlap:.2f}x), every {sync_every}th step serial {mixed:.1f} ms ({serial / mixed:.2f}x)")
