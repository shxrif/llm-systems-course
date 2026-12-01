# The clocks of a request (lesson 5.4): floors for one chat, then a toy server's TTFT, ITL and TPOT with their p50 and p99. Standard library only.
# Floors (lesson 5.12's model, Qwen3-8B on one H100): the fewest milliseconds a step can take. They are inputs here, copied from the page's math.js.
prefill_ms = 8.423740048105104     # the 600-token prompt in one step
step_ms = 4.927449485373135        # one decode step, one chat, context half-way through a 500-token answer
step32_ms = 6.08865448119403       # one decode step, 32 chats at once
print(f"first token at the earliest {prefill_ms:.2f} ms; gap between tokens {step_ms:.2f} ms; one chat {1000 / step_ms:,.0f} tokens/s")
print(f"32 chats: step {step32_ms:.2f} ms, {1000 / step32_ms:,.0f} tokens/s each, {32 * 1000 / step32_ms:,.0f} tokens/s in all")

# The toy: 1,000 requests. 3 in 100 wait 100 to 499 ms in the queue; each streams 50 gaps; 1 gap in 50 is a stall of 10 steps.
x = 3                              # Park-Miller random numbers, the same as the page's
def nxt():
    global x
    x = x * 48271 % 2147483647
    return x
def pctl(s, p):                    # nearest rank: the smallest value with at least p percent at or below it
    return s[-(-p * len(s) // 100) - 1]
ttft, itl, tpot, e2e = [], [], [], []
with_stall = 0
for _ in range(1000):
    wait = 0
    if nxt() % 100 < 3:
        wait = 100 + nxt() % 400
    first = prefill_ms + wait
    gaps = [step_ms * 10 if nxt() % 50 == 0 else step_ms for _ in range(50)]
    if any(g > step_ms for g in gaps):
        with_stall += 1
    latency = first + sum(gaps)
    ttft.append(first); itl += gaps; tpot.append((latency - first) / len(gaps)); e2e.append(latency)
for name, a in (("ttft", ttft), ("itl", itl), ("tpot", tpot)):
    s = sorted(a)
    print(f"{name}: mean {sum(a) / len(a):.1f} ms, p50 {pctl(s, 50):.1f} ms, p99 {pctl(s, 99):.1f} ms")
print(f"requests with at least one stall: {with_stall:,} of 1,000")

# vLLM's own example of bundled tokens: ITL has two gaps of 40 ms, but five tokens arrive in 180 ms after a 100 ms first token.
print(f"bundled example: TPOT = ({180} - {100}) / ({5} - 1) = {(180 - 100) / (5 - 1):.0f} ms per token")
