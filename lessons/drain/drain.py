# Bad replicas and draining (lesson 5.44): drain time, probe windows, the start-up trap and a seeded toy. Standard library only.
itl_ms = 26.6                                     # mean inter-token time: Qwen3-32B, one H100, llm-d benchmark (a mean, not a floor)
grace = 30                                        # Kubernetes default terminationGracePeriodSeconds
print(f"about {int(grace * 1000 // itl_ms):,} tokens fit in the {grace} s default grace period at {itl_ms} ms")
for left in (256, 1024, 4096, 16000):
    s = left * itl_ms / 1000
    print(f"{left:,} tokens left x {itl_ms} ms = {s:.1f} s; fits the {grace} s default: {'yes' if s <= grace else 'no'}")

for name, fails, every in (("vLLM guide startup probe", 120, 10), ("llm-d startup probe", 60, 30), ("llm-d liveness probe", 3, 10), ("llm-d readiness probe", 3, 5)):
    print(f"{name}: {fails} x {every} s = {fails * every:,} s")

delay, cold, cold2 = 60, 155.0, 277.4             # vLLM guide liveness delay; cold starts measured on two other clusters
kill = delay + 3 * 10
print(f"liveness kills at {delay} s + 3 x 10 s = {kill} s; a {cold:.1f} s cold start is {cold - kill:.1f} s too slow, a {cold2:.1f} s one {cold2 - kill:.1f} s")
need = 55 + 10
print(f"hook 55 s + stop 10 s = {need} s against a grace period of 60 s: {'killed' if need > 60 else 'fine'}")

ttft, latency = 12341.7, 20076.6                  # mean time to first token and mean latency, same run
print(f"before the first token: {ttft:,.1f} ms of {latency:,.1f} ms = {ttft / latency:.0%}; about {round(ttft / latency * 100)} of 100 in-flight requests can still be retried")

# Toy 1: 16 requests are mid-answer when the stop signal arrives. Tokens left are drawn 1 to 4096 (Park-Miller, seed 7).
x, left = 7, []
for _ in range(16):
    x = x * 48271 % 2147483647
    left.append(1 + x % 4096)
secs = [t * itl_ms / 1000 for t in left]
longest = max(left)
print(f"toy: longest answer has {longest:,} tokens left = {longest * itl_ms / 1000:.1f} s")
for timeout in (0, 30, 120):
    done = 0 if timeout == 0 else sum(1 for s in secs if s <= timeout)
    mode = 'abort' if timeout == 0 else 'drain'
    print(f"--shutdown-timeout {timeout} ({mode}): {done} of 16 finish, {16 - done} aborted; needs a grace period above {10 + timeout + 5} s with a 10 s pre-stop wait")

# Toy 2: four copies behind a router, 4 requests a second for 600 s; copy 3 fails every request from second 60.
def run(policy):
    x, n = 7, 2400
    run_, until, k = [0] * 4, [-1.0] * 4, [0] * 4
    failed = ejections = 0
    for i in range(n):
        t = i * 0.25
        avail = [r for r in range(4) if until[r] <= t] or [0, 1, 2, 3]
        x = x * 48271 % 2147483647
        r = avail[x % len(avail)]
        bad = r == 3 and t >= 60
        failed += bad
        if policy == 'none':
            continue
        if not bad:
            run_[r] = 0; k[r] = 0
            continue
        run_[r] += 1
        if policy == 'sglang' and run_[r] >= 3:
            until[r] = t + 30; ejections += 1
        if policy == 'llmd' and run_[r] >= 5:
            k[r] += 1; until[r] = t + min(30 * k[r], 300); run_[r] = 0; ejections += 1
    return n, failed, ejections
for policy, label in (('none', 'no ejection'), ('sglang', 'SGLang-style: 3 failures, 30 s cool-down'), ('llmd', 'llm-d-style: 5 failures, 30 s growing to 300 s')):
    n, failed, ejections = run(policy)
    print(f"{label}: {failed:,} of {n:,} requests failed, {ejections} ejections")
