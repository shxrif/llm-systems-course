# The gateway (lesson 5.44a): retries, jitter, a token bucket, a semantic cache and a chaos test. All made-up traffic. Standard library only.
import math

MUL, MOD = 48271, 2147483647                      # Park-Miller random numbers, the same as the page's
def rng(seed):
    x = [seed]
    def nxt():
        x[0] = x[0] * MUL % MOD
        return x[0]
    return nxt

batch, reply_tokens = 32, 60
win_b = 0.00608865448119403                       # s: floor of one step for 32 chats (the page's math.js, lesson 5.12's model)
primary_ms = 296                                  # ms: 60 tokens at the 4.93 ms floor, rounded
cap = (2 * batch) // (reply_tokens * win_b)       # requests per second the two replicas can finish at the floor
cap = int(cap)
print(f"primary reply at the floor: {primary_ms} ms; two replicas finish {cap} requests per second")

# A. retries
tries, layers = 3, 5
print(f"{tries} tries at each of {layers} layers: {tries}^{layers} = {tries ** layers} times the load")
def fluid(policy):
    lam = cap * 80 // 100
    n_tries = 1 if policy == 'none' else 3
    q2 = q3 = ok = attempts = peak = 0
    for t in range(60):
        c = cap // 2 if 20 <= t < 40 else cap
        r2, r3 = q2, q3
        if policy == 'budget':
            allowed = -(-lam * 10 // 100)
            r2 = min(q2, allowed); r3 = min(q3, allowed - r2)
        s_new = min(lam, c); rem = c - s_new
        s2 = min(r2, rem); rem -= s2; s3 = min(r3, rem)
        ok += s_new + s2 + s3; attempts += lam + r2 + r3; peak = max(peak, lam + r2 + r3)
        q2 = lam - s_new if n_tries >= 2 else 0
        q3 = r2 - s2 if n_tries >= 3 else 0
    return lam * 60, ok, attempts, peak
for p in ('none', 'naive', 'budget'):
    req, ok, att, peak = fluid(p)
    print(f"retries {p}: {att:,} attempts for {req:,} requests, peak {peak} a second, {ok:,} succeeded")

# B. jitter
def jitter(with_jitter):
    nxt, buckets = rng(11), {}
    for _ in range(1000):
        t = 0
        for k in range(3):
            w = min(1600, 100 * 2 ** k)
            t += nxt() % (w + 1) if with_jitter else w
            b = t // 10
            buckets[b] = buckets.get(b, 0) + 1
    return max(buckets.values())
print(f"jitter: busiest 10 ms slice holds {jitter(False):,} retries without jitter, {jitter(True):,} with")

# C. a token bucket, 60,000 tokens per minute
nxt, tokens, r = rng(3), 60000, dict(so=0, sn=0, lo=0, ln=0)
for s in range(120):
    tokens = min(60000, tokens + (1000 if s else 0))
    long = nxt() % 5 == 0
    cost = 8000 if long else 800
    if cost <= tokens: tokens -= cost; r['lo' if long else 'so'] += 1
    else: r['ln' if long else 'sn'] += 1
print(f"token bucket: {r['so'] + r['lo']} of 120 accepted, {r['ln']} long refused; a 60-per-minute request limit accepted 120")

# D. a semantic cache
def cosine(a, b):
    d = na = nb = 0.0
    for i in range(len(a)):
        d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]
    return d / (math.sqrt(na) * math.sqrt(nb))
def semantic(th, per_user):
    nxt = rng(5)
    uni = lambda: nxt() / MOD
    def gauss():
        s = 0
        for _ in range(12): s += uni()
        return s - 6
    centers = []
    for _ in range(30):
        base = [gauss() for _ in range(8)]
        centers.append(base)
        centers.append([v + 0.3 * gauss() for v in base])
    store, hits, wrong, leaks = [], 0, 0, 0
    for _ in range(2000):
        intent = nxt() % len(centers); user = nxt() % 10; personal = intent % 4 == 0
        vec = [v + 0.2 * gauss() for v in centers[intent]]
        best, at = -2, -1
        for i, e in enumerate(store):
            if per_user and e[1] != user: continue
            c = cosine(vec, e[0])
            if c > best: best, at = c, i
        if at >= 0 and best >= th:
            hits += 1
            if store[at][2] != intent: wrong += 1
            if personal and store[at][1] != user: leaks += 1
        else: store.append((vec, user, intent))
    return hits, wrong, leaks
for th in (0.8, 0.9, 0.95, 0.98, 0.99):
    a, b = semantic(th, False), semantic(th, True)
    print(f"threshold {th:.2f}: hits {a[0]:,}, wrong {a[1]:,}, leaks {a[2]:,}; per user: hits {b[0]:,}, wrong {b[1]:,}")

# E. a chaos test: the primary fails or goes slow for 400 of 2000 requests; one fallback that is 3 times slower
def chaos(scenario, policy):
    nxt, P = rng(9), primary_ms
    F = P * 3
    consec, open_until, calls, ok = 0, -1, 0, 0
    lat = []
    for i in range(2000):
        a, b = nxt() % 100, nxt() % 100
        now, bad = i * 100, 800 <= i < 1200
        err = bad and scenario == 'down'
        p_ms = 20 if err else (P + a) * (10 if bad and scenario == 'slow' else 1)
        if policy == 'none':
            calls += 1; total = p_ms; good = (not err) and total <= 5000
        elif policy == 'breaker' and now < open_until:
            total = F + b; good = total <= 5000
        else:
            calls += 1
            if (not err) and p_ms <= 500: total = p_ms; consec = 0
            else:
                total = (p_ms if err else 500) + F + b; consec += 1
                if policy == 'breaker' and consec >= 3: open_until = now + 10000; consec = 2
            good = total <= 5000
        if good: ok += 1; lat.append(total)
    lat.sort()
    return ok, lat[math.ceil(0.99 * len(lat)) - 1], calls
for sc in ('down', 'slow'):
    for p in ('none', 'fallback', 'breaker'):
        ok, p99, calls = chaos(sc, p)
        print(f"{sc} {p}: {ok:,} of 2,000 ok, p99 {p99:,} ms, {calls:,} primary calls")
