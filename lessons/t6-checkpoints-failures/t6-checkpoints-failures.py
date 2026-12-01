# Checkpoints and failures (lesson 6.14): how often a big job stops, what a Qwen3-8B checkpoint costs, and the best save interval, by a seeded run. Standard library only.
import math

# Llama 3 405B paper: unexpected stops in a 54-day window (up to 16K GPUs, all counted as running the whole time)
unexpected, days, gpus_llama = 419, 54, 16384
rate = unexpected / (gpus_llama * days * 24)                      # stops per GPU-hour
print(f"Llama 3 405B: {unexpected} unexpected stops in {days} days = one every {days * 24 / unexpected:.2f} h")
print(f"per GPU-hour: {rate * 1e5:.2f}e-5")
for n in (64, 1024, 16384):
    m = 1 / (rate * n)                                            # hours between stops of the whole job
    print(f"{n:,} GPUs: stop every {m:.1f} h, chance of a stop in a day {(1 - math.exp(-24 / m)) * 100:.1f}%")

# Qwen3-8B checkpoint: BF16 weights (2 bytes) + FP32 copy, momentum, variance (12 bytes) per parameter
psi = 16381470720 / 2                                             # parameters: the index's total_size in BF16
ckpt = psi * (2 + 12)
gpus, write_gbps, restart, run_days, runs, seed = 1024, 2, 600, 7, 100, 7
print(f"checkpoint: {round(ckpt):,} bytes, {ckpt / 1e9:.1f} GB; per GPU on {gpus}: {ckpt / gpus / 1e6:.1f} MB")

m_s = 3600 * gpus_llama * days * 24 // (unexpected * gpus)        # seconds between stops of our job, whole seconds
c_s = int(ckpt // (write_gbps * 1e9))                             # one save, seconds (the job pauses)
best = int(math.floor(math.sqrt(2 * c_s * m_s)))                  # best interval = square root of (2 x save x time between stops)
print(f"save at {write_gbps} GB/s: {c_s} s; stop every {m_s} s; best interval {best} s")

def waste(tau, c, w, m, r):                                       # share of time lost: saving + redoing work + restarting
    return c / tau + (tau / 2 + w + r) / m

def simulate(tau, c, m, r, work, n_runs, x):                      # Park-Miller random numbers, the same as the page's
    wall = fails = 0
    def gap():
        nonlocal x
        x = x * 48271 % 2147483647
        return 1 + math.floor(-m * math.log(x / 2147483647))
    for _ in range(n_runs):
        t = done = 0
        nxt = gap()
        while done < work:
            seg = min(tau, work - done)
            need = seg + (c if done + seg < work else 0)
            if t + need <= nxt:
                t += need; done += seg
            else:
                t = nxt + r; nxt = t + gap(); fails += 1           # the segment in hand is lost
        wall += t
    return (wall - n_runs * work) / (n_runs * work), fails / n_runs

work = run_days * 86400
for a, b in ((1, 8), (1, 4), (1, 2), (1, 1), (2, 1), (4, 1), (8, 1)):
    tau = best * a // b
    over, fails = simulate(tau, c_s, m_s, restart, work, runs, seed)
    print(f"interval {tau} s: simulated {over * 100:.2f}% extra, formula {waste(tau, c_s, 0, m_s, restart) * 100:.2f}%, stops per run {fails:.2f}")

# Asynchronous save: training waits only for the copy of its shard to CPU memory (PCIe, one way, 64 GB/s by our reading of the datasheet)
stage = ckpt / gpus / 64e9
tau_a = max(c_s, math.sqrt(2 * stage * m_s))                      # a save cannot start before the last write is done
print(f"async: copy {stage * 1000:.2f} ms, interval {tau_a:.0f} s, lost share {waste(tau_a, stage, c_s, m_s, restart) * 100:.2f}% against {waste(best, c_s, 0, m_s, restart) * 100:.2f}% for sync")
