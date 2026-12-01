# Lesson 8.1: a toy base model that continues a question, and what a few demonstrations change. Standard library only.
# The counts are invented (ours); the dataset sizes are the InstructGPT paper's (Table 6) and Llama 2's (section 3.1).
sft = 11295 + 1430
rm = 6623 + 26584
ppo = 31144
print(f"InstructGPT training prompts: SFT {11295} + {1430} = {sft}; reward model {6623} + {26584} = {rm}; PPO {ppo}")
print(f"size: {175e9 / 1e9:.1f} B against {1.3e9 / 1e9:.1f} B = {175e9 / 1.3e9:.1f} times; Llama 2 SFT annotations {27540}, {27540 / sft:.1f} times the InstructGPT SFT prompts")

KINDS = "QAXE"
PRE = {"Q": [5500, 2500, 1500, 500], "A": [3000, 2000, 3000, 2000], "X": [2000, 1000, 6000, 1000]}
RUNS, MAXL, SEED = 20000, 6, 5

def rows(n):
    q, a = list(PRE["Q"]), list(PRE["A"])
    q[1] += n      # a demonstration is question, answer, end
    a[3] += n
    return {"Q": q, "A": a, "X": PRE["X"]}

def simulate(n):
    R = rows(n)
    x = SEED
    answered = clean = run_on = line_sum = 0
    def draw(row):
        nonlocal x
        x = x * 48271 % 2147483647
        i = x % sum(row)
        for k, c in enumerate(row):
            if i < c:
                return KINDS[k]
            i -= c
    for _ in range(RUNS):
        state, lines, first, ended = "Q", 0, None, False
        while lines < MAXL:
            k = draw(R[state])
            if k == "E":
                ended = True
                break
            lines += 1
            if first is None:
                first = k
            state = k
        answered += first == "A"
        clean += first == "A" and lines == 1 and ended
        run_on += not ended
        line_sum += lines
    q, a = R["Q"], R["A"]
    ef = q[1] / sum(q)
    return n, ef, ef * (a[3] / sum(a)), answered / RUNS, clean / RUNS, run_on / RUNS, line_sum / RUNS

for n in (0, 1000, 5000):
    n, ef, ec, an, cl, ro, ml = simulate(n)
    print(f"SFT demonstrations {n}: exact: answer first {ef * 100:.1f} percent, answer then stop {ec * 100:.1f} percent; simulated {RUNS} runs: answered {an * 100:.1f} percent, answered and stopped {cl * 100:.1f} percent, ran to the limit {ro * 100:.1f} percent, mean lines {ml:.2f}")
