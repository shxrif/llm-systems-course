# Lesson 8.21a, training agents with RL: a batch of agent episodes (tool calls, tool results, sandbox waits), the loss mask, and a tiny counter task.
# Stdlib only. Run: python3 t8-training-agents-rl.py   (change SEED, the token ranges, the waits or SHAPE below and run again)
# All times are FLOORS by the lesson's model (the H100's peak speeds). The episodes, the waits and the counter task are made up and seeded. Nothing here ran on a GPU.
import math

MUL, MOD = 48271, 2147483647                      # Park-Miller random numbers, the same as in the lesson's JavaScript
WEIGHT_BYTES = 16381470720                        # "total_size" of the Qwen3-8B weight index (BF16 files)
VOCAB, HIDDEN, LAYERS, KV_HEADS, HEAD_DIM = 151936, 4096, 36, 8, 128
BANDWIDTH = 3.35 * 1e12                           # H100 SXM memory, bytes per second
DENSE_FLOPS = (1979 * 1e12) / 2                   # BF16 dense peak: the datasheet's sparse figure halved
PARAMS = WEIGHT_BYTES / 2 - VOCAB * HIDDEN * 2    # weights that every token is multiplied by (no embedding rows)
PER_TOKEN = 2 * LAYERS * KV_HEADS * HEAD_DIM * 2  # bytes of K and V per token, BF16

PROMPTS, GROUP, PROMPT_TOKENS, SEED, MAX_CALLS = 16, 8, 300, 9, 4
MODEL_TOK, TOOL_TOK, FINAL_TOK = (40, 200), (100, 600), (30, 120)
LATENCY = [(500, 2000, 70), (2000, 8000, 25), (8000, 30001, 5)]   # (low ms, high ms, percent): the sandbox wait of one call
N = PROMPTS * GROUP
RUNS, CSEED, MAX_TARGET, MAX_STEP, BUDGET, SHAPE, DEMO_TARGET, DEMO_SEED = 4000, 3, 9, 3, 4, 0.1, 7, 17

def fmt_int(n): return f'{int(n + 0.5):,}'
f1 = lambda x: f'{x:.1f}'
f2 = lambda x: f'{x:.2f}'
f3 = lambda x: f'{x:.3f}'

def make_rng(seed):
    x = seed
    def nxt():
        nonlocal x
        x = (x * MUL) % MOD
        return x
    return nxt

def step_floor(tokens, kv_read, kv_write):
    compute = (2 * tokens * PARAMS) / DENSE_FLOPS
    memory = (WEIGHT_BYTES + kv_read + kv_write) / BANDWIDTH
    return max(compute, memory)

def prefill_floor(tokens): return (2 * PARAMS * tokens) / DENSE_FLOPS

def episodes():
    nxt, out = make_rng(SEED), []
    for _ in range(N):
        calls = 1 + nxt() % MAX_CALLS
        model, tool, wait = [], [], []
        for _ in range(calls):
            model.append(MODEL_TOK[0] + nxt() % (MODEL_TOK[1] - MODEL_TOK[0] + 1))
            tool.append(TOOL_TOK[0] + nxt() % (TOOL_TOK[1] - TOOL_TOK[0] + 1))
            pick = nxt() % 100
            acc, b = 0, LATENCY[-1]
            for bk in LATENCY:
                acc += bk[2]
                if pick < acc:
                    b = bk
                    break
            wait.append(b[0] + nxt() % (b[1] - b[0]))
        final = FINAL_TOK[0] + nxt() % (FINAL_TOK[1] - FINAL_TOK[0] + 1)
        out.append(dict(calls=calls, model=model, tool=tool, wait=wait, final=final))
    return out

E = episodes()
model_of = lambda e: sum(e['model']) + e['final']
tool_of = lambda e: sum(e['tool'])
wait_of = lambda e: sum(e['wait']) / 1000
sum_model, sum_tool = sum(model_of(e) for e in E), sum(tool_of(e) for e in E)
completion = sum_model + sum_tool
calls = sum(e['calls'] for e in E)
mean_completion = completion / N
step = step_floor(N, N * (PROMPT_TOKENS + mean_completion / 2) * PER_TOKEN, N * PER_TOKEN)
engine_s, prefill_s = (sum_model / N) * step, prefill_floor(sum_tool)
own = [model_of(e) * step + prefill_floor(tool_of(e)) + wait_of(e) for e in E]
slowest = max(own)
slow_ep = E[own.index(slowest)]
wait_all = sum(wait_of(e) for e in E)
train_tokens = N * PROMPT_TOKENS + completion
train_s = (6 * PARAMS * train_tokens) / (DENSE_FLOPS)
tool_train_share = sum_tool / train_tokens

print(f'batch: {N} episodes ({PROMPTS} prompts x {GROUP}), prompt {PROMPT_TOKENS} tokens, {calls} tool calls, mean {f2(calls / N)} calls an episode')
print(f'tokens: model {fmt_int(sum_model)}, tool results {fmt_int(sum_tool)}, tool share of the completion {f1(sum_tool / completion * 100)}%')
print(f'loss tokens: {fmt_int(sum_model)} with the tool mask, {fmt_int(completion)} without; share of all trained positions {f1(sum_model / train_tokens * 100)}% and {f1(completion / train_tokens * 100)}%')
print(f'train one pass over all {fmt_int(train_tokens)} tokens: {f2(train_s)} s floor, of which tool-result tokens {f2(train_s * tool_train_share)} s ({f1(tool_train_share * 100)}%)')
print(f'decode the model tokens: full-batch step {f3(step * 1000)} ms, {f2(engine_s)} s floor; prefill the tool results: {f3(prefill_s)} s floor')
print(f'sandbox waits (made up): mean {f1(wait_all / N)} s an episode, {f2(wait_all / calls)} s a call, longest {f1(max(wait_of(e) for e in E))} s')
print(f'slowest episode: {f1(slowest)} s, of which waiting {f1(wait_of(slow_ep) / slowest * 100)}%; engine busy {f1((engine_s + prefill_s) / slowest * 100)}% if the batch waits for it')

# the counter task: reset(target), one tool that adds a step, get_reward
def run_honest(nxt, target):
    counter = n = 0
    while n < BUDGET and counter < target:
        counter += 1 + nxt() % MAX_STEP
        n += 1
    return dict(calls=n, success=counter == target)

nxt = make_rng(CSEED)
succ = tot_calls = fail_calls = smart_calls = 0
for _ in range(RUNS):
    target = 1 + nxt() % MAX_TARGET
    r = run_honest(nxt, target)
    succ += 1 if r['success'] else 0
    tot_calls += r['calls']
    if not r['success']: fail_calls += r['calls']
    smart_calls += math.ceil(target / MAX_STEP)
q, c, cs = succ / RUNS, tot_calls / RUNS, smart_calls / RUNS
print(f'counter task, {RUNS} random-policy runs: success {f3(q)}, {f2(c)} calls a run, {f2(cs)} calls for a policy that always wins')

def advantages(R):
    m = sum(R) / len(R)
    sd = math.sqrt(sum((v - m) ** 2 for v in R) / len(R))
    return [0 for _ in R] if sd == 0 else [(v - m) / sd for v in R]

nxt = make_rng(DEMO_SEED)
rolls = [run_honest(nxt, DEMO_TARGET) for _ in range(GROUP)]
R = [1 if r['success'] else 0 for r in rolls]
print(f'group of {GROUP} on target {DEMO_TARGET}: wins {sum(R)}, rewards {" ".join(str(v) for v in R)}, advantages {" ".join(f2(a) for a in advantages(R))}')
print(f'chance a group of {GROUP} has no signal at that rate: {f1((q ** GROUP + (1 - q) ** GROUP) * 100)}%')
rows = [('honest random', q, q + SHAPE * c, q + SHAPE * c), ('hack: call with step zero', 0, SHAPE * BUDGET, 0), ('always wins', 1, 1 + SHAPE * cs, 1 + SHAPE * cs)]
for name, a, b, d in rows:
    print(f'reward, {name}: outcome only {f3(a)}, +{SHAPE} per valid call {f3(b)}, +{SHAPE} per call that moved the counter {f3(d)}')
print(f'break-even weight per valid call: {f3(q / (BUDGET - c))}; an honest failed run earns {f3(SHAPE * fail_calls / (RUNS - succ))} with the per-call bonus')
