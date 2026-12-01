# Lesson 5.11: static vs continuous batching, then one step under a token budget.
# Part 1: a toy with 4 lanes and 8 waiting requests. Each step writes one token per running request;
# prefill is left out of the timing so the two schedules compare answers only.
# Part 2: the real numbers for Qwen3-8B on one H100 SXM 80GB with vLLM 0.34's API-server defaults.
import math

LANES = 4
answers = {"A": 12, "B": 40, "C": 8, "D": 20, "E": 16, "F": 6, "G": 30, "H": 10}
total = sum(answers.values())


def static():
    ids, t, starts = list(answers), 0, {}
    for i in range(0, len(ids), LANES):
        batch = ids[i:i + LANES]
        for r in batch:
            starts[r] = t
        t += max(answers[r] for r in batch)       # the batch ends with its longest answer
    return t, starts


def continuous():
    free, starts = [0] * LANES, {}
    for r in answers:                              # a free lane takes the next request at once
        lane = free.index(min(free))
        starts[r] = free[lane]
        free[lane] += answers[r]
    return max(free), starts


for name, (steps, starts) in [("static", static()), ("continuous", continuous())]:
    print(f"{name:10}: {steps} steps, lanes busy {total / (LANES * steps) * 100:.1f}%, E starts at step {starts['E']}")

# Padding: the first batch's prompts, padded to the longest
prompts = [6, 12, 3, 9]
print(f"padded prompts : {len(prompts) * max(prompts)} slots, {len(prompts) * max(prompts) - sum(prompts)} padding")

# Step 8: C has finished; A, B, D decode one token each; E joins with a 10-token prompt
rows = [1, 1, 1, 10]
cu = [0]
for n in rows:
    cu.append(cu[-1] + n)
print(f"step 8, padded : {len(rows) * max(rows)} slots for {sum(rows)} tokens; ragged: {sum(rows)} tokens, cumulative lengths {cu}")

# One step under a token budget: running requests first, then the prompt gets what is left
BUDGET = 16
for prompt in (10, 20):
    left = BUDGET - 3
    now = min(prompt, left)
    print(f"budget {BUDGET}, prompt {prompt}: {now} prompt tokens now, {prompt - now} next step")

# Part 2: the real server
per_token = 2 * 8 * 128 * 2 * 36               # Qwen3-8B in BF16, bytes per token (lesson 5.7)
room = 81_559 * 2**20 - 16_381_470_720        # H100 SXM 80GB minus the weights
pool = room // (16 * per_token)               # blocks of 16 tokens (lesson 5.8)
chats, length, budget = 57, 8_192, 8_192      # 57 chats of 8,192 tokens; vLLM 0.34 server budget on an H100
used = chats * math.ceil(length / 16)
new_prompt = 8_010                            # lesson 5.9's prompt
print(f"budget left    : {budget - chats:,} tokens")
print(f"free blocks    : {pool - used} (newcomer needs {math.ceil(new_prompt / 16)})")
