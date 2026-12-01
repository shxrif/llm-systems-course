# Lesson 5.14: who goes next? Two seats, six requests waiting at step 0 (answer lengths in tokens);
# each step writes one token per seat. A request's wait is the step it starts.
answers = {"A": 40, "B": 8, "C": 30, "D": 6, "E": 10, "F": 4}
SEATS = 2


def serve(order):
    free, rows = [0] * SEATS, []
    for r in order:
        k = free.index(min(free))
        rows.append((r, free[k], free[k] + answers[r]))
        free[k] += answers[r]
    return rows


def jain(xs):                                  # Jain's fairness index (RFC 5166)
    return sum(xs) ** 2 / (len(xs) * sum(x * x for x in xs))


for name, order in [("first-come", list(answers)), ("shortest-first", sorted(answers, key=answers.get))]:
    rows = serve(order)
    wait = sum(s for _, s, _ in rows) / len(rows)
    done = sum(e for _, _, e in rows) / len(rows)
    fair = jain([answers[r] / e for r, _, e in rows])   # rate = tokens / steps until done
    print(f"{name:14}: average wait {wait:.2f}, average finish {done:.2f}, Jain {fair:.3f}")

# Starvation: one seat, a 30-token request, a 3-token request always waiting; boost after 12 steps
LONG, SHORT, LIMIT, HORIZON = 30, 3, 12, 60
for boost in (False, True):
    t, start = 0, None
    while t < HORIZON:
        if start is None and boost and t >= LIMIT:
            start, t = t, t + LONG
            continue
        t += SHORT
    print(f"boost {boost!s:5}: long request starts at {start}")
