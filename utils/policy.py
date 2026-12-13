"""Search draft policies with measured round costs (2026-11-18): which matches to draft on, and how long."""
import sys
sys.argv = [sys.argv[0], 'data', '0']
exec(open('simulate.py').read().split('def main():')[0])

PLAIN = 24.0
def cost_linear(n, u):
    return PLAIN + 13.0 * (n - 1)
def cost_union(n, u):
    return PLAIN * (0.51 + 0.49 * u / 384.0) + 8.2 * (n - 1)
MODELS = {'linear 24+13(n-1)': cost_linear, 'union + 8.2/pos': cost_union}

names = sorted(p.stem for p in data.glob('*.tokens'))
loaded = {n: load(n) for n in names}
kinds = sorted({n.rstrip('0123456789') for n in names})

def run(name, policy, cost):
    prompt, tokens, experts = loaded[name]
    draft = CopyDraft(tokens)
    end = len(tokens)
    i = prompt + 1
    made, ms = 0, 0.0
    misses = 0
    while i < end:
        d, matched = draft.draft(i, 8)
        k = policy(matched, misses)
        d = d[:k][: max(0, end - i - 1)]
        m = 0
        while m < len(d) and d[m] == tokens[i + m]:
            m += 1
        n = len(d) + 1
        row = i - 1 - (prompt - 1)
        u = union(experts, row, min(n, len(experts) - row))
        ms += cost(n, u)
        if d:
            misses = misses + 1 if m == 0 else 0
        got = min(m + 1, end - i)
        made += got
        i += got
    return made, ms

def speeds(policy, cost):
    out = {}
    for kind in kinds + ['all']:
        made = ms = 0.0
        for name in names:
            if kind == 'all' or name.startswith(kind):
                a, b = run(name, policy, cost)
                made += a; ms += b
        out[kind] = PLAIN * made / ms
    return out

def fixed(m0, k):
    return lambda matched, misses: k if matched >= m0 else 0
def by_match(m0, small, mid, big):
    return lambda matched, misses: 0 if matched < m0 else (big if matched >= 12 else (mid if matched >= 8 else small))

policies = {}
for m0 in (3, 4, 6, 8, 12, 16):
    for k in (1, 2, 3, 4, 7):
        policies[f'match>={m0}, k={k}'] = fixed(m0, k)
for m0 in (4, 6, 8):
    policies[f'match>={m0}, k 2/5/7 by match'] = by_match(m0, 2, 5, 7)
    policies[f'match>={m0}, k 1/4/7 by match'] = by_match(m0, 1, 4, 7)
policies['qwen-vx today (3:2, 4-7:5, 8+:7)'] = lambda m, s: 0 if m < 3 else (2 if m == 3 else (5 if m < 8 else 7))

for label, cost in MODELS.items():
    print(f'== round cost: {label}; speed against plain decoding')
    rows = []
    for name, pol in policies.items():
        s = speeds(pol, cost)
        rows.append((s['all'], min(s[k] for k in kinds), name, s))
    for all_, worst, name, s in sorted(rows, reverse=True)[:8] + [r for r in rows if r[2].startswith('qwen-vx')]:
        print(f'{name:34} all {all_:.3f}  worst kind {worst:.3f}  ' + '  '.join(f'{k} {s[k]:.2f}' for k in kinds))
    safe = [r for r in rows if r[1] >= 0.995]
    if safe:
        b = max(safe)
        print(f'best with no kind below 0.995: {b[2]}: all {b[0]:.3f}')
