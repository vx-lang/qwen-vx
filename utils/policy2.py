"""Refits the draft policy of the qwen-vx app with the round costs measured on 2026-11-18 after the
faster expert kernels (n = 1..16). Replays the recorded greedy tokens with the app's rules: the
draft length comes from the length of the longest match, and after 2 rounds in a row with no
accepted token the app takes plain steps until a longer match turns up."""
import math
import sys

sys.argv = [sys.argv[0], 'data', '0']
exec(open('simulate.py').read().split('def main():')[0])

COSTS = {
    'ctx 2000': (24.50, [26.53, 33.59, 46.92, 53.14, 67.23, 75.52, 90.28, 98.13, 116.58, 125.50, 142.06, 152.04, 171.53, 180.99, 198.41, 208.23]),
    'ctx 0': (21.96, [24.19, 33.90, 46.27, 51.68, 63.77, 69.96, 80.76, 85.69, 99.77, 106.54, 120.85, 128.32, 144.06, 152.59, 172.15, 176.62]),
}

names = sorted(p.stem for p in data.glob('*.tokens'))
loaded = {n: load(n) for n in names}
kinds = sorted({n.rstrip('0123456789') for n in names})
BUCKETS = (4, 6, 8, 12, 16)


def run(name, table, cost):
    """Tokens made and ms taken on prompt `name`; table maps a match bucket to a draft length."""
    plain, rounds = cost
    prompt, tokens, _ = loaded[name]
    draft = CopyDraft(tokens)
    end = len(tokens)
    i = prompt + 1
    made, ms = 0, 0.0
    misses, missed_length = 0, 0
    while i < end:
        d, matched = draft.draft(i, 16)
        if misses >= 2 and matched > missed_length:
            misses = 0
        k = 0
        for b in BUCKETS:
            if matched >= b:
                k = table[b]
        if misses >= 2:
            k = 0
        d = d[:k][: max(0, end - i - 1)]
        if not d:
            ms += plain
            made += 1
            i += 1
            continue
        m = 0
        while m < len(d) and d[m] == tokens[i + m]:
            m += 1
        ms += rounds[len(d)]
        if m == 0:
            misses, missed_length = misses + 1, matched
        else:
            misses = 0
        got = min(m + 1, end - i)
        made += got
        i += got
    return made, ms


def score(table, cost):
    plain = cost[0]
    per = {}
    for name in names:
        made, ms = run(name, table, cost)
        per[name] = plain * made / ms
    by_kind = {k: math.exp(sum(math.log(v) for n, v in per.items() if n.startswith(k)) / 3) for k in kinds}
    allg = math.exp(sum(math.log(v) for v in per.values()) / len(per))
    return allg, min(per.values()), by_kind, per


def tables():
    options = (0, 1, 3, 5, 7, 9, 11, 13, 15)
    def rec(i, lo):
        if i == len(BUCKETS):
            yield {}
            return
        for o in options:
            if o >= lo:
                for rest in rec(i + 1, o):
                    yield {BUCKETS[i]: o, **rest}
    yield from rec(0, 0)


def show(label, table, s):
    allg, worst, by_kind, _ = s
    t = ' '.join(f'{b}:{table[b]}' for b in BUCKETS)
    print(f'{label:12} [{t}] all {allg:.3f} worst {worst:.3f}  ' + '  '.join(f'{k} {by_kind[k]:.2f}' for k in kinds))


TODAY = {4: 0, 6: 1, 8: 4, 12: 7, 16: 7}
for cname, cost in COSTS.items():
    print(f'== round costs at {cname}')
    show('app today', TODAY, score(TODAY, cost))
    rows = []
    for t in tables():
        s = score(t, cost)
        rows.append((s[0], s[1], t, s))
    rows.sort(key=lambda r: -r[0])
    for r in rows[:5]:
        show('best all', r[2], r[3])
    safe = [r for r in rows if r[1] >= 0.98]
    for r in safe[:3]:
        show('worst>=0.98', r[2], r[3])
