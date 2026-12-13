"""More drafts for the simulator: copy from the context plus a rule for indentation."""
import sys
sys.argv = [sys.argv[0], sys.argv[1] if len(sys.argv) > 1 else 'data', sys.argv[2] if len(sys.argv) > 2 else '1.5']
src = open('simulate.py').read().split('def main():')[0]
exec(src)

SPACES = {}
for tid, p in enumerate(PIECES):
    if p and set(p) == {' '} and len(p) not in SPACES:
        SPACES[len(p)] = tid


class CopyIndent:
    """Extends a draft one token at a time: a copy match of 3 or more tokens if there is one,
    else the indentation of the line before after a token that ends a line."""

    def __init__(self, tokens, use_indent=True, minimum=3):
        self.copy = CopyDraft(tokens)
        self.seq = tokens
        self.use_indent = use_indent
        self.minimum = minimum

    def indent_after(self, seq):
        last = PIECES[seq[-1]]
        if not last.endswith('\n'):
            return None
        # The token after the previous end of line, if it is only spaces.
        j = len(seq) - 2
        while j >= 0 and not PIECES[seq[j]].endswith('\n'):
            j -= 1
        width = 0
        if j >= 0 and j + 1 < len(seq) - 1:
            p = PIECES[seq[j + 1]]
            if p and set(p) == {' '}:
                width = len(p) + 1  # the next word carries one more space
        head = last.rstrip('\n').rstrip()
        if head.endswith((':', '{', '(', '[')):
            width += 4
        if width == 0:
            return None
        return SPACES.get(width - 1)

    def draft(self, i, k):
        self.copy._grow(i)
        out = []
        while len(out) < k:
            seq = self.seq[:i] + out
            nxt = None
            for n in CopyDraft.LENGTHS:
                if n < self.minimum or len(seq) < n:
                    continue
                at = self.copy.index[n].get(tuple(seq[-n:]))
                if at is not None:
                    nxt = self.seq[at] if at < i else None
                    break
            if nxt is None and self.use_indent:
                nxt = self.indent_after(seq)
            if nxt is None:
                break
            out.append(nxt)
        return out


def replay2(prompt, tokens, experts, maker, k):
    d = maker(tokens)
    end = len(tokens)
    i = prompt + 1
    made, ms, rounds, acc = 0, {"short": 0.0, "8k": 0.0}, 0, 0
    while i < end:
        dr = d.draft(i, k)[: max(0, end - i - 1)]
        m = 0
        while m < len(dr) and dr[m] == tokens[i + m]:
            m += 1
        n = len(dr) + 1
        row = i - 1 - (prompt - 1)
        u = union(experts, row, min(n, len(experts) - row))
        for c in ms:
            ms[c] += REST[c] + PER_EXPERT * u + EXTRA * (n - 1)
        got = min(m + 1, end - i)
        made += got
        rounds += 1
        acc += m
        i += got
    return made, ms, rounds, acc


names = sorted(p.stem for p in data.glob('*.tokens'))
loaded = {n: load(n) for n in names}
kinds = sorted({n.rstrip('0123456789') for n in names})
makers = {
    'copy, match>=3': lambda t: CopyIndent(t, use_indent=False),
    'copy + indent': lambda t: CopyIndent(t, use_indent=True),
}
print(f'extra {EXTRA} ms for each extra position; speed against plain decoding, short context / 8k')
for label, maker in makers.items():
    for k in (4, 8):
        row = f'{label:16} k={k}: '
        for kind in kinds + ['all']:
            made, sms, lms, rounds, acc = 0, 0.0, 0.0, 0, 0
            for name in names:
                if kind != 'all' and not name.startswith(kind):
                    continue
                m, t, r, a = replay2(*loaded[name], maker, k)
                made += m; sms += t['short']; lms += t['8k']; rounds += r; acc += a
            row += f'{kind} {22.0 * made / sms:.2f}/{32.0 * made / lms:.2f} ({made / rounds:.2f}/round)  '
        print(row)
