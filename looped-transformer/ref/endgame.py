"""Exact K+X vs K oracle by retrograde analysis (X = queen 5 or rook 4). White has X.
State = (white king, X square, black king). wtm[s] = plies to mate with White to move, btm[s] with Black to move."""
import search
from functools import lru_cache
KING = [set(k) for k in search.KING]
def slide(x, wk, piece, block=None):
    """squares X attacks with the white king as a blocker; the black king is transparent unless given as `block`"""
    out = []
    for i, ray in enumerate(search.RAYS[x]):
        if piece == 4 and i >= 4: break
        for t in ray:
            if t == wk: break
            out.append(t)
            if t == block: break
    return out

@lru_cache(None)
def solve(piece):
    att = {(wk, x): set(slide(x, wk, piece)) for wk in range(64) for x in range(64) if x != wk}
    B = [(wk, x, bk) for wk in range(64) for x in range(64) for bk in range(64) if len({wk, x, bk}) == 3 and bk not in KING[wk]]
    W = [s for s in B if s[2] not in att[s[0], s[1]]]        # Black, not to move, must not be in check
    def black_moves(wk, x, bk):
        return [("x" if t == x else (wk, x, t)) for t in KING[bk] if t != wk and t not in KING[wk] and (t not in att[wk, x])]
    btm, wtm, stale = {}, {}, set(); left = {}; parents = {}
    for s in B:
        ms = black_moves(*s)
        if not ms:
            if s[2] in att[s[0], s[1]]: btm[s] = 0
            else: stale.add(s)
        elif "x" not in ms:
            left[s] = len(ms)
            for m in ms: parents.setdefault(m, []).append(s)
    preds = {}
    for s in W:
        for m in white_moves(piece, *s): preds.setdefault(m[1], []).append(s)
    new, n = list(btm), 0
    while new:
        w = []
        for s in new:
            for p in preds.get(s, ()):
                if p not in wtm: wtm[p] = n + 1; w.append(p)
        new = []
        for s in w:
            for p in parents.get(s, ()):
                left[p] -= 1
                if not left[p]: btm[p] = n + 2; new.append(p)
        n += 2
    return W, wtm, btm, stale

def white_moves(piece, wk, x, bk):
    """[(move, resulting (wk, x, bk))]"""
    r = [((wk, t, 0), (t, x, bk)) for t in search.KING[wk] if t != x and t not in KING[bk]]
    return r + [((x, t, 0), (wk, t, bk)) for t in slide(x, wk, piece, bk) if t != bk]

if __name__ == "__main__":
    for name, p in (("KQK", 5), ("KRK", 4)):
        W, wtm, btm, stale = solve(p); print(name, "white-to-move states", len(W), "won", len(wtm), "longest mate (plies)", max(wtm.values()), "stalemates", len(stale))
