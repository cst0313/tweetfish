"""R1/R2 network vs ref/search.py on every n-th oracle state, both sides to move. python verify/endgame_equiv.py R1_KQK 2 97"""
from common import *
import endgame
if __name__ == "__main__":
    name, depth, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); piece = 5 if "Q" in name else 4; W, _, btm, stale = endgame.solve(piece); sts = []
    for side, L in ((True, W), (False, sorted(btm) + sorted(stale))):
        for wk, x, bk in L[::k]: b = [0] * 64; b[wk], b[x], b[bk] = 6, piece, -6; sts.append((b, side, [0] * 4, 64))
    bad = 0
    for st, (m, s, n) in zip(sts, net(name, sts, depth)):
        v, r = search.negamax(st, depth, leaf=search.mopup)
        if m != r or (m and s != v): bad += 1; print("DISAGREE", fen(st), m, s, r, v) if bad < 4 else None
    print(name, "depth", depth, "positions", len(sts), "disagreements", bad)
