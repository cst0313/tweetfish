"""Quick look: play sampled K+X vs K games against the longest defence. python verify/endgame_sample.py R1_KQK 3 [n]"""
import random, time
from common import *
import endgame
if __name__ == "__main__":
    name, depth, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    piece = 5 if "Q" in name else 4; W, wtm, btm, _ = endgame.solve(piece); t = time.time()
    live = random.Random(0).sample(W, n); won = opt = tot = 0; it = []
    for mv in range(50):
        sts = []
        for wk, x, bk in live: b = [0] * 64; b[wk], b[x], b[bk] = 6, piece, -6; sts.append((b, True, [0] * 4, 64))
        new = []
        for s, (m, _, k) in zip(live, net(name, sts, depth)):
            q = dict(endgame.white_moves(piece, *s))[m]; tot += 1; it.append(k); opt += btm.get(q) == wtm[s] - 1
            if q not in btm: continue
            if btm[q] == 0: won += 1; continue
            wk, x, bk = q; att = set(endgame.slide(x, wk, piece))
            new.append(max(((wk, x, k) for k in endgame.KING[bk] if k != wk and k not in endgame.KING[wk] and k not in att), key=lambda z: (wtm[z], z)))
        live = new
        if not live: break
    print(name, "depth", depth, "won", won, "/", n, "optimal moves", round(100 * opt / tot, 1), "% iterations avg", sum(it) // len(it), "still going", len(live), f"{time.time() - t:.0f}s")
