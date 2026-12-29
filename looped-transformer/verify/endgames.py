"""R1 / R2: every legal K+X vs K position with White to move, against the exact oracle.
  python verify/endgames.py R1_KQK 3 [--jobs 6]
legal    the network's move is legal
optimal  the move keeps the fastest forced mate
won      played on against the longest defence, White mates within 50 moves (no repeated position, piece never lost)"""
import argparse, csv, json, time
from concurrent.futures import ProcessPoolExecutor
from common import *
sys.path.insert(0, str(ROOT / "ref")); import endgame

def play(a):
    name, depth, piece, S = a; sts = []
    for wk, x, bk in S:
        b = [0] * 64; b[wk], b[x], b[bk] = 6, piece, -6; sts.append((b, True, [0] * 4, 64))
    return net(name, sts, depth)

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("name"); a.add_argument("depth", type=int); a.add_argument("--jobs", type=int, default=6); a.add_argument("--sample", type=int, default=1)
    z = a.parse_args(); piece = 5 if "Q" in z.name else 4; t = time.time()
    W, wtm, btm, stale = endgame.solve(piece); S = W[::z.sample]
    if z.sample > 1: S = W                                       # the policy graph needs every state
    ch = [S[i::z.jobs * 4] for i in range(z.jobs * 4)]
    pol, iters = {}, []
    with ProcessPoolExecutor(z.jobs) as ex:
        for c, r in zip(ch, ex.map(play, [(z.name, z.depth, piece, c) for c in ch])):
            for s, (m, _, n) in zip(c, r): pol[s] = m; iters.append(n)
    legal = opt = 0; nxt = {}
    for s in S:
        d = {m: n for m, n in endgame.white_moves(piece, *s)}; m = pol[s]
        if m in d:
            legal += 1; n = d[m]; opt += btm.get(n) == wtm[s] - 1
            if n in btm:
                if btm[n] == 0: nxt[s] = "mate"
                else:
                    wk, x, bk = n; att = set(endgame.slide(x, wk, piece))
                    r = [(wk, x, k) for k in endgame.KING[bk] if k != wk and k not in endgame.KING[wk] and k not in att]
                    nxt[s] = max(r, key=lambda q: (wtm[q], q))
    won = 0; moves = []
    for s in S:
        n = 1
        while s in nxt and nxt[s] != "mate" and n < 50: s = nxt[s]; n += 1
        if nxt.get(s) == "mate": won += 1; moves.append(n)
    iters.sort()
    out = dict(net=z.name, depth=z.depth, states=len(S), legal=round(100 * legal / len(S), 4), optimal=round(100 * opt / len(S), 4), won=round(100 * won / len(S), 4), longest_win=max(moves, default=0), iter_median=iters[len(iters) // 2], iter_max=iters[-1], s=round(time.time() - t))
    print(json.dumps(out))
    with (ROOT / "verify" / "logs" / "endgames.jsonl").open("a") as h: h.write(json.dumps(out) + "\n")
