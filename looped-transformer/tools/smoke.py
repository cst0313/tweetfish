"""Dense forward pass vs ref on a few hand-picked positions: python tools/smoke.py [depth] [net]"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "weights"))
from model import *
name = sys.argv[2] if len(sys.argv) > 2 else "R4_full"; m = Model(HERE / f"{name}.json"); d = int(sys.argv[1]); ref = search.loopfish if name.startswith("R5") else search.negamax; bad = 0
for f in [search.START, search.KIWIPETE, "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - -", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq -",
          "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ -", "r3k2r/8/8/8/8/8/8/R3K2R b KQkq -", "8/8/8/8/k2Pp2Q/8/8/3K4 b - d3", "7k/5Q2/6K1/8/8/8/8/8 b - -", "7k/6Q1/6K1/8/8/8/8/8 b - -"]:
    st = search.parse(f); r = ref(st, d); (mv, a), n, X = m.run(st, d, 20000)
    junk = any(np.any(X[:, j]) for j in range(m.dims['lk'], m.d)); ok = mv == r[1] and (a == r[0] or mv is None) and not junk; bad += not ok; print("ok " if ok else "BAD", f, "net", search.uci(mv), a, "ref", search.uci(r[1]), r[0], "iterations", n)
sys.exit(bad)
