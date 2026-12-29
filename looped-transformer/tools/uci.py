"""The network as a UCI engine at a fixed depth:  python tools/uci.py R5_loopfish 2      (run verify/compile.py first)"""
import ctypes, sys
from pathlib import Path
R = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(R / "ref"), str(R / "verify")]
import search; from common import pack
lib = ctypes.CDLL(str(R / "verify/bin" / f"{sys.argv[1]}.dll")); depth = int(sys.argv[2])
buf = ctypes.create_string_buffer(1 << 20); S = ctypes.c_void_p((ctypes.addressof(buf) + 63) & ~63); st = search.parse(search.START)
SQ = {f + r: "abcdefgh".index(f) + 8 * (int(r) - 1) for f in "abcdefgh" for r in "12345678"}
for line in sys.stdin:
    w = line.split()
    if not w: continue
    if w[0] == "uci": print("id name Loopfish", sys.argv[1], "depth", depth, "\nuciok")
    elif w[0] == "isready": print("readyok")
    elif w[0] == "position":
        i = w.index("moves") if "moves" in w else len(w); st = search.parse(" ".join(w[2:i]) if w[1] == "fen" else search.START)
        for m in w[i + 1:]: st = search.make(st, (SQ[m[:2]], SQ[m[2:4]], " nbrq".index(m[4]) + 1 if len(m) > 4 else 0))
    elif w[0] == "go":
        lib.encode(S, pack(st), depth); n = 0
        while not lib.halted(S): lib.step(S); n += 1
        v = lib.best(S); m = None if v < 0 else ((v >> 6) & 63, v & 63, (v >> 12) + 1 if v >> 12 else 0)
        print(f"info depth {depth} nodes {n} score cp {lib.score(S)}\nbestmove {search.uci(m)}")
    elif w[0] == "quit": break
    sys.stdout.flush()
