"""Play from the picture alone: nothing but the PNG and the forward pass.   python weights/play_png.py R4_full.png "<fen>" depth"""
import sys
from png import *
from model import Model, search
def model(path):
    g = decode(Path(path).read_bytes()); m = Model.__new__(Model); m.d = g["d"]; m.dims = {k: v for k, v in g["io"].items() if v >= 0}; m.pos = g["pos"]
    m.blocks = [([(K, V.T @ Oo) for _, K, V, Oo in heads], bias, I.T, U) for heads, bias, I, U in g["blocks"]]; return m
if __name__ == "__main__":
    m = model(sys.argv[1]); st = search.parse(sys.argv[2]); (mv, a), n, X = m.run(st, int(sys.argv[3]), 4000)
    v, r = search.negamax(st, int(sys.argv[3])); print("image plays", search.uci(mv), a, f"after {n} iterations; ref", search.uci(r), v); sys.exit(mv != r)
