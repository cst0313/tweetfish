"""Run a looped transformer from its weights. Knows nothing about chess except encode() / decode()."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "ref"))
import search

class Model:
    def __init__(self, path):
        j = json.loads(Path(path).read_text()); self.dims = {n: i for i, n in enumerate(j["dims"])}; d = self.d = len(self.dims)
        self.blocks = []
        for b in j["blocks"]:
            heads = []
            for h in b["heads"]:
                k = np.zeros(d); V = np.zeros((d, d))
                for i, w in h["key"]: k[i] += w
                for s, t, w in h["copy"]: V[s, t] += w           # W_V @ W_O
                heads.append((k, V))
            m = len(b["mlp"]); bias, I, U = np.zeros(m), np.zeros((d, m)), np.zeros((m, d))
            for n, (c, i, o) in enumerate(b["mlp"]):
                bias[n] = c
                for x, w in i: I[x, n] += w
                for x, w in o: U[n, x] += w
            self.blocks.append((heads, bias, I, U))
    def encode(self, st, depth):
        b, white, cr, ep = st; X = np.zeros((64, self.d)); D = self.dims; me = 1 if white else -1
        X[:, D["one"]] = 1; X[:, D["f"]] = np.arange(64) % 8; X[:, D["r"]] = np.arange(64) // 8
        p = np.array(b) * me; X[:, D["t"]] = abs(p); X[:, D["own"]] = p > 0; X[:, D["opp"]] = p < 0
        g = dict(SEL=1, F=64, T=64, b=60000, dep=depth, wh=int(white), ep=ep)
        g.update(zip(("rk", "rq", "ok", "oq") if white else ("ok", "oq", "rk", "rq"), cr))
        for k, v in g.items():
            if k in D: X[:, D[k]] = v
        return X
    def step(self, X):
        for heads, bias, I, U in self.blocks:
            add = 0
            for k, V in heads:
                s = X @ k; w = (s == s.max()).astype(float); w /= w.sum()   # softmax at zero temperature
                add = add + (w @ X) @ V
            X = X + add
            X = X + np.maximum(X @ I + bias, 0) @ U
        return X
    def run(self, st, depth, limit=10**7):
        X = self.encode(st, depth); n = 0
        while not X[0, self.dims["HLT"]] and n < limit: X = self.step(X); n += 1
        return self.decode(X), n, X
    def decode(self, X):
        v = int(X[0, self.dims["best"]]); a = int(X[0, self.dims["a"]]) - 30000
        if not v and a == -30000: return None, a
        pp = v >> 12; return ((v >> 6) & 63, v & 63, pp + 1 if pp else 0), a

if __name__ == "__main__":
    m = Model(HERE / (sys.argv[3] + ".json" if len(sys.argv) > 3 else "R4_full.json"))
    st = search.parse(sys.argv[1]); (mv, a), n, X = m.run(st, int(sys.argv[2]))
    print("net", search.uci(mv), a, "iterations", n, "| ref", *(lambda r: (search.uci(r[1]), r[0]))(search.negamax(st, int(sys.argv[2]))))
