"""Same weights with ordinary softmax attention at a finite temperature: does the move survive?
  python verify/softmax.py 50 12      inverse temperature, positions (depth 1, dense forward pass)"""
import random, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "weights"))
from model import *
class Soft(Model):
    beta = float(sys.argv[1])
    def step(self, X):
        for heads, bias, I, U in self.blocks:
            add = 0
            for k, V in heads:
                s = X @ k * self.beta; w = np.exp(s - s.max()); w /= w.sum(); add = add + (w @ X) @ V
            X = X + add; X = X + np.maximum(X @ I + bias, 0) @ U
        return X
m = Soft(HERE / "R4_full.json"); raw = (HERE.parent / "verify/data/001.bin").read_bytes(); n = int(sys.argv[2]); ok = 0
for i in random.Random(5).sample(range(len(raw) // 70), n):
    x = struct.unpack("70b", raw[i * 70:i * 70 + 70]); st = (list(x[:64]), bool(x[64]), list(x[65:69]), x[69]); X = m.encode(st, 1); k = 0
    while X[0, m.dims["HLT"]] < .5 and k < 400: X = m.step(X); k += 1
    v = round(X[0, m.dims["best"]]); pp = v >> 12; mv = ((v >> 6) & 63, v & 63, pp + 1 if pp else 0) if round(X[0, m.dims["a"]]) else None
    ok += mv == search.negamax(st, 1)[1]
print(f"inverse temperature {m.beta:g}: {ok}/{n} moves equal ref")
