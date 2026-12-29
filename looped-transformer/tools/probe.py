"""Show scratch values at one square after each block: python tools/probe.py "<fen>" depth iteration square dims..."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "weights"))
from model import *
m = Model(HERE / "R4_full.json"); D = m.dims; X = m.encode(search.parse(sys.argv[1]), int(sys.argv[2])); s = int(sys.argv[4])
for _ in range(int(sys.argv[3])): X = m.step(X)
for i, (heads, bias, I, U) in enumerate(m.blocks):
    add = 0
    for k, V in heads:
        w = X @ k; w = (w == w.max()) * 1.; w /= w.sum(); add = add + (w @ X) @ V
    X = X + add; h = np.maximum(X @ I + bias, 0)
    print(i + 1, {n: X[s, j] for n, j in D.items() if (n in sys.argv[5:] or (not sys.argv[5:] and j >= D["lk"])) and X[s, j]}, "->c", [(n, float(h[s, n])) for n in np.nonzero(h[s] * U[:, D["c"]])[0]] if "c" in D else "")
    X = X + h @ U
