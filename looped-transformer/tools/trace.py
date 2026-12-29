"""Print the register file after every loop iteration: python tools/trace.py "<fen>" depth [iterations] [net]"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "weights"))
from model import *
m = Model(HERE / ((sys.argv[4] if len(sys.argv) > 4 else "R4_full") + ".json")); D = m.dims
X = m.encode(search.parse(sys.argv[1]), int(sys.argv[2]))
kind = json.loads((HERE / ((sys.argv[4] if len(sys.argv) > 4 else "R4_full") + ".json")).read_text())["kind"]
for i in range(int(sys.argv[3]) if len(sys.argv) > 3 else 40):
    X = m.step(X); g = {n: X[0, j] for n, j in D.items() if kind[j] in ("pc", "op", "reg", "global") and X[0, j]}
    junk = [n for n, j in D.items() if kind[j] == "scratch" and np.any(X[:, j])]
    print(i, " ".join(f"{k}={v:g}" for k, v in g.items()), "JUNK" if junk else "", *junk)
    if g.get("HLT"): break
