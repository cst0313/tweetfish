"""The compiled network must equal the dense forward pass: compare all 64 x d_model values after every iteration."""
import ctypes, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "weights"))
from model import *
name, seed, iters = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = Model(HERE / f"{name}.json"); lib = ctypes.CDLL(str(HERE.parent / "verify" / "bin" / f"{name}.dll"))
S = ctypes.create_string_buffer(1 << 20); base = ctypes.addressof(S); S_ = ctypes.c_void_p((base + 63) & ~63); r = random.Random(seed); done = games = 0
while done < iters:
    st = search.parse(search.START if r.random() < .5 else search.KIWIPETE)
    if name[:2] < "R4":
        b = [0] * 64; sq = r.sample(range(64), 6); b[sq[0]], b[sq[1]] = 6, -6
        for s in sq[2:]: b[s] = r.choice({"R1": [5], "R2": [4], "R3": [2, 3, 4, 5]}[name[:2]]) * r.choice((1, -1))
        st = (b, True, [0] * 4, 64)
    for _ in range(r.randrange(60)):
        ms = list(search.moves(st))
        if not ms: break
        st = r.choice(ms)[1]
    X = m.encode(st, 2); buf = X.astype(np.float32); lib.from_dense(S_, buf.ctypes.data_as(ctypes.c_void_p)); games += 1
    for i in range(150):
        X = m.step(X); lib.step(S_); lib.to_dense(S_, buf.ctypes.data_as(ctypes.c_void_p)); done += 1
        if not np.array_equal(X, buf): print("MISMATCH", name, "iteration", i, [n for n, j in m.dims.items() if not np.array_equal(X[:, j], buf[:, j])]); sys.exit(1)
        if X[0, m.dims["HLT"]]: break
print(f"{name}: {done} iterations from {games} positions identical")
