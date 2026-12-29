"""weights <-> PNG, exactly.   python weights/png.py encode R4_full | decode R4_full | check

One pixel = one weight. Width = 2*d_model + 1. Rows, top to bottom:
  1. header, read left to right and wrapped over whole rows:
     280, d, tokens, blocks, then per block [heads, (d_v per head)..., neurons], then the count and
     dimension indices of the named inputs/outputs in IO order (-1 if absent)
  2. position embedding: d rows would be wasteful, so one row per position dim: [dim index | 64 values | 0...]
  3. per block, per head: one row [0 | W_Q | W_K], then d_v rows [0 | W_V row | W_O row]
     then one row per neuron [bias | input weights | output weights]
Colour: n = 2*weight (an integer); z = 2|n| - [n < 0]; pixel = z*MIX mod 2^24 as RGB. MIX is odd, so this is
a bijection on 24 bits; zero is black, +1 and -1 get fixed bright colours. Deflate uses stored blocks only,
so the file is byte-identical everywhere and a decoder needs no inflate.
"""
import json, struct, sys, zlib
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent
MIX = 0xA32CBB; INV = pow(MIX, -1, 1 << 24)
IO = ["one", "f", "r", "t", "own", "opp", "SEL", "HLT", "F", "T", "a", "b", "best", "dep", "wh", "ep", "rk", "rq", "ok", "oq", "ply", "NXT", "TRY", "C1", "C2", "END"]

def to_px(w):
    n = np.rint(np.asarray(w, dtype=np.float64) * 2).astype(np.int64); assert np.array_equal(n / 2, w) and abs(n).max() < 1 << 22
    c = (2 * abs(n) - (n < 0)) * MIX & 0xFFFFFF; return np.stack([c >> 16, c >> 8 & 255, c & 255], -1).astype(np.uint8)
def from_px(p):
    p = p.astype(np.int64); z = ((p[..., 0] << 16 | p[..., 1] << 8 | p[..., 2]) * INV) & 0xFFFFFF
    m = (z + 1) // 2; return np.where(z & 1, -m, m) / 2

def rows(net):
    """the dense tensor, row by row"""
    d = len(net["dims"]); W = 2 * d + 1; D = {n: i for i, n in enumerate(net["dims"])}; head = [280, d, 64, len(net["blocks"])]; body = []
    pos = {D["one"]: np.ones(64), D["f"]: np.arange(64) % 8, D["r"]: np.arange(64) // 8}
    for k, v in pos.items(): r = np.zeros(W); r[0] = k; r[1:65] = v; body.append(r)
    for b in net["blocks"]:
        head.append(len(b["heads"]))
        for h in b["heads"]:
            r = np.zeros(W); r[1 + D["one"]] = bool(h["key"])
            for i, w in h["key"]: r[1 + d + i] += w
            body.append(r); src = sorted({s for s, _, _ in h["copy"]}); head.append(len(src))
            for s in src:
                r = np.zeros(W); r[1 + s] = 1
                for a, t, w in h["copy"]:
                    if a == s: r[1 + d + t] += w
                body.append(r)
        head.append(len(b["mlp"]))
        for c, i, o in b["mlp"]:
            r = np.zeros(W); r[0] = c
            for x, w in i: r[1 + x] += w
            for x, w in o: r[1 + d + x] += w
            body.append(r)
    head += [len(IO)] + [D.get(n, -1) for n in IO]
    H = np.zeros((-(-len(head) // W), W)); H.flat[:len(head)] = head
    return np.vstack([H, body])

def write(img):
    h, w, _ = img.shape; raw = b"".join(b"\0" + r.tobytes() for r in img); z = b"\x78\x01"
    for i in range(0, len(raw), 65535):
        c = raw[i:i + 65535]; z += struct.pack("<BHH", i + 65535 >= len(raw), len(c), len(c) ^ 0xFFFF) + c
    z += struct.pack(">I", zlib.adler32(raw))
    ch = lambda t, x: struct.pack(">I", len(x)) + t + x + struct.pack(">I", zlib.crc32(t + x))
    return b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + ch(b"IDAT", z) + ch(b"IEND", b"")

def read(data):
    """any 8-bit RGB PNG without filtering"""
    p, z = 8, b""
    while p < len(data):
        n, t = struct.unpack(">I4s", data[p:p + 8]); x = data[p + 8:p + 8 + n]; p += 12 + n
        if t == b"IHDR": w, h = struct.unpack(">II", x[:8])
        if t == b"IDAT": z += x
    raw = np.frombuffer(zlib.decompress(z), np.uint8).reshape(h, 1 + 3 * w); assert not raw[:, 0].any()
    return raw[:, 1:].reshape(h, w, 3)

def decode(data):
    """PNG bytes -> dict(d, io, pos, blocks=[(heads=[(Q, K, V, O)], bias, W_in, W_out)])"""
    A = from_px(read(data)); W = A.shape[1]; flat = A.reshape(-1); d, T, nb = int(flat[1]), int(flat[2]), int(flat[3]); assert flat[0] == 280
    p = 4; shape = []
    for _ in range(nb):
        nh = int(flat[p]); shape.append(([int(x) for x in flat[p + 1:p + 1 + nh]], int(flat[p + 1 + nh]))); p += 2 + nh
    n = int(flat[p]); io = {k: int(v) for k, v in zip(IO, flat[p + 1:p + 1 + n])}; y = -(-(p + 1 + n) // W)
    pos = [(int(A[y + i, 0]), A[y + i, 1:1 + T]) for i in range(3)]; y += 3; blocks = []
    for dv, ff in shape:
        heads = []
        for v in dv: heads.append((A[y, 1:1 + d], A[y, 1 + d:], A[y + 1:y + 1 + v, 1:1 + d], A[y + 1:y + 1 + v, 1 + d:])); y += 1 + v
        blocks.append((heads, A[y:y + ff, 0], A[y:y + ff, 1:1 + d], A[y:y + ff, 1 + d:])); y += ff
    assert y == len(A); return dict(d=d, io=io, pos=pos, blocks=blocks)

if __name__ == "__main__":
    cmd = sys.argv[1]
    for name in sys.argv[2:] or ["R1_KQK", "R2_KRK", "R3_pawnless", "R4_full", "R5_loopfish"]:
        net = json.loads((HERE / f"{name}.json").read_text()); f = HERE / f"{name}.png"
        if cmd == "encode": f.write_bytes(write(to_px(rows(net))))
        data = f.read_bytes(); A = rows(net); B = from_px(read(data)); assert A.shape == B.shape and np.array_equal(A, B), name
        assert data == write(to_px(B)), "not byte-stable"
        g = decode(data); d = g["d"]
        for (heads, bias, I, U), b in zip(g["blocks"], net["blocks"]):
            assert len(heads) == len(b["heads"]) and len(bias) == len(b["mlp"])
        print(name, f"{B.shape[1]}x{B.shape[0]}", len(data), "bytes; decodes to the exact weights;", int((B != 0).sum()), "non-zero pixels")
