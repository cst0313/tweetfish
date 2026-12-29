import struct, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).parent.parent; sys.path.insert(0, str(ROOT / "ref"))
import search
def pack(st):
    b, w, cr, ep = st; return struct.pack("70b", *b, int(w), *cr, ep)
def net(name, states, depth, limit=50_000_000):
    """[(move or None or 'NOHALT', score, iterations)]"""
    out = subprocess.run([str(ROOT / "verify" / "bin" / f"{name}.exe"), str(depth), str(limit)], input=b"".join(map(pack, states)), capture_output=True, check=True).stdout
    r = []
    for v, s, n in struct.iter_unpack("3i", out):
        r.append((("NOHALT" if v == -2 else None if v == -1 else ((v >> 6) & 63, v & 63, (v >> 12) + 1 if v >> 12 else 0)), s, n))
    assert len(r) == len(states); return r
def fen(st):
    b, w, cr, ep = st; rows = []
    for y in range(7, -1, -1):
        row, e = "", 0
        for x in range(8):
            p = b[y * 8 + x]
            if not p: e += 1; continue
            row += (str(e) if e else "") + (" PNBRQK" if p > 0 else " pnbrqk")[abs(p)]; e = 0
        rows.append(row + (str(e) if e else ""))
    return f"{'/'.join(rows)} {'w' if w else 'b'} {''.join(c for c, k in zip('KQkq', cr) if k) or '-'} {'-' if ep > 63 else 'abcdefgh'[ep % 8] + str(ep // 8 + 1)}"
