"""Build the test set: 100 shards x 10,000 positions, all distinct.
60% from real games (Lichess, January 2013, CC0), 20% random playouts, 20% random legal placements.
  python verify/make_positions.py <shard> [<shard> ...]      deterministic per shard
"""
import io, random, sys, urllib.request
from common import *
DATA = ROOT / "verify" / "data"; URL = "https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst"

def games():
    from compression import zstd
    f = DATA / "lichess-2013-01.pgn.zst"
    if not f.exists(): urllib.request.urlretrieve(URL, f)
    with zstd.open(f, "rt", encoding="utf-8") as h:
        for line in h:
            if line.startswith("1. "): yield line

def ok(st):
    """legal: one king each, side not to move not in check, no pawns on the last ranks, castling and ep consistent"""
    b, w, cr, ep = st; me = 1 if w else -1
    return b.count(6) == 1 and b.count(-6) == 1 and not search.attacked(b, b.index(-6 * me), me) and not any(abs(p) == 1 for p in b[:8] + b[56:])

def from_board(bd):
    b = [0] * 64
    for s, p in bd.piece_map().items(): b[s] = p.piece_type if p.color else -p.piece_type
    c = bd.castling_rights
    return b, bd.turn, [c >> 7 & 1, c & 1, c >> 63 & 1, c >> 56 & 1], 64 if bd.ep_square is None else bd.ep_square

def playout(r):
    """one random game of up to 160 plies, sampled every 5th to 12th ply"""
    st = search.parse(search.START); n = r.randrange(3, 12)
    for i in range(160):
        ms = list(search.moves(st))
        if i == n or not ms: yield st; n += r.randrange(5, 13)
        if not ms: break
        st = r.choice(ms)[1]

def placement(r):
    while True:
        b = [0] * 64; sq = list(range(64)); r.shuffle(sq); b[sq.pop()], b[sq.pop()] = 6, -6
        for c in (1, -1):
            for p, k in ((1, 8), (2, 2), (3, 2), (4, 2), (5, 2)):
                for _ in range(r.randint(0, k)):
                    s = sq.pop()
                    if p == 1 and not 8 <= s < 56: continue
                    b[s] = p * c
        cr = [int(b[4] == 6 and b[7] == 4), int(b[4] == 6 and b[0] == 4), int(b[60] == -6 and b[63] == -4), int(b[60] == -6 and b[56] == -4)]
        w = r.random() < .5; me = 1 if w else -1; row = 4 if w else 3
        eps = [s for s in range(row * 8, row * 8 + 8) if b[s] == -me and not b[s + 8 * me] and not b[s + 16 * me]]
        st = (b, w, cr, r.choice(eps) + 8 * me if eps and r.random() < .7 else 64)
        if ok(st): return st

if __name__ == "__main__":
    import itertools, chess, chess.pgn
    want = sorted(map(int, sys.argv[1:])); seen = set()
    PER = 700                                           # games per shard, disjoint slices
    it = games(); at = 0
    for k in want:
        out = DATA / f"{k:03}.bin"
        r = random.Random(k); keep, uniq = [], set()
        for line in itertools.islice(it, k * PER - at, k * PER - at + PER):
            g = chess.pgn.read_game(io.StringIO(line + "\n")); bd = g.board(); ps = []
            for m in g.mainline_moves(): bd.push(m); ps.append(from_board(bd))
            r.shuffle(ps); keep += ps[:14]
        at = k * PER + PER
        shard = []
        def push(st):
            x = pack(st)
            if x not in uniq: uniq.add(x); shard.append(x)
        for st in keep:
            if len(shard) < 6000: push(st)
        assert len(shard) == 6000, len(shard)
        while len(shard) < 8000:
            for st in playout(r):
                if len(shard) < 8000: push(st)
        while len(shard) < 10000: push(placement(r))
        out.write_bytes(b"".join(shard)); print("shard", k, flush=True)
