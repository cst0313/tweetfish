"""Reference search: plain negamax with alpha-beta. This file defines "correct".

Board: list of 64 ints, a1 = 0, h8 = 63. White pieces 1..6 = P N B R Q K, black negative.
State: (board, white_to_move, castling, ep); castling = [K, Q, k, q] as 0/1, ep = square or 64.

Move order (part of the specification, because ties go to the first move found):
from-square 63 -> 0, then to-square 63 -> 0, then promotion Q, R, B, N.
Leaf score: P100 N300 B300 R500 Q900, plus 0..12 for a centralised king.
Checkmate at ply p scores -(20000 - p). Stalemate is 0. No quiescence, no repetition or 50-move rule.
"""
P, N, B, R, Q, K = 1, 2, 3, 4, 5, 6
VALUE = (0, 100, 300, 300, 500, 900, 0)
INF, MATE = 30000, 20000
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
KIWIPETE = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"

DIRS = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]
def _ray(s, d):
    f, r, out = s % 8 + d[0], s // 8 + d[1], []
    while 0 <= f < 8 and 0 <= r < 8: out.append(r * 8 + f); f += d[0]; r += d[1]
    return out
RAYS = [[_ray(s, d) for d in DIRS] for s in range(64)]
KNIGHT = [[r * 8 + f for f in range(8) for r in range(8) if abs(f - s % 8) * abs(r - s // 8) == 2] for s in range(64)]
KING = [[ray[0] for ray in RAYS[s] if ray] for s in range(64)]
CENTRE = [14 - abs(2 * (s % 8) - 7) - abs(2 * (s // 8) - 7) for s in range(64)]

def parse(fen):
    b, (rows, stm, cr, ep) = [0] * 64, fen.split()[:4]
    for i, row in enumerate(rows.split("/")):
        f = 0
        for ch in row:
            if ch.isdigit(): f += int(ch)
            else:
                b[(7 - i) * 8 + f] = (" PNBRQK".index(ch.upper())) * (1 if ch.isupper() else -1); f += 1
    return b, stm == "w", [int(c in cr) for c in "KQkq"], 64 if ep == "-" else "abcdefgh".index(ep[0]) + 8 * (int(ep[1]) - 1)

def attacked(b, s, by):
    """Is square s attacked by side `by` (+1 white, -1 black)?"""
    for i, ray in enumerate(RAYS[s]):
        for t in ray:
            p = b[t] * by
            if b[t]:
                if p == Q or p == (R if i < 4 else B): return True
                break
    if any(b[t] * by == N for t in KNIGHT[s]) or any(b[t] * by == K for t in KING[s]): return True
    r = s // 8 - by
    return 0 <= r < 8 and any(0 <= f < 8 and b[r * 8 + f] * by == P for f in (s % 8 - 1, s % 8 + 1))

def targets(st, s):
    """Pseudo-legal destinations of the piece on s, highest square first."""
    b, white, cr, ep = st; me = 1 if white else -1; p = b[s] * me; out = []
    if p == N: out = [t for t in KNIGHT[s] if b[t] * me <= 0]
    elif p == K:
        out = [t for t in KING[s] if b[t] * me <= 0]
        k, q = cr[0 if white else 2], cr[1 if white else 3]
        if k and not (b[s + 1] or b[s + 2]): out.append(s + 2)
        if q and not (b[s - 1] or b[s - 2] or b[s - 3]): out.append(s - 2)
    elif p == P:
        t = s + 8 * me
        if not b[t]:
            out.append(t)
            if s // 8 == (1 if white else 6) and not b[t + 8 * me]: out.append(t + 8 * me)
        for df in (-1, 1):
            if 0 <= s % 8 + df < 8 and (b[t + df] * me < 0 or t + df == ep): out.append(t + df)
    else:
        for i, ray in enumerate(RAYS[s]):
            if p == Q or p == (R if i < 4 else B):
                for t in ray:
                    if b[t] * me <= 0: out.append(t)
                    if b[t]: break
    return sorted(out, reverse=True)

HOME = {7: 0, 0: 1, 63: 2, 56: 3}
def make(st, m):
    b, white, cr, ep = st; s, t, promo = m; me = 1 if white else -1
    b, cr = b[:], cr[:]; p = b[s] * me
    if p == P and t == ep: b[t - 8 * me] = 0
    b[t] = (promo or p) * me; b[s] = 0
    if p == K:
        if t - s == 2: b[s + 1], b[s + 3] = b[s + 3], 0
        if t - s == -2: b[s - 1], b[s - 4] = b[s - 4], 0
        i = 0 if white else 2; cr[i] = cr[i + 1] = 0
    for x in (s, t):
        if x in HOME: cr[HOME[x]] = 0
    return b, not white, cr, (s + t) // 2 if p == P and abs(t - s) == 16 else 64

def moves(st, want=None):
    """Legal moves in specification order, with the position each leads to.
    want=True: only moves onto an enemy piece; want=False: only moves onto an empty square."""
    b, white, _, _ = st; me = 1 if white else -1
    for s in range(63, -1, -1):
        if b[s] * me <= 0: continue
        for t in targets(st, s):
            if want is not None and want != bool(b[t]): continue
            for promo in ((Q, R, B, N) if b[s] * me == P and t // 8 in (0, 7) else (0,)):
                n = make(st, (s, t, promo)); k = n[0].index(K * me)
                if attacked(n[0], k, -me): continue
                if b[s] * me == K and abs(t - s) == 2 and (attacked(n[0], s, -me) or attacked(n[0], (s + t) // 2, -me)): continue
                yield (s, t, promo), n

def evaluate(st):
    v = 0
    for s, p in enumerate(st[0]):
        if p: v += (1 if p > 0 else -1) * (VALUE[abs(p)] + (CENTRE[s] if abs(p) == K else 0))
    return v if st[1] else -v

def mopup(st):
    """Leaf score for the bare-king rungs R1 and R2: material, and for the side that is ahead
    +1 per step of |2f-7|+|2r-7| of the losing king, -1 per step of Manhattan distance between the kings.
    The +1/-1 weights are the plain ternary form of the textbook rule; they were not tuned."""
    b = st[0]; m = sum((1 if p > 0 else -1) * VALUE[abs(p)] for p in b if p)
    if m:
        w, k = b.index(K), b.index(-K); lose = k if m > 0 else w
        m += (1 if m > 0 else -1) * (14 - CENTRE[lose] - abs(w % 8 - k % 8) - abs(w // 8 - k // 8))
    return m if st[1] else -m

def negamax(st, depth, a=-INF, beta=INF, ply=0, leaf=evaluate):
    """Returns (score, best move). Fail-hard."""
    if depth == 0: return leaf(st), None
    best, any_ = None, False
    for m, n in moves(st):
        any_ = True
        v = -negamax(n, depth - 1, -beta, -a, ply + 1, leaf)[0]
        if v > a: a, best = v, m
        if a >= beta: break
    if not any_:
        me = 1 if st[1] else -1
        return (-(MATE - ply) if attacked(st[0], st[0].index(K * me), -me) else 0), None
    return a, best

def placed(st):
    """Leaf score of the Loopfish rung (R5): material plus simple hand-written placement terms.
    c = 14 - |2f-7| - |2r-7| is 0 in a corner and 12 in the centre; adv = ranks advanced."""
    v = 0; queens = Q in st[0] or -Q in st[0]
    for s, p in enumerate(st[0]):
        if not p: continue
        k = abs(p); u = VALUE[k]; c = CENTRE[s]
        if k in (N, B): u += 3 * c                                      # minor pieces to the centre
        elif k == P: u += 2 * c + 4 * (s // 8 if p > 0 else 7 - s // 8)   # central pawns, and forward
        elif k == K: u += 3 * (14 - c if queens else c)                 # king hides while queens are on, then comes out
        v += u if p > 0 else -u
    return v if st[1] else -v

def loopfish(st, depth, qd=4, a=-INF, beta=INF, ply=0):
    """R5: alpha-beta to `depth`, then up to qd plies of captures with the option to stop. Captures come first
    at every node. (En passant and quiet promotions count as quiet moves.) Returns (score, best move). Fail-hard."""
    q = ply >= depth; best = None; any_ = q
    if q:
        a = max(a, placed(st))
        if a >= beta: return a, None
    for want in (True,) if q else (True, False):
        for m, n in moves(st, want):
            any_ = True
            v = -placed(n) if ply + 1 == depth + qd else -loopfish(n, depth, qd, -beta, -a, ply + 1)[0]
            if v > a: a, best = v, m
            if a >= beta: return a, best
    if not any_:
        me = 1 if st[1] else -1
        return (-(MATE - ply) if attacked(st[0], st[0].index(K * me), -me) else 0), None
    return a, best

def perft(st, d):
    return 1 if d == 0 else sum(perft(n, d - 1) for _, n in moves(st))

def uci(m):
    return "0000" if not m else "".join("abcdefgh"[x % 8] + str(x // 8 + 1) for x in m[:2]) + " nbrq"[m[2] - 1 if m[2] else 0].strip()

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2:
        v, m = negamax(parse(sys.argv[1]), int(sys.argv[2])); print(uci(m), v)
    else:
        for name, fen, want in (("startpos", START, 8902), ("kiwipete", KIWIPETE, 97862)):
            got = perft(parse(fen), 3); print(name, "perft(3) =", got, "OK" if got == want else f"WRONG, want {want}")
            assert got == want
