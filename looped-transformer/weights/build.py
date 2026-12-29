"""Hand-written looped transformer that plays chess by alpha-beta. No training: every weight is typed below.

One loop iteration = the block sequence in `build()`. Tokens = the 64 squares (a1 = 0). Every "global"
register is replicated on all 64 tokens; token n also stores stack frame n, so depth costs no weights.

Primitives (all exact on integers):
  relu(x)                                  a neuron
  AND(a,b,..) = relu(a + b + .. - (n-1))   for 0/1 inputs, weights +-1
  GATE(x; a,b) = relu(x + M*(a + b - 2))   passes x >= 0 when all gates are 1, else 0
  EQ(x) = relu(x+1) - 2relu(x) + relu(x-1) 1 iff x == 0
  CLIP(x) = relu(x) - relu(x-1)            min(x,1) for integers x >= 0
Attention is the zero-temperature limit of softmax: a token attends uniformly to its top-scoring keys.
"""
import json, sys
from pathlib import Path

O, MATE = 30000, 20000      # scores are stored as score + O, so every register is >= 0
M, G = 128, 100000          # gate widths for square/code-sized and score-sized quantities
PIECES = "PNBRQK"; VALUE = dict(P=100, N=300, B=300, R=500, Q=900, K=0)
RAYS = {"n": (0, 1), "s": (0, -1), "e": (1, 0), "w": (-1, 0), "ne": (1, 1), "sw": (-1, -1), "se": (1, -1), "nw": (-1, 1)}
FULL = dict(pieces="PNBRQK", castling=True)
RUNGS = {"R1_KQK": dict(pieces="QK", castling=False, mop=True), "R2_KRK": dict(pieces="RK", castling=False, mop=True),
         "R3_pawnless": dict(pieces="NBRQK", castling=False), "R4_full": FULL, "R5_loopfish": dict(pieces="PNBRQK", castling=True, strong=4)}

# one line per scratch dimension (all scratch is zero again at the end of every iteration)
SCRATCH = dict(lk="this token is the frame being restored", iF="this square is the from square", iT="this square is the to square", gt="pending score beats alpha",
  Tm="square = T-1", Tp="square = T+1", Tmm="square = T-2", iE="pawn removed by en passant", past="at or beyond the active cursor (> 0)", cut="alpha >= beta", cen="|2f-7| + |2r-7|",
  iP="en-passant target square", more="another promotion piece remains", leaf="moves from this ply end the search", root="ply is 0", iX="focus square", v="signed worth of this square",
  xf="focus file", xr="focus rank", ev="material balance", fp="max(0, file - focus file)", fn="max(0, focus file - file)", rp="max(0, rank - focus rank)", rn="max(0, focus rank - rank)",
  dp="positive part of file offset - rank offset", dn="negative part of the same", ap="positive part of file offset + rank offset", an="negative part of the same",
  gP="focus piece is a pawn choosing a target", gK="focus piece is a king choosing a target", c="candidate strength (> 0 = candidate)", el="eligible candidate", fd="something was picked", pi="picked square",
  pc="piece code on the picked square", pe="picked square is the en-passant target", pk="picked square's file offset to the right", pq="... to the left", gE="this token is frame `ply`",
  dbl="move is a double pawn push", hTk="T is the opponent's king-side corner", hTq="... queen-side corner", hFk="F is our king-side corner", hFq="... queen-side corner", mk="mover is a king", hq="a queen is on the board", nq="all moves are searched at this node", qc="children search captures only", e0="switch from captures to quiet moves",
  e1="SEL: piece found", e2="SEL: no piece left", e3="NXT: cutoff", e4="NXT: next promotion piece", e5="NXT: target found", e6="NXT: no target left", e7="test failed: king attacked", e8="castling: go to C1", e9="castling: go to C2",
  aL="move accepted at a leaf", aN="move accepted at an inner node: push", xP="node finished: pop", xH="root finished: halt", kc="centre distance of the focus (own) king", ko="centre distance of the enemy king",
  kd="Manhattan distance between the kings", pos="mover is ahead", neg="mover is behind")
def scratch_doc(n):
    if n in SCRATCH: return SCRATCH[n]
    if n in PIECES: return f"piece here is a {n}"
    if n[0] == "m": return f"focus piece is a {n[1]}"
    if n[0] == "e": return f"this token acts as a {n[1]}"
    return {"s": "8 - distance if a piece stands here on ray {}", "b": "8 - distance of the nearest piece on ray {}", "o": "on ray {} with nothing in between"}[n[0]].format(n[2:])
BLOCK = {1: "find the stack frame to restore", 2: "read that frame into the registers", 3: "mark the squares of the current move; compare score with alpha", 4: "make or unmake the move on the board; raise alpha and record the best move",
  5: "decode piece codes; compute cutoff, leaf and cursor flags", 6: "choose the focus square; price every piece", 7: "read the focus; add up material; offsets from the focus", 8: "find occupied squares on each ray; decide which piece type each token acts as",
  9: "nearest blocker on each ray (8 heads)", 10: "mark squares with a clear line to the focus", 11: "legality masks: pseudo-legal targets, attackers or movable pieces", 12: "drop candidates the cursor has passed",
  13: "pick the highest remaining candidate; turn the outcome into one event", 14: "apply the event: registers, stack push/pop, side to move, program counter"}

class Net:
    def __init__(self): self.dims, self.kind, self.doc, self.blocks = {}, [], [], []
    def dim(self, name, kind, doc=""):
        assert name not in self.dims, name
        self.dims[name] = len(self.dims); self.kind.append(kind); self.doc.append(doc)
    def dimall(self, kind, spec):
        for name, doc in spec: self.dim(name, kind, doc)
    def block(self, name): self.blocks.append(dict(name=name, heads=[], mlp=[], notes=[])); self.live = []
    def head(self, purpose, key, copy):
        """query = the constant `one`; score = sum key[d]*x[d]; copy = {dst: (src, weight)}"""
        self.blocks[-1]["heads"].append(dict(purpose=purpose, key=self._v(key), copy=[(self.dims[s], self.dims[d], w) for d, (s, w) in copy.items()]))
    def note(self, text): self.blocks[-1]["notes"].append((len(self.blocks[-1]["mlp"]), text))
    def n(self, bias, inp, out): self.blocks[-1]["mlp"].append((bias, self._v(inp), self._v(out)))
    def _v(self, d): return [(self.dims[k], w) for k, w in d.items() if w]
    # composite units
    def gate(self, x, gates, out, m=M, bias=0):
        """relu(x + bias + m*(sum(gates) - n)); a gate prefixed '!' is negated"""
        inp, b = dict(x), bias
        for g in gates:
            if g[0] == "!": inp[g[1:]] = inp.get(g[1:], 0) - m
            else: inp[g] = inp.get(g, 0) + m; b -= m
        self.n(b, inp, out)
    def AND(self, on, off, out):
        """on/off are 0/1 dims; an entry (a,b,..) is a sum known to be 0/1"""
        inp, b = {}, 1
        for g in on:
            for d in (g if isinstance(g, tuple) else (g,)): inp[d] = inp.get(d, 0) + 1
            b -= 1
        for d in off: inp[d] = inp.get(d, 0) - 1
        self.n(b, inp, out)
    def eq(self, x, bias, out, off=(), m=M):
        """out += [x + bias == 0]; any d in `off` silences the unit"""
        for k, w in ((1, 1), (0, -2), (-1, 1)):
            self.n(bias + k, {**x, **{d: -m for d in off}}, {d: w * v for d, v in out.items()})
    def clip(self, x, bias, out):
        self.n(bias, x, out); self.n(bias - 1, x, {d: -v for d, v in out.items()})
    def clear(self, *names):
        for d in names: self.n(0, {d: 1}, {d: -1})

def add(*ds):
    r = {}
    for d in ds:
        for k, v in d.items(): r[k] = r.get(k, 0) + v
    return r

def build(pieces="PNBRQK", castling=True, mop=False, strong=0):
    has = lambda p: p in pieces
    rooky, bishy = has("R") or has("Q"), has("B") or has("Q")
    rays = [d for d in RAYS if (rooky if 0 in RAYS[d] else bishy)]
    code = {p: i + 1 for i, p in enumerate(PIECES)}
    pawns = has("P")
    net = Net(); D = net.dimall
    D("const", [("one", "always 1; the query of every head"), ("f", "file 0..7"), ("r", "rank 0..7")])
    IDX = {"r": 8, "f": 1}
    D("board", [("t", "piece code on this square, 0 = empty, 1..6 = P N B R Q K"), ("own", "piece belongs to the side to move"), ("opp", "piece belongs to the other side")])
    D("pc", [("SEL", "program counter: choose the next piece"), ("NXT", "unmake if needed, then choose its next target"), ("TRY", "make the move, test own king, evaluate")]
      + ([("C1", "castling: test the square the king crossed"), ("C2", "castling: test the square the king left")] if castling else [])
      + [("END", "node exhausted or cut off: return"), ("HLT", "search finished, best move is final")])
    D("op", [("um", "NXT must unmake first"), ("sv", "register s holds a score to compare"), ("pop", "a frame is being restored")])
    regs = [("F", "from-square cursor, 64 = before the first"), ("T", "to-square cursor"), ("mv", "code of the moving piece"), ("cap", "code of the captured piece"),
            ("a", "alpha + 30000"), ("b", "beta + 30000"), ("best", "best move so far: 4096*promo + 64*from + to")]
    if pawns: regs += [("pp", "promotion: code - 1 of the piece now being tried, else 0"), ("epc", "move is an en-passant capture"), ("ep", "en-passant square, 64 = none")]
    if castling: regs += [("ck", "move castles king-side"), ("cq", "move castles queen-side"), ("rk", "side to move may castle king-side"), ("rq", "... queen-side"), ("ok", "opponent may castle king-side"), ("oq", "... queen-side")]
    if strong: regs += [("qz", "0 = trying captures, 1 = trying quiet moves")]
    REG = [r for r, _ in regs]
    D("reg", regs)
    D("global", [("any", "a legal move has been found at this node"), ("s", "score + 30000 to compare with alpha"), ("ply", "current stack depth"), ("dep", "search depth (input)"), ("wh", "white is to move")])
    D("frame", [("fr_" + r, "saved " + r) for r, _ in regs])
    CHK = ("TRY", "C1", "C2", "END") if castling else ("TRY", "END")
    S = lambda *names: net.dimall("scratch", [(x, scratch_doc(x)) for x in names])

    # ---------------------------------------------------------------- 1
    net.block("1 frame address")
    S("lk")
    net.note("lk: this token is the frame to restore (only while popping)")
    net.eq(add(IDX, {"ply": -1, "pop": M}), -M, {"lk": 1})
    # ---------------------------------------------------------------- 2
    net.block("2 restore frame; locate move squares")
    net.head("pop: read the saved registers from frame token `ply` (token 63, always empty, when not popping)",
             {"lk": 64, **IDX}, {r: ("fr_" + r, 1) for r in REG})
    # ---------------------------------------------------------------- 3
    net.block("3 move squares")
    S("iF", "iT", "gt")
    net.note("iF / iT: this square is the from / to square of the current move")
    net.eq(add(IDX, {"F": -1}), 0, {"iF": 1})
    o = add(IDX, {"T": -1})
    if castling:
        S("Tm", "Tp", "Tmm")
        net.note("iT, Tm, Tp, Tmm: square minus T is 0, -1, +1, -2 (six shared units)")
        want = {0: "iT", -1: "Tm", 1: "Tp", -2: "Tmm"}
        for k in range(-3, 3):   # unit relu(o - k); [o==j] = u(j-1) - 2u(j) + u(j+1)
            out = {}
            for j, d in want.items():
                w = {j - 1: 1, j: -2, j + 1: 1}.get(k)
                if w: out[d] = w
            net.n(-k, o, out)
    else: net.eq(o, 0, {"iT": 1})
    if pawns:
        S("iE")
        net.note("iE: square of the pawn that an en-passant capture removes")
        net.eq(add(IDX, {"ep": -1, "wh": 16, "epc": M}), -8 - M, {"iE": 1})
    net.note("gt: the pending score beats alpha")
    net.gate({"s": 1, "a": -1}, ["sv"], {"gt": 1}, m=G); net.gate({"s": 1, "a": -1}, ["sv"], {"gt": -1}, m=G, bias=-1)
    net.note("the restored frame is erased; the restore flag is consumed")
    for r in REG: net.gate({"fr_" + r: 1}, ["lk"], {"fr_" + r: -1}, m=G if r in ("a", "b", "best") else M)
    net.clear("lk", "pop")
    # ---------------------------------------------------------------- 4
    net.block("4 make / unmake; raise alpha")
    pl = {"mv": 1, **({"pp": 1} if pawns else {})}
    two = lambda x, a, b, out: net.gate(x, [a, b], out)
    net.note("vacate: erase the code on from/to squares")
    net.n(-2 * M, {"t": 1, "TRY": M, "um": M, "iF": M, "iT": M}, {"t": -1})
    net.note("make: place the piece on T (pawn code 1 + pp = promoted code), take ownership")
    two(pl, "TRY", "iT", {"t": 1}); net.AND(["TRY", "iT"], [], {"own": 1}); net.AND(["TRY", "iF"], [], {"own": -1}); net.AND(["TRY", "iT", "opp"], [], {"opp": -1})
    net.note("unmake: mover back to F, captured piece back to T")
    two({"mv": 1}, "um", "iF", {"t": 1}); two({"cap": 1}, "um", "iT", {"t": 1, "opp": 1}); net.gate({"cap": 1}, ["um", "iT"], {"opp": -1}, bias=-1)
    net.AND(["um", "iT"], [], {"own": -1}); net.AND(["um", "iF"], [], {"own": 1})
    if pawns:
        net.note("en passant: remove / restore the passed pawn (iE is already gated by epc)")
        net.AND(["TRY", "iE"], [], {"t": -1, "opp": -1}); net.AND(["um", "iE"], [], {"t": 1, "opp": 1})
    if castling:
        net.note("castling: move / restore the rook")
        for op, sg in (("TRY", 1), ("um", -1)):
            for side, src, dst in (("ck", "Tp", "Tm"), ("cq", "Tmm", "Tp")):
                net.AND([op, side, src], [], {"t": -4 * sg, "own": -sg}); net.AND([op, side, dst], [], {"t": 4 * sg, "own": sg})
    net.note("if gt: alpha := s, best := this move")
    net.gate({"s": 1}, ["gt"], {"a": 1}, m=G); net.gate({"a": 1}, ["gt"], {"a": -1}, m=G)
    net.gate({"F": 64, "T": 1, **({"pp": 4096} if pawns else {})}, ["gt"], {"best": 1}, m=G); net.gate({"best": 1}, ["gt"], {"best": -1}, m=G)
    net.clear("gt", "s", "sv", "um", "iT", *(["iE", "Tmm"] if pawns and castling else ["iE"] if pawns else ["Tmm"] if castling else []))
    # ---------------------------------------------------------------- 5
    net.block("5 decode board; node flags")
    S(*pieces, "past", "cut", "cen")
    net.note("one-hot piece type from the code (shared staircase of units relu(t - k))")
    ks = sorted({code[p] + j for p in pieces for j in (-1, 0, 1) if code[p] + j <= 6})
    # [t==c] = relu(t-c+1) - 2relu(t-c) + relu(t-c-1); t <= 6
    for k in range(0, 6):
        out = {}
        for p in pieces:
            w = {code[p] - 1: 1, code[p]: -2, code[p] + 1: 1}.get(k)
            if w: out[p] = w
        if out: net.n(-k, {"t": 1}, out)
    net.note("past: this square is at or beyond the active cursor")
    net.gate(add(IDX, {"F": -1}), ["SEL"], {"past": 1}, bias=1); net.gate(add(IDX, {"T": -1}), ["NXT"], {"past": 1}, bias=1)
    net.note("cut: alpha >= beta"); net.clip({"a": 1, "b": -1}, 1, {"cut": 1})
    net.note("cen: distance from the centre, |2f-7| + |2r-7|")
    for ax in "fr": net.n(-7, {ax: 2}, {"cen": 1}); net.n(7, {ax: -2}, {"cen": 1})
    if pawns:
        S("iP", "more")
        net.note("iP: en-passant target square"); net.eq(add(IDX, {"ep": -1}), 0, {"iP": 1})
        net.note("more: another promotion piece is still to be tried"); net.clip({"pp": 1}, -1, {"more": 1})
    S("leaf", "root")
    net.note("leaf: moves from this ply end the search; root: ply 0")
    net.n(2 - strong, {"dep": -1, "ply": 1}, {"leaf": 1}); net.n(1, {"ply": -1}, {"root": 1})
    if strong:
        S("nq", "qc")
        net.note("captures first: hide empty squares in the capture pass and enemy pieces in the quiet pass")
        net.AND(["NXT"], ["opp", "qz"], {"past": 1}); net.AND(["NXT", "opp", "qz"], [], {"past": 1})
        net.note("nq: this node searches all moves; qc: its children search captures only")
        net.clip({"dep": 1, "ply": -1}, 0, {"nq": 1}); net.clip({"ply": 1, "dep": -1}, 2, {"qc": 1})
    # ---------------------------------------------------------------- 6
    net.block("6 focus square; piece worth")
    S("iX", "v")
    net.note("iX: the square whose moves (NXT) or attackers (TRY, C1, C2, END) are examined")
    net.AND([tuple(["TRY", "END"]), "K", "own"], [], {"iX": 1})
    net.AND([("NXT", "C2") if castling else "NXT", "iF"], [], {"iX": 1})
    if castling: net.AND(["C1", "ck", "Tm"], [], {"iX": 1}); net.AND(["C1", "cq", "Tp"], [], {"iX": 1})
    net.note("v: signed material on this square, plus 14 - cen for a king")
    w = {p: VALUE[p] for p in pieces if VALUE[p]}
    net.gate(w, ["own"], {"v": 1}, m=G); net.gate(w, ["opp"], {"v": -1}, m=G)
    if strong:
        S("hq"); net.head("queens: is there a queen of either colour on the board", {"Q": 1}, {"hq": ("Q", 1)})
        net.note("placement: minor pieces and pawns to the centre, pawns forward, king to a corner while queens are on, else to the centre")
        for who, sg in (("own", 1), ("opp", -1)):
            net.n(14 - 2 * M, {"cen": -1, "N": M, "B": M, who: M}, {"v": 3 * sg}); net.n(14 - 2 * M, {"cen": -1, "P": M, who: M}, {"v": 2 * sg})
            net.n(-3 * M, {"cen": 1, "K": M, who: M, "hq": M}, {"v": 3 * sg}); net.n(14 - 2 * M, {"cen": -1, "K": M, who: M, "hq": -M}, {"v": 3 * sg})
            up, down = ({"wh": M}, -3 * M), ({"wh": -M}, -2 * M)
            for (side, b0), rank, c0 in ((up if who == "own" else down, 1, 0), (down if who == "own" else up, -1, 7)):
                net.n(b0 + c0, {"r": rank, "P": M, who: M, **side}, {"v": 4 * sg})
        net.clear("cen", "hq")
    elif not mop: net.n(14 - 2 * M, {"cen": -1, "K": M, "own": M}, {"v": 1}); net.n(14 - 2 * M, {"cen": -1, "K": M, "opp": M}, {"v": -1}); net.clear("cen")
    net.clear("iF", *(["Tm", "Tp"] if castling else []))
    # ---------------------------------------------------------------- 7
    net.block("7 read focus; sum material; geometry")
    if mop: S("kc", "ko", "kd", "pos", "neg")
    S("xf", "xr", "ev", *["m" + p for p in pieces])
    net.head("focus: read file, rank and piece type of the focus square (h8 when there is none)", {"iX": 64, **IDX}, {"xf": ("f", 1), "xr": ("r", 1), **{"m" + p: (p, 1) for p in pieces}, **({"kc": ("cen", 1)} if mop else {})})
    net.head("material: uniform attention, mean of v times 64 = total", {}, {"ev": ("v", 64)})
    net.note("signed offsets from the focus split into positive parts")
    geo = {"fp": (1, 0), "fn": (-1, 0), "rp": (0, 1), "rn": (0, -1), "dp": (1, -1), "dn": (-1, 1), "ap": (1, 1), "an": (-1, -1)}
    S(*geo)
    for d, (x, y) in geo.items(): net.n(0, {"f": x, "xf": -x, "r": y, "xr": -y}, {d: 1})
    # ---------------------------------------------------------------- 8
    net.block("8 line of sight; effective type")
    CH2 = {"dp": 1, "dn": 1, "ap": 1, "an": 1}       # = 2 * Chebyshev distance
    def on_ray(d, m):
        """0 on the ray, <= -m off it"""
        x, y = RAYS[d]
        if x == 0: return {"fp": -m, "fn": -m, ("rn" if y > 0 else "rp"): -m}
        if y == 0: return {"rp": -m, "rn": -m, ("fn" if x > 0 else "fp"): -m}
        return {**({"dp": -m, "dn": -m} if x == y else {"ap": -m, "an": -m}), ("fn" if x > 0 else "fp"): -m}
    along = {"n": "rp", "s": "rn", "e": "fp", "w": "fn", "ne": "fp", "se": "fp", "sw": "fn", "nw": "fn"}
    S(*["s_" + d for d in rays])
    net.note("s_d = 8 - distance if occupied, on ray d of the focus, and not the focus itself")
    for d in rays:
        net.n(-8, add({"own": 16, "opp": 16, "iX": -16}, on_ray(d, 16), {along[d]: -1}), {"s_" + d: 1})
    net.note("e_X: act as an X. NXT: the focus piece is an X. Otherwise: an enemy X stands here")
    S(*["e" + p for p in pieces])
    if pawns: S("gP")
    if castling: S("gK")
    for p in pieces:
        net.AND(["NXT", "m" + p], [], {"e" + p: 1, **({"gP": 1} if p == "P" else {"gK": 1} if p == "K" and castling else {})})
        net.AND([CHK, "opp", p], [], {"e" + p: 1})
    net.clear("iX")
    # ---------------------------------------------------------------- 9
    net.block("9 nearest blockers")
    S(*["b_" + d for d in rays], *["o_" + d for d in rays])
    for d in rays:
        net.head(f"ray {d}: 8 - distance of the nearest piece from the focus, 0 if the ray is empty",
                 {"s_" + d: 1}, {"b_" + d: ("s_" + d, 1)})
    if mop:
        net.head("enemy king: its distance from the centre and its Manhattan distance from the focus (own king)", {"K": 1, "opp": 1}, {"ko": ("cen", 1), "kd": ("fp", 1)})
        net.blocks[-1]["heads"][-1]["copy"] += [(net.dims[x], net.dims["kd"], 1) for x in ("fn", "rp", "rn")]
        net.note("pos / neg: the mover is ahead / behind in material"); net.clip({"ev": 1}, 0, {"pos": 1}); net.clip({"ev": -1}, 0, {"neg": 1})
        net.clear("cen")
    # ---------------------------------------------------------------- 10
    net.block("10 open rays")
    if mop:
        net.note("mop-up: ahead, add ko - kd; behind, subtract kc - kd (32 keeps the units positive)")
        net.gate({"ko": 1, "kd": -1}, ["pos"], {"ev": 1}, bias=32); net.gate({"kc": 1, "kd": -1}, ["neg"], {"ev": -1}, bias=32)
        net.n(0, {"pos": 1}, {"pos": -1, "ev": -32}); net.n(0, {"neg": 1}, {"neg": -1, "ev": 32}); net.clear("kc", "ko", "kd")
    net.note("o_d: on ray d and no piece strictly between here and the focus")
    for d in rays: net.clip(add(on_ray(d, 16), {along[d]: -1, "b_" + d: -1}), 9, {"o_" + d: 1})
    net.clear(*["s_" + d for d in rays])
    # ---------------------------------------------------------------- 11
    net.block("11 candidates")
    S("c")
    ro, bi = ["o_" + d for d in rays if 0 in RAYS[d]], ["o_" + d for d in rays if 0 not in RAYS[d]]
    net.note("c > 0: pseudo-legal target (NXT), attacker of the focus (checks), or movable piece (SEL)")
    if rooky: net.n(-8, {**{x: 1 for x in ro}, **{"e" + p: 8 for p in "RQ" if has(p)}, "own": -8}, {"c": 1})
    if bishy: net.n(-8, {**{x: 1 for x in bi}, **{"e" + p: 8 for p in "BQ" if has(p)}, "own": -8}, {"c": 1})
    net.note("king: Chebyshev distance 1"); net.n(0, {"eK": 3, **{k: -1 for k in CH2}, "own": -3}, {"c": 1})
    if has("N"):
        net.note("knight: 4*(2*Chebyshev) + Manhattan == 19")
        L = add({k: 4 for k in CH2}, {"fp": 1, "fn": 1, "rp": 1, "rn": 1})
        net.eq(add(L, {"eN": 2 * M, "own": -2 * M}), -19 - 2 * M, {"c": 1})
    if pawns:
        net.note("pawn pushes: open ray forward, empty square, distance <= 1 (2 from the home rank)")
        for col, fwd, dist, home in (("w", "n", "rp", {"xr": -8}), ("b", "s", "rn", {"xr": 8})):
            # 2 - dist + (0 if on home rank else -large) covers distance 2; a separate +1 covers distance 1
            side, b = ({"wh": 32}, -32) if col == "w" else ({"wh": -32}, 0)
            occ = {"own": -32, "opp": -32}
            net.n(b - 64 + 2, add({"gP": 32, "o_" + fwd: 32, dist: -1}, side, occ), {"c": 1})
            net.n(b - 64 + 3 + (8 if col == "w" else -48), add({"gP": 32, "o_" + fwd: 32, dist: -1}, side, occ, home), {"c": 1})
        net.note("pawn captures (and pawn attackers): forward diagonal, distance 1, enemy or en-passant square")
        for col, dg in (("w", ("o_ne", "o_nw")), ("b", ("o_se", "o_sw"))):
            side, b = ({"wh": 16}, -16) if col == "w" else ({"wh": -16}, 0)
            net.n(b - 96 + 3, add({"eP": 64, dg[0]: 16, dg[1]: 16, "opp": 16, "iP": 16, "own": -64}, side, {k: -1 for k in CH2}), {"c": 1})
    if castling:
        net.note("castling: right held, nearest piece on that side is the rook in its corner, king moves two")
        net.n(-3 * 256 + 5 * 32 + 5, add({"gK": 256, "rk": 256, "o_e": 256, "b_e": -32, "own": -256}, {k: -1 for k in CH2}), {"c": 1})
        net.n(-3 * 256 + 4 * 32 + 5, add({"gK": 256, "rq": 256, "o_w": 256, "b_w": -32, "own": -256}, {k: -1 for k in CH2}), {"c": 1})
    net.note("piece selection"); net.AND(["SEL", "own"], [], {"c": 1})
    net.clear(*ro, *bi, *["b_" + d for d in rays], *["e" + p for p in pieces])
    # ---------------------------------------------------------------- 12
    net.block("12 eligible")
    S("el")
    net.note("el: candidate strictly before the cursor"); net.clip({"c": 1, "past": -M}, 0, {"el": 1})
    net.clear("c", "past")
    # ---------------------------------------------------------------- 13
    net.block("13 pick; decide")
    S("fd", "pi", "pc")
    S("gE", *(["pe"] if pawns else []), *(["pk", "pq"] if castling else []))
    ev = ["e1", "e2", "e3", "e5", "e6", "e7", "aL", "aN", "xP", "xH"] + (["e4"] if pawns else []) + (["e8", "e9"] if castling else [])
    S(*ev)
    h = {"fd": ("el", 1), "pi": ("r", 8), "pc": ("t", 1)}
    if pawns: h["pe"] = ("iP", 1)
    if castling: h["pk"] = ("fp", 1); h["pq"] = ("fn", 1)
    net.head("pick: highest eligible square; read its index, piece, and offset from the focus", {"el": 64, **IDX}, h)
    net.blocks[-1]["heads"][-1]["copy"].append((net.dims["f"], net.dims["pi"], 1))
    more = ["more"] if pawns else []
    net.note("events: SEL found / none; NXT cut / next promotion / target found / none")
    net.AND(["SEL", "fd"], [], {"e1": 1}); 
    if strong:
        S("e0"); net.note("no piece left: switch to quiet moves once, unless only captures are allowed here")
        net.AND(["SEL"], ["fd", "nq"], {"e2": 1}); net.AND(["SEL", "qz"], ["fd"], {"e2": 1}); net.AND(["SEL", "nq"], ["fd", "qz"], {"e0": 1})
    else: net.AND(["SEL"], ["fd"], {"e2": 1})
    net.AND(["NXT", "cut"], [], {"e3": 1})
    if pawns: net.AND(["NXT", "more"], ["cut"], {"e4": 1})
    net.AND(["NXT", "fd"], ["cut"] + more, {"e5": 1}); net.AND(["NXT"], ["cut", "fd"] + more, {"e6": 1})
    net.note("events: own king attacked; castling tests; move accepted at a leaf (aL) or inner node (aN)")
    tr = tuple(x for x in CHK if x != "END"); net.AND([tr, "fd"], [], {"e7": 1})
    cs = ["ck", "cq"] if castling else []
    net.AND(["TRY", "leaf"], ["fd"] + cs, {"aL": 1}); net.AND(["TRY"], ["fd", "leaf"] + cs, {"aN": 1})
    if castling:
        net.AND(["TRY", ("ck", "cq")], ["fd"], {"e8": 1}); net.AND(["C1"], ["fd"], {"e9": 1})
        net.AND(["C2", "leaf"], ["fd"], {"aL": 1}); net.AND(["C2"], ["fd", "leaf"], {"aN": 1})
    net.note("events: node returns to its parent (xP) or halts at the root (xH)")
    net.AND(["END"], ["root"], {"xP": 1}); net.AND(["END", "root"], [], {"xH": 1})
    net.n(0, {"v": 1}, {"v": -1}); net.n(0, {"v": -1}, {"v": 1})
    net.clear("el", "cut", "xf", "xr", *geo, *pieces, *["m" + p for p in pieces if not (p in "PK" and (pawns if p == "P" else castling))],
              *(["iP", "more"] if pawns else []), "leaf", "root")
    if pawns:
        S("dbl"); net.note("dbl: a pawn moved two ranks")
        net.n(-15 - M, {"T": 1, "F": -1, "mv": -M, "TRY": 2 * M}, {"dbl": 1}); net.n(-15 - M, {"T": -1, "F": 1, "mv": -M, "TRY": 2 * M}, {"dbl": 1})
    if castling:
        S("hTk", "hTq", "hFk", "hFq", "mk"); net.note("hT*: T is the opponent's rook corner; hF*: F is ours; mk: a king moved")
        net.eq({"T": 1, "wh": -56}, -7, {"hTk": 1}); net.eq({"T": 1, "wh": -56}, 0, {"hTq": 1})
        net.eq({"F": 1, "wh": 56}, -63, {"hFk": 1}); net.eq({"F": 1, "wh": 56}, -56, {"hFq": 1}); net.n(-5, {"mv": 1}, {"mk": 1})
    net.note("frame address for a push"); net.eq(add(IDX, {"ply": -1}), 0, {"gE": 1})
    # ---------------------------------------------------------------- 14
    net.block("14 write registers; push / pop")
    net.note("program counter: every phase ends, the event starts the next")
    net.clear("SEL", "NXT", "TRY", *(["C1", "C2"] if castling else []), "END")
    U = lambda e, out: net.n(0, {e: 1}, {**out, e: out.get(e, 0) - 1})
    # e-flags are cleared by the same unit that applies their constant effects
    U("e1", {"NXT": 1, "T": 64}); U("e2", {"END": 1}); U("e3", {"END": 1}); U("e5", {"TRY": 1}); U("e6", {"SEL": 1}); U("e7", {"NXT": 1, "um": 1})
    if pawns: U("e4", {"TRY": 1, "pp": -1})
    if castling: U("e8", {"C1": 1}); U("e9", {"C2": 1})
    if strong: U("e0", {"SEL": 1, "qz": 1, "F": 64})
    U("aL", {"NXT": 1, "um": 1, "sv": 1})
    U("aN", {"SEL": 1, "F": 64, "T": 64, "ply": 1, "wh": 1, **({"ep": 64} if pawns else {})})
    U("xP", {"NXT": 1, "um": 1, "sv": 1, "pop": 1, "ply": -1, "wh": 1, "any": 1}); U("xH", {"HLT": 1})
    net.note("flip side to move on push and pop")
    net.AND(["wh", ("aN", "xP")], [], {"wh": -2}); net.AND(["own", ("aN", "xP")], [], {"own": -1, "opp": 1}); net.AND(["opp", ("aN", "xP")], [], {"opp": -1, "own": 1})
    net.note("any := 1 on acceptance at a leaf, 0 on push, 1 on pop (only accepted moves are pushed)")
    net.AND(["aL"], ["any"], {"any": 1}); net.AND(["any", ("aN", "xP")], [], {"any": -1})
    net.note("push: save every register in frame token `ply`")
    big = {"a", "b", "best"}
    for r in REG: net.gate({r: 1}, ["aN", "gE"], {"fr_" + r: 1}, m=G if r in big else M)
    net.note("clear registers: all on push/pop; move registers on a new piece or target")
    new = {"F": ["e1"] + (["e0"] if strong else []), "mv": ["e1"], "T": ["e1", "e5"], "cap": ["e1", "e5"], "pp": ["e1", "e5"], "epc": ["e1", "e5"], "ck": ["e1", "e5"], "cq": ["e1", "e5"]}
    for r in REG:
        m = G if r in big else M
        net.n(-m, {r: 1, "aN": m, "xP": m, **{e: m for e in new.get(r, [])}}, {r: -1})
    net.note("new piece: F, mv; new target: T, cap")
    net.gate({"pi": 1}, ["e1"], {"F": 1}); net.gate({"pc": 1}, ["e1"], {"mv": 1}); net.gate({"pi": 1}, ["e5"], {"T": 1}); net.gate({"pc": 1}, ["e5"], {"cap": 1})
    if pawns:
        net.note("pawn target on the last rank: start with the queen (pp = 4); en-passant capture flag")
        for x, b in (({"pi": 1}, -55), ({"pi": -1}, 8)):
            net.gate(x, ["e5", "mP"], {"pp": 4}, bias=b); net.gate(x, ["e5", "mP"], {"pp": -4}, bias=b - 1)
        net.AND(["e5", "mP", "pe"], [], {"epc": 1})
    if castling:
        net.note("king target two files away = castling")
        net.gate({"pk": 1}, ["e5", "mK"], {"ck": 1}, bias=-1); net.gate({"pq": 1}, ["e5", "mK"], {"cq": 1}, bias=-1)
        net.note("child's rights: own = opponent's unless the move lands on that corner; theirs = ours unless king or that rook moved")
        net.AND(["ok", "aN"], ["hTk"], {"rk": 1}); net.AND(["oq", "aN"], ["hTq"], {"rq": 1})
        net.AND(["rk", "aN"], ["hFk", "mk"], {"ok": 1}); net.AND(["rq", "aN"], ["hFq", "mk"], {"oq": 1})
    net.note("double push sets the child's en-passant square to the midpoint") if pawns else None
    if pawns: net.n(64 - 2 * M, {"F": -.5, "T": -.5, "aN": M, "dbl": M}, {"ep": -1})
    net.note("push: (alpha, beta) := (-beta, -alpha)")
    net.gate({"b": -1}, ["aN"], {"a": 1}, m=G, bias=2 * O); net.gate({"a": -1}, ["aN"], {"b": 1}, m=G, bias=2 * O)
    if strong:
        net.note("child may decline to capture: raise its alpha to the standing score, and never report mate there")
        net.gate({"b": 1, "ev": -1}, ["aN", "qc"], {"a": 1}, m=G, bias=-O); net.AND(["aN", "qc"], [], {"any": 1}); net.clear("nq", "qc")
    net.note("score: leaf = material; return = -(alpha), or mated in `ply`, or stalemate")
    net.gate({"ev": 1}, ["aL"], {"s": 1}, m=G, bias=O)
    net.gate({"a": -1}, ["xP", "any"], {"s": 1}, m=G, bias=2 * O)
    net.gate({}, ["xP", "!any"], {"s": 1}, m=G, bias=O)
    net.gate({"ply": -1}, ["xP", "fd", "!any"], {"s": 1}, m=G, bias=MATE)
    net.clear("fd", "pi", "pc", "gE", *(["pe", "mP", "gP", "dbl"] if pawns else []), *(["pk", "pq", "mK", "gK", "hTk", "hTq", "hFk", "hFq", "mk"] if castling else []))
    net.note("ev is signed: two units clear it"); net.n(0, {"ev": 1}, {"ev": -1}); net.n(0, {"ev": -1}, {"ev": 1})
    return net

def dense_shapes(net):
    d = len(net.dims); out = []
    for b in net.blocks:
        out.append(dict(name=b["name"], heads=[len({s for s, _, _ in h["copy"]}) for h in b["heads"]], ff=len(b["mlp"])))
    return d, out

def count(net):
    """(total, non-zero, ternary share). Total = every entry of every dense matrix, bias and position embedding."""
    d, shapes = dense_shapes(net); total = nz = tern = 0
    total += 64 * 3; nz += 64 + 56 + 56; tern += 64 + 8 + 8
    for b, s in zip(net.blocks, shapes):
        for h, dv in zip(b["heads"], s["heads"]):
            total += 2 * d + 2 * d * dv                    # W_Q, W_K (d x 1), W_V (d x dv), W_O (dv x d)
            ws = ([1] if h["key"] else []) + [w for _, w in h["key"]] + [1] * dv + [w for *_, w in h["copy"]]
            nz += len(ws); tern += sum(abs(w) == 1 for w in ws)
        for bias, i, o in b["mlp"]:
            ws = [w for _, w in i + o] + ([bias] if bias else [])
            nz += len(ws); tern += sum(abs(w) == 1 for w in ws)
        total += s["ff"] * (2 * d + 1)
    return dict(d_model=d, blocks=len(net.blocks), heads=sum(len(s["heads"]) for s in shapes), neurons=sum(s["ff"] for s in shapes), total=total, nonzero=nz, ternary=tern)

if __name__ == "__main__":
    here = Path(__file__).parent
    for name, cfg in RUNGS.items():
        net = build(**cfg)
        (here / f"{name}.json").write_text(json.dumps(dict(dims=list(net.dims), kind=net.kind, doc=net.doc, blocks=net.blocks), separators=(",", ":")))
        print(name, count(net))
