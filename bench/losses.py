"""Where do games go wrong?  python bench/losses.py <stockfish> <pgn> [<pgn>...]   (the engine is player "A")"""
import collections, sys
from concurrent.futures import ThreadPoolExecutor
import chess, chess.engine, chess.pgn
SF, files = sys.argv[1], sys.argv[2:]; games = []
for f in files:
    h = open(f)
    while (g := chess.pgn.read_game(h)): games.append(g)
LIMIT = 40; games = [g for g in games if g.headers["Result"] == "1/2-1/2" or (g.headers["Result"] == "0-1") == (g.headers["White"] == "A")][:LIMIT * len(files)]
def study(gs):
    out = []
    with chess.engine.SimpleEngine.popen_uci(SF) as e:
        for g in gs:
            me = g.headers["White"] == "A"; b = g.board(); ev = []; prev = None
            res = {"1-0": 1, "0-1": 0}.get(g.headers["Result"], .5); res = res if me else 1 - res
            if res == 1: continue
            for m in g.mainline_moves():
                mine = b.turn == me; i = e.analyse(b, chess.engine.Limit(nodes=6000)); s = i["score"].pov(me).score(mate_score=3000); best = i["pv"][0] if "pv" in i else None
                ev.append((max(-1500, min(1500, s)), mine, b.copy(stack=False), m, best, len(b.move_stack))); b.push(m)
            peak = max(x[0] for x in ev); why = g.headers["Termination"].split()[0]
            worst = None
            for x, y in zip(ev, ev[1:]):
                if x[1] and x[0] > -150 and x[0] - y[0] >= 150: worst = (x, y); break       # first serious mistake while still in the game
            out.append((res, why, peak, worst, [x[0] - y[0] for x, y in zip(ev, ev[1:]) if x[1] and abs(x[0]) < 600], len(ev), ev[-1][0]))
    return out
N = 4; R = [r for rs in ThreadPoolExecutor(N).map(study, [games[i::N] for i in range(N)]) for r in rs]
print("not won:", len(R), collections.Counter((r[0], r[1]) for r in R)); d = [x for r in R for x in r[4]]
print("average centipawn loss", round(sum(max(0, x) for x in d) / len(d)), "| had +3.00 or more but did not win:", sum(r[2] >= 300 for r in R), "| of those, drawn:", collections.Counter(r[1] for r in R if r[2] >= 300 and r[0] == .5))
C = collections.Counter(); ex = {}
for r in R:
    if not r[3]: C["no single mistake"] += 1; continue
    x, y = r[3]; b, m, best = x[2], x[3], x[4]; after = b.copy(); after.push(m); ref = y[4]; tags = []
    if ref:
        a2 = after.copy(); 
        if after.is_capture(ref): tags.append("reply captures")
        elif after.gives_check(ref): tags.append("reply checks")
        else: tags.append("quiet reply")
        if after.piece_type_at(ref.from_square) == 1 and abs(ref.to_square - ref.from_square) == 16: tags.append("reply is double push")
        if ref.promotion: tags.append("reply promotes")
    if y[0] <= -1400: tags.append("walks into mate/ruin")
    if best and b.is_castling(best): tags.append("best was castling")
    if best and b.piece_type_at(best.from_square) == 1 and abs(best.to_square - best.from_square) == 16: tags.append("best was double push")
    if best and best.promotion or b.piece_type_at(m.from_square) == 1 and chess.square_rank(m.to_square) in (0, 7): tags.append("promotion")
    if b.piece_type_at(m.from_square) == 6: tags.append("king move")
    if b.piece_type_at(m.from_square) == 1: tags.append("pawn move")
    if len(b.piece_map()) <= 12: tags.append("endgame")
    for t in tags: C[t] += 1; ex.setdefault(t, []).append(f"{b.fen()}  played {b.san(m)} best {b.san(best) if best else '-'} reply {after.san(ref) if ref else '-'}  {x[0]}->{y[0]}")
print("first serious mistake:"); [print(f"  {n:3} {t}") for t, n in C.most_common()]
for t in ("quiet reply", "reply captures", "king move", "endgame"): print(f"\n{t}"); [print("  ", x) for x in ex.get(t, [])[:7]]
