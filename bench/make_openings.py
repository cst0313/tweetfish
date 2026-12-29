"""Write openings.txt: random 6-ply lines Stockfish calls balanced (|eval| <= 40cp at depth 10)."""
import random, sys
from pathlib import Path
import chess, chess.engine
r, out = random.Random(280), set()
with chess.engine.SimpleEngine.popen_uci(sys.argv[1]) as e:
    while len(out) < 250:
        b = chess.Board()
        for _ in range(6): b.push(r.choice(list(b.legal_moves)))
        if b.is_game_over(): continue
        if abs(e.analyse(b, chess.engine.Limit(depth=10))["score"].white().score(mate_score=9999)) <= 40:
            out.add(" ".join(m.uci() for m in b.move_stack))
Path(__file__).with_name("openings.txt").write_text("\n".join(sorted(out)) + "\n")
