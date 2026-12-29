"""Check an illegal-move report:  python tools/check_report.py "<fen>" [move]"""
import sys
from pathlib import Path
import chess
sys.path.insert(0, str(Path(__file__).parent.parent))
from bot.engine import Engine

def unseen(b, m):
    """a legal move the engine cannot generate"""
    return b.is_castling(m) or b.is_en_passant(m) or m.promotion in (chess.KNIGHT, chess.BISHOP, chess.ROOK)

b = chess.Board(sys.argv[1]); legal = list(b.legal_moves); r = Engine(1000).play(b.fen())
print(f"engine plays {r['move']} (depth {r['depth']})")
ok = r["move"] != "0000" and chess.Move.from_uci(r["move"]) in legal
if ok: print("That move is legal, so the report does not reproduce" + (f" (reported: {sys.argv[2]})." if len(sys.argv) > 2 else "."))
elif not legal: print("The game is already over in this position.")
elif all(unseen(b, m) for m in legal): print("KNOWN GAP: every legal move here is one the engine cannot see:", *legal)
else: print("NEW BUG: it had visible legal moves:", *[m for m in legal if not unseen(b, m)])
