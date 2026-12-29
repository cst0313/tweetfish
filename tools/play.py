"""Play the 280-character engine in a browser:  python tools/play.py [--port 8280] [--no-open]
Needs gcc and `pip install -r bot/requirements.txt`. Listens on this computer only.

The server owns every game: it checks the human's moves, runs engine/engine.c for the replies without
filtering them, and decides the result, so a shared win picture is always of a real win.
Set PUBLIC_URL to put a link in shared results once the page is hosted somewhere."""
import argparse, html, json, os, re, secrets, sqlite3, sys, threading, time, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import chess, chess.svg, resvg_py
R = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(R))
from bot.engine import Engine, SOURCE
from bot.render import COLORS

THINK_MS = 1000
class Oops(Exception): pass

class Games:
    def __init__(self, path, engine):
        self.e, self.lock, self.cpu = engine, threading.RLock(), threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False); self.db.row_factory = sqlite3.Row
        self.db.execute("CREATE TABLE IF NOT EXISTS games(id TEXT PRIMARY KEY, white INT, moves TEXT DEFAULT '', result TEXT, how TEXT, bad TEXT, turns INT, at REAL)")
    def row(self, id):
        g = self.db.execute("SELECT * FROM games WHERE id=?", (str(id),)).fetchone()
        if not g: raise Oops("That game does not exist any more. Start a new one.")
        return g
    def board(self, g):
        b = chess.Board()
        for m in g["moves"].split(): b.push_uci(m)
        return b
    def new(self, white):
        id = secrets.token_urlsafe(9)
        with self.lock, self.db: self.db.execute("INSERT INTO games(id,white,at) VALUES(?,?,?)", (id, int(bool(white)), time.time()))
        return self.state(id)
    def state(self, id):
        with self.lock: g = self.row(id); b = self.board(g)
        mine = b.turn == bool(g["white"]) and not g["result"]; k = b.king(b.turn)
        return dict(id=g["id"], fen=b.board_fen(), white=bool(g["white"]), mine=mine, last=b.peek().uci()[:4] if b.move_stack else None, check=chess.square_name(k) if b.is_check() else None,
                    legal=[m.uci() for m in b.legal_moves] if mine else [], turns=self.turns(g, b), result=g["result"], how=g["how"], bad=g["bad"])
    def turns(self, g, b): return (len(b.move_stack) + (1 if g["white"] else 0)) // 2
    def finish(self, g, b, extra=None):
        """store the position; close the game if it is over"""
        o = b.outcome(claim_draw=True); res = how = None
        if extra: res, how = "win", "illegal move"
        elif o: res = "draw" if o.winner is None else "win" if o.winner == bool(g["white"]) else "loss"; how = o.termination.name.lower().replace("_", " ")
        with self.db: self.db.execute("UPDATE games SET moves=?, result=?, how=?, bad=?, turns=? WHERE id=?", (" ".join(m.uci() for m in b.move_stack), res, how, extra, self.turns(g, b), g["id"]))
    def move(self, id, uci):
        with self.lock:
            g = self.row(id); b = self.board(g)
            if g["result"] or b.turn != bool(g["white"]): raise Oops("It is not your turn.")
            m = chess.Move.from_uci(uci) if re.fullmatch(r"[a-h][1-8][a-h][1-8][nbrq]?", str(uci)) else None
            if m not in b.legal_moves: raise Oops("That move is not legal.")
            b.push(m); self.finish(g, b)
        return self.state(id)
    def reply(self, id):
        with self.lock: g = self.row(id); b = self.board(g)
        if g["result"] or b.turn == bool(g["white"]): return self.state(id)
        with self.cpu: r = self.e.play(b.fen())
        with self.lock:
            g = self.row(id)
            if g["moves"] == " ".join(m.uci() for m in b.move_stack) and not g["result"]:
                m = chess.Move.from_uci(r["move"]) if r["move"] != "0000" else None
                if m in b.legal_moves: b.push(m); self.finish(g, b)
                else: self.finish(g, b, extra=r["move"])
        return dict(self.state(id), depth=r["depth"])
    def card(self, id):
        """1200 x 675 picture of a won game"""
        with self.lock: g = self.row(id); b = self.board(g)
        if g["result"] != "win": raise Oops("Only won games have a card.")
        inner = chess.svg.board(b, orientation=bool(g["white"]), lastmove=b.peek() if b.move_stack else None, size=595, coordinates=False, colors=COLORS)
        inner = inner.replace("<svg ", '<svg x="565" y="40" ', 1); t = lambda y, s, size, w=400, c="#17212b": f'<text x="56" y="{y}" font-family="Segoe UI, Helvetica, Arial, DejaVu Sans, sans-serif" font-size="{size}" font-weight="{w}" fill="{c}">{html.escape(s)}</text>'
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1200" height="675"><rect width="1200" height="675" fill="#f4f6f7"/>'
               + t(300, "I beat", 84, 700) + t(390, "Tweetfish!", 84, 700) + t(452, "A chess engine that fits in one post", 26, 400, "#53626f") + inner + "</svg>")
        return bytes(resvg_py.svg_to_bytes(svg_string=svg))

def page(engine):
    P = {c + p: chess.svg.piece(chess.Piece.from_symbol(p.upper() if c == "w" else p)) for c in "wb" for p in "pnbrqk"}
    t = (R / "tools/play.html").read_text(encoding="utf-8")
    return (t.replace("__SOURCE__", html.escape(SOURCE.read_text())).replace("__PIECES__", json.dumps(P).replace("</", "<\\/"))
            .replace("__URL__", json.dumps(os.environ.get("PUBLIC_URL", "")))).encode()

def server(port, db):
    e = Engine(THINK_MS); G = Games(db, e); HTML = page(e)
    class H(BaseHTTPRequestHandler):
        def send(self, body, kind="application/json", code=200):
            if not isinstance(body, bytes): body = json.dumps(body).encode()
            self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)
        def guard(self, f):
            try: f()
            except Oops as x: self.send({"error": str(x)}, code=400)
            except (KeyError, ValueError, TypeError, AttributeError): self.send({"error": "That request was not understood."}, code=400)
            except Exception as x: print("error:", repr(x), file=sys.stderr); self.send({"error": "The engine failed to answer. Try again."}, code=500)
        def do_GET(self):
            p = self.path.split("?")[0]
            def f():
                if p == "/": self.send(HTML, "text/html; charset=utf-8")
                elif p == "/transformer": self.send((R / "looped-transformer/web/play.html").read_bytes(), "text/html; charset=utf-8")
                elif p.startswith("/api/game/"): self.send(G.state(p[10:]))
                elif p.startswith("/card/") and p.endswith(".png"): self.send(G.card(p[6:-4]), "image/png")
                else: self.send({"error": "Not found"}, code=404)
            self.guard(f)
        def do_POST(self):
            def f():
                if self.headers.get_content_type() != "application/json": raise ValueError
                q = json.loads(self.rfile.read(min(int(self.headers["Content-Length"]), 4096)))
                self.send({"/api/new": lambda: G.new(q["white"]), "/api/move": lambda: G.move(q["id"], q["move"]), "/api/reply": lambda: G.reply(q["id"])}[self.path]())
            self.guard(f)
        def log_message(self, *a): pass
    return ThreadingHTTPServer(("127.0.0.1", port), H)

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--port", type=int, default=8280); a.add_argument("--no-open", action="store_true"); a.add_argument("--db", default=str(R / "play.db")); z = a.parse_args()
    s = server(z.port, z.db); print(f"http://localhost:{z.port}   (Ctrl+C stops it)", flush=True)
    if not z.no_open: webbrowser.open(f"http://localhost:{z.port}")
    try: s.serve_forever()
    except KeyboardInterrupt: pass
