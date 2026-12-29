"""Reply bot: people play the 280-character engine by replying to a post.

  python -m bot.bot start <post id or url> [--db bot.db]   open a game on one of the bot account's own posts
  python -m bot.bot run [--window 300] [--poll 60]         serve every live game
  python -m bot.bot export site/data                       write positions.jsonl and the human-wins table
  python -m bot.bot local                                  play in the terminal, no X account needed

The bot answers only inside its own threads, by replying to its own latest post.
"""
import argparse, collections, json, logging, re, time
from pathlib import Path
import chess
from . import moves, render
from .engine import Engine
from .store import Store
from .x_api import RateLimited, Rejected, Transient

log = logging.getLogger("bot")
MAX_TRIES = 12

class Bot:
    def __init__(self, store, api, engine, window=300, poll=60, clock=time.time):
        self.s, self.api, self.e, self.window, self.poll, self.now = store, api, engine, window, poll, clock
        self.quiet = 0     # no reads before this time

    # ---- games
    def start(self, root, fen=chess.STARTING_FEN):
        g = self.s.one("SELECT status FROM games WHERE root=?", root)
        if g: raise SystemExit(f"thread {root} already has a {g['status']} game")
        b = chess.Board(fen)
        with self.s.db:
            self.s.run("INSERT INTO games(root,start_fen,human,since,last_post,created) VALUES(?,?,?,?,?,?)", root, fen, "w" if b.turn else "b", root, root, self.now())
            self.queue(root, b, f"I am a chess engine that fits in one post: {self.e.chars} characters of C. You are {'White' if b.turn else 'Black'}.\n\n"
                                "Reply with a move (e4, Nf3, e2e4). Most votes wins.")

    def board(self, g):
        b = chess.Board(g["start_fen"])
        for m in g["moves"].split(): b.push_uci(m)
        return b

    def queue(self, root, board, text):
        n = self.s.one("SELECT COUNT(*) c FROM outbox WHERE root=?", root)["c"]
        self.s.run("INSERT INTO outbox(root,key,text,png) VALUES(?,?,?,?)", root, f"chess280-{root}-{n}", text, render.png(board, self.human(root)))
    def human(self, root): return self.s.one("SELECT human FROM games WHERE root=?", root)["human"] == "w"

    # ---- reading
    def read(self, g):
        """Collect new replies. One vote per person per move: the latest legal one counts."""
        got = self.api.replies(g["root"], g["since"])
        me = self.me()
        with self.s.db:
            b = self.board(g); opened = g["window_ends"]
            for r in got:
                if r["author"] == me or self.s.one("SELECT 1 FROM replies WHERE post=?", r["id"]): continue
                # ids grow with time: a reply older than the current board was about the previous one
                m, why = moves.parse(r["text"], b) if int(r["id"]) > int(g["last_post"]) else (None, "late")
                self.s.run("INSERT INTO replies VALUES(?,?,?,?,?,?,?,?)", r["id"], g["root"], b.ply(), r["author"], r["name"], r["text"], m.uci() if m else why, self.now())
                if m:
                    self.s.run("INSERT INTO votes VALUES(?,?,?,?,?,?,?) ON CONFLICT(root,ply,author) DO UPDATE SET post=excluded.post, move=excluded.move, at=excluded.at",
                               g["root"], b.ply(), r["author"], r["name"], r["id"], m.uci(), self.now())
                    opened = opened or self.now() + self.window
            if got: self.s.run("UPDATE games SET since=?, window_ends=? WHERE root=?", got[-1]["id"], opened, g["root"])

    def me(self):
        if self.s.get("me") is None:
            v = self.api.me()
            with self.s.db: self.s.put("me", v)
        return self.s.get("me")

    # ---- playing
    def turn(self, g):
        """The window has closed: play the winning vote, let the engine answer, queue the post. One transaction."""
        b = self.board(g); root = g["root"]
        rows = self.s.all("SELECT * FROM votes WHERE root=? AND ply=? ORDER BY CAST(post AS INTEGER)", root, b.ply())
        tally = collections.Counter(r["move"] for r in rows)          # first-seen order breaks ties: earliest vote wins
        pick, n = tally.most_common(1)[0]
        info = None; after = b.copy(); san = after.san(chess.Move.from_uci(pick)); after.push_uci(pick)
        if not after.is_game_over(claim_draw=True): info = self.e.play(after.fen())
        with self.s.db:
            self.s.log(root, b, pick, "human", True, votes=dict(tally), at=self.now())
            line = f"You played {san}" + (f" ({n} of {len(rows)} votes)" if len(rows) > 1 else "") + "."
            done, new = None, g["moves"].split() + [pick]
            if info:
                m = chess.Move.from_uci(info["move"]) if info["move"] != "0000" else None
                legal = m in after.legal_moves
                self.s.log(root, after, info["move"], "engine", legal, info=info, eng=self.e, at=self.now())
                if not legal:
                    done = (g["human"], "illegal move"); line += f"\n\nI tried {info['move']}, which is illegal. {self.e.chars} characters do not cover every rule. You win."
                else:
                    esan = after.san(m); after.push(m); new.append(info["move"]); line += f"\n\nI play {esan} (depth {info['depth']})."
            if not done and after.is_game_over(claim_draw=True):
                o = after.outcome(claim_draw=True); done = ("draw" if o.winner is None else "w" if o.winner else "b", o.termination.name.lower().replace("_", " "))
                line += "\n\n" + (f"Draw: {done[1]}." if done[0] == "draw" else "Checkmate. You win!" if done[0] == g["human"] else "Checkmate. Good game!")
            elif not done: line += "\n\nYour move."
            self.s.run("UPDATE games SET moves=?, window_ends=NULL, status=?, result=?, reason=? WHERE root=?", " ".join(new), "done" if done else "live", *(done or (None, None)), root)
            self.queue(root, after, line)

    # ---- posting
    def flush(self):
        """Send queued posts in order, per thread. Nothing leaves the queue until X has returned a post id."""
        blocked = set()
        for o in self.s.all("SELECT * FROM outbox WHERE post IS NULL ORDER BY id"):
            if o["root"] in blocked: continue
            if o["not_before"] > self.now(): blocked.add(o["root"]); continue
            try:
                media = o["media"]
                if not media:
                    media = self.api.upload(o["png"])
                    with self.s.db: self.s.run("UPDATE outbox SET media=? WHERE id=?", media, o["id"])
                parent = self.s.one("SELECT last_post FROM games WHERE root=?", o["root"])["last_post"]
                pid = self.api.post(o["text"], media, parent, o["key"])       # same key on retry: X returns the first result
                with self.s.db:
                    self.s.run("UPDATE outbox SET post=?, png=NULL, error=NULL WHERE id=?", pid, o["id"])
                    self.s.run("UPDATE games SET last_post=? WHERE root=?", pid, o["root"])
            except RateLimited as e: self._later(o, e.until, e); return       # limits are per account: stop everything
            except Transient as e: self._later(o, self.now() + min(900, 5 * 2 ** o["tries"]), e); blocked.add(o["root"])
            except Rejected as e:
                # keep it queued and visible; a human has to look (revoked key, deleted parent, policy block)
                log.error("post rejected, will retry hourly: %s", e); self._later(o, self.now() + 3600, e, drop_media=True); blocked.add(o["root"])
    def _later(self, o, when, err, drop_media=False):
        log.warning("outbox %s delayed to %s: %s", o["id"], time.strftime("%H:%M:%S", time.localtime(when)), err)
        with self.s.db: self.s.run("UPDATE outbox SET not_before=?, tries=tries+1, error=?" + (", media=NULL" if drop_media else "") + " WHERE id=?", when, str(err), o["id"])

    def tick(self):
        self.flush()
        for g in self.s.all("SELECT * FROM games WHERE status='live'"):
            if self.s.one("SELECT 1 FROM outbox WHERE root=? AND post IS NULL", g["root"]): continue     # people have not seen the position yet
            seen = False
            if self.now() >= self.quiet:
                try: self.read(g); seen = True
                except RateLimited as e: self.quiet = e.until; log.warning("reads paused: %s", e)
                except (Transient, Rejected) as e: log.warning("read failed: %s", e)
            g = self.s.one("SELECT * FROM games WHERE root=?", g["root"])
            # close only on a successful look at the thread, so votes cast during an outage still count
            if seen and g["window_ends"] and g["window_ends"] <= self.now(): self.turn(g)
        self.flush()

    def run(self):
        log.info("serving; engine is %d characters, sha256 %s", self.e.chars, self.e.sha[:12])
        while True:
            try: self.tick()
            except Exception: log.exception("tick failed; state is on disk, continuing")
            time.sleep(self.poll)

def export(store, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    with (out / "positions.jsonl").open("w") as f:
        for r in store.all("SELECT * FROM positions ORDER BY id"): f.write(json.dumps(dict(r)) + "\n")
    wins = []
    for g in store.all("SELECT * FROM games WHERE result=human ORDER BY created"):
        names = [r["name"] for r in store.all("SELECT name, COUNT(*) c FROM votes WHERE root=? GROUP BY author ORDER BY c DESC, MIN(at)", g["root"])]
        wins.append(dict(who=names, moves=(len(g["moves"].split()) + 1) // 2, how=g["reason"], thread=g["root"], date=time.strftime("%Y-%m-%d", time.gmtime(g["created"]))))
    (out / "wins.json").write_text(json.dumps(wins, indent=1))
    print(f"{len(wins)} human wins")

def local():
    e = Engine(1000); b = chess.Board()
    while not b.is_game_over():
        print(b, "\n"); m, why = moves.parse(input("your move: "), b)
        if not m: print("?", why); continue
        b.push(m)
        if b.is_game_over(): break
        r = e.play(b.fen()); print("engine:", r)
        if chess.Move.from_uci(r["move"]) not in b.legal_moves: print("illegal move, you win"); return
        b.push_uci(r["move"])
    print(b, b.result())

def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("cmd", choices=["start", "run", "export", "local"]); a.add_argument("arg", nargs="?")
    a.add_argument("--db", default="bot.db"); a.add_argument("--window", type=int, default=300, help="seconds the vote stays open after the first legal move")
    a.add_argument("--poll", type=int, default=60); a.add_argument("--think", type=int, default=2000, help="engine milliseconds per move")
    z = a.parse_args(); logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if z.cmd == "local": return local()
    s = Store(z.db)
    if z.cmd == "export": return export(s, z.arg or "site/data")
    from .x_api import XClient
    bot = Bot(s, XClient(), Engine(z.think), z.window, z.poll)
    if z.cmd == "start": bot.start(re.search(r"(\d+)\D*$", z.arg)[1]); print("queued; `run` will post it")
    else: bot.run()

if __name__ == "__main__": main()
