"""Play engine matches and report Elo. An illegal move or a crash loses the game.

  python bench/match.py --a ./engine/engine --b ./other --ms 100 --games 200
  python bench/match.py --a ./engine/engine --b xboard:./toledo_nanochess_wb --ms 1000
  python bench/match.py --a ./engine/engine --b "sf:1320:./stockfish" --ms 100
"""
import argparse, json, math, queue, random, subprocess, threading, time
from pathlib import Path
import chess, chess.pgn

HERE = Path(__file__).parent

class UCI:
    def __init__(self, spec):
        opts, path = [], spec
        if spec.startswith("sf:"):
            _, elo, path = spec.split(":", 2)
            opts = ["setoption name UCI_LimitStrength value true", f"setoption name UCI_Elo value {elo}"]
        self.p = subprocess.Popen([str(Path(path).resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        for o in ["uci", *opts, "isready"]: self.send(o)
        self.wait("readyok"); self.used = self.moves = self.depth = 0
    def send(self, s): self.p.stdin.write(s + "\n"); self.p.stdin.flush()
    def wait(self, word):
        d = 0
        while True:
            l = self.p.stdout.readline()
            if not l: raise RuntimeError("engine died")
            if l.startswith("info depth"): d = int(l.split()[2])
            if l.startswith(word): return l.strip(), d
    def new(self, board): pass
    def play(self, board, ms):
        start = board.root().fen(); mv = " ".join(m.uci() for m in board.move_stack)
        self.send(f"position fen {start}" + (f" moves {mv}" if mv else ""))
        t = time.perf_counter(); self.send(f"go movetime {ms}")
        l, d = self.wait("bestmove"); self.used += time.perf_counter() - t; self.moves += 1; self.depth += d
        return l.split()[1]
    def close(self): self.p.kill()

class XBoard:
    """Toledo Nanochess. It has no setboard, so openings are replayed from move one."""
    def __init__(self, path):
        self.path = path; self.p = None; self.used = self.moves = self.depth = 0
    def send(self, s): self.p.stdin.write(s + "\n"); self.p.stdin.flush()
    def new(self, board):
        self.close()
        self.p = subprocess.Popen([str(Path(self.path).resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.send("xboard"); self.send("new"); self.send("level 1 1 0"); self.send("force"); self.sent = 0
    def play(self, board, ms):
        # its rule: start another iteration while elapsed*10 < budget, budget = time/2 at 1 move left
        for m in board.move_stack[self.sent:]: self.send(m.uci())
        self.sent = len(board.move_stack) + 1
        self.send(f"time {ms // 5}"); t = time.perf_counter(); self.send("go")
        while True:
            l = self.p.stdout.readline()
            if not l: raise RuntimeError("engine died")
            if l.startswith("move"): break
        self.used += time.perf_counter() - t; self.moves += 1; self.send("force")
        return l.split()[1]
    def close(self):
        if self.p: self.p.kill()

def make(spec): return XBoard(spec[7:]) if spec.startswith("xboard:") else UCI(spec)

def game(w, b, opening, ms):
    board = chess.Board()
    for m in opening.split(): board.push_uci(m)
    w.new(board); b.new(board)
    while True:
        o = board.outcome(claim_draw=False)
        if o: return board, o.result(), o.termination.name.lower()
        if board.is_repetition(3) or board.halfmove_clock >= 100: return board, "1/2-1/2", "repetition/50"
        if board.ply() > 400: return board, "1/2-1/2", "length"
        e, ms_ = (w, ms[0]) if board.turn else (b, ms[1])
        try:
            u = e.play(board, ms_)
            if u == "0000": raise ValueError(f"nomove in {board.fen()}")
            if len(u) not in (4, 5): raise ValueError(f"garbled {u} in {board.fen()}")
            m = chess.Move.from_uci(u)
            if m not in board.legal_moves: raise ValueError(f"illegal {m} in {board.fen()}")
        except Exception as x:
            return board, "0-1" if board.turn else "1-0", str(x)
        board.push(m)

def elo(s): return -400 * math.log10(1 / min(max(s, 1e-3), .999) - 1)

def main():
    a = argparse.ArgumentParser(); a.add_argument("--a", required=True); a.add_argument("--b", required=True)
    a.add_argument("--ms", type=int, default=100); a.add_argument("--msb", type=int)
    a.add_argument("--games", type=int, default=200); a.add_argument("--jobs", type=int, default=6)
    a.add_argument("--seed", type=int, default=1); a.add_argument("--pgn"); a.add_argument("--json"); a.add_argument("--name", default="")
    z = a.parse_args()
    ops = (HERE / "openings.txt").read_text().split("\n"); ops = [o for o in ops if o]
    random.Random(z.seed).shuffle(ops)
    q = queue.Queue()
    for g in range(z.games): q.put((ops[g // 2 % len(ops)], g % 2))
    lock, scores, notes, use, pgns = threading.Lock(), [], {}, [0] * 6, []
    def run():
        A, B = make(z.a), make(z.b)
        while True:
            try: op, flip = q.get_nowait()
            except queue.Empty: break
            t = (z.ms, z.msb or z.ms)
            bd, r, why = game(B, A, op, t[::-1]) if flip else game(A, B, op, t)
            pt = {"1-0": 1, "0-1": 0}.get(r, .5); pt = 1 - pt if flip else pt
            with lock:
                scores.append(pt); key = why.split(" in ")[0].split()[0]; notes[key] = notes.get(key, 0) + 1
                if " " in why: print("  ", "A" if bd.turn != bool(flip) else "B", why)
                if z.pgn:
                    pg = chess.pgn.Game.from_board(bd); pg.headers.update(White="B" if flip else "A", Black="A" if flip else "B", Result=r, Termination=why); pgns.append(str(pg))
            if "died" in why: A.close(); B.close(); A, B = make(z.a), make(z.b)
        with lock:
            for k, e in ((0, A), (3, B)): use[k] += e.used; use[k + 1] += e.moves; use[k + 2] += e.depth
        A.close(); B.close()
    ts = [threading.Thread(target=run) for _ in range(z.jobs)]
    [t.start() for t in ts]; [t.join() for t in ts]
    n = len(scores); s = sum(scores) / n; sd = math.sqrt(sum((x - s) ** 2 for x in scores) / n / n) or .5 / n
    out = dict(name=z.name, games=n, w=scores.count(1), d=scores.count(.5), l=scores.count(0), score=round(s, 4),
               elo=round(elo(s)), lo=round(elo(s - 1.96 * sd)), hi=round(elo(s + 1.96 * sd)),
               ms_a=round(1000 * use[0] / max(use[1], 1)), ms_b=round(1000 * use[3] / max(use[4], 1)),
               depth_a=round(use[2] / max(use[1], 1), 1), depth_b=round(use[5] / max(use[4], 1), 1), ends=notes)
    print(json.dumps(out))
    if z.pgn: Path(z.pgn).write_text("\n\n".join(pgns))
    if z.json: Path(z.json).write_text(json.dumps(out, indent=1))
main()
