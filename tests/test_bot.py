import json, sys
from pathlib import Path
import chess, pytest
sys.path.insert(0, str(Path(__file__).parent.parent))
from bot import moves, render
from bot.bot import Bot, export
from bot.engine import Engine, SOURCE
from bot.store import Store
from bot.x_api import RateLimited, Rejected, Transient, XClient

@pytest.mark.parametrize("text,want", [
    ("e4", "e2e4"), ("@bot e4!", "e2e4"), ("Nf3 is best", "g1f3"), ("I'd say e2e4", "e2e4"), ("e2-e4", "e2e4"), ("e2 to e4", "e2e4"), ("1. d4", "d2d4"), ("E2E4", "e2e4"), ("**Nc3**", "b1c3"),
    ("nice project!", None), ("e5", None), ("e4 or d4?", None), ("Ke2", None), ("https://t.co/e2e4 cool", None)])
def test_parse(text, want):
    m, why = moves.parse(text, chess.Board()); assert (m.uci() if m else None) == want and bool(why) == (want is None)

@pytest.mark.parametrize("fen,text,want", [
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "O-O", "e1g1"), ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "0-0-0", "e1c1"),
    ("8/P6k/8/8/8/8/8/K7 w - - 0 1", "a8", "a7a8q"), ("8/P6k/8/8/8/8/8/K7 w - - 0 1", "a8=N", "a7a8n"), ("8/P6k/8/8/8/8/8/K7 w - - 0 1", "a7a8", "a7a8q"), ("8/P6k/8/8/8/8/8/K7 w - - 0 1", "a8R+", "a7a8r"),
    ("7k/8/8/8/8/2N5/8/K5N1 w - - 0 1", "Ne2", None), ("7k/8/8/8/8/2N5/8/K5N1 w - - 0 1", "Nce2", "c3e2")])
def test_parse_special(fen, text, want):
    m, _ = moves.parse(text, chess.Board(fen)); assert (m.uci() if m else None) == want

def test_png(): assert render.png(chess.Board())[:8] == b"\x89PNG\r\n\x1a\n"

class FakeX:
    def __init__(self): self.n, self.posts, self.inbox, self.fail, self.keys = 1000, [], [], [], {}
    def id(self): self.n += 1; return str(self.n)
    def _maybe(self):
        if self.fail: raise self.fail.pop(0)
    def say(self, who, text): self.inbox.append(dict(id=self.id(), author=who, name=who, text=text))
    def me(self): return "bot"
    def replies(self, root, since): self._maybe(); return [r for r in self.inbox if int(r["id"]) > int(since)]
    def upload(self, png): self._maybe(); assert png[:4] == b"\x89PNG"; return self.id()
    def post(self, text, media, reply_to, key):
        self._maybe()
        if key not in self.keys: self.keys[key] = self.id(); self.posts.append((text, reply_to)); self.inbox.append(dict(id=self.keys[key], author="bot", name="bot", text=text))
        return self.keys[key]
class FixedEngine:
    chars, sha, ms = 279, "x", 1
    def __init__(self, *m): self.m = list(m)
    def play(self, fen): return dict(move=self.m.pop(0), depth=1, score=0)

@pytest.fixture
def rig(tmp_path):
    t = [0.0]; x = FakeX()
    def make(engine): return Bot(Store(tmp_path / "t.db"), x, engine, window=100, clock=lambda: t[0])
    return t, x, make

def test_vote_and_reply_with_real_engine(rig):
    t, x, make = rig; b = make(Engine(100)); b.start("1000"); b.tick(); assert len(x.posts) == 1 and x.posts[0][1] == "1000"
    for who, m in (("a", "d4"), ("b", "e4"), ("c", "e2e4"), ("a", "lol"), ("d", "Ke2")): x.say(who, m)
    b.tick(); t[0] = 99; b.tick(); assert len(x.posts) == 1                      # window still open
    t[0] = 101; b.tick(); text, parent = x.posts[1]
    assert "You played e4 (2 of 3 votes)" in text and "I play" in text and parent == b.s.one("SELECT post FROM outbox WHERE id=1")["post"] and len(text) <= 280
    rows = b.s.all("SELECT * FROM positions ORDER BY id"); assert [r["by"] for r in rows] == ["human", "engine"]
    assert rows[1]["source_chars"] == len(SOURCE.read_text()) and rows[1]["fen"].split()[1] == "b" and json.loads(rows[0]["votes"]) == {"d2d4": 1, "e2e4": 2}

def test_changed_vote_and_tie(rig):
    t, x, make = rig; b = make(FixedEngine("e7e5")); b.start("1000"); b.tick()
    x.say("a", "d4"); x.say("b", "e4"); x.say("a", "Nf3"); b.tick(); t[0] = 101; b.tick()
    assert "You played e4 (1 of 2" in x.posts[1][0]                                # a's vote moved to a later post, so b's is first

def test_no_move_lost_to_limits_or_outages(rig):
    t, x, make = rig; b = make(FixedEngine("e7e5", "b8c6")); b.start("1000"); b.tick(); x.say("a", "e4"); b.tick(); t[0] = 101
    x.fail = [Transient("read down")]; b.tick(); assert len(x.posts) == 1             # no turn on a failed read
    x.say("b", "d4"); x.say("c", "d4")
    real = x.post; hits = [0]
    def limited(*a):
        hits[0] += 1
        if hits[0] == 1: raise RateLimited(5000)
        if hits[0] == 2: raise Transient("timeout")
        return real(*a)
    x.post = limited; b.tick(); assert len(x.posts) == 1 and "d4" in b.s.one("SELECT text FROM outbox WHERE post IS NULL")["text"]
    b = make(FixedEngine("b8c6")); t[0] = 4000; b.tick(); assert hits[0] == 1          # restart, still waiting
    t[0] = 5001; b.tick(); t[0] = 6000; b.tick(); assert len(x.posts) == 2 and "2 of 3 votes" in x.posts[1][0]
    assert b.s.one("SELECT COUNT(*) c FROM outbox WHERE post IS NULL")["c"] == 0

def test_crash_after_post_does_not_double_post(rig):
    t, x, make = rig; b = make(FixedEngine()); b.start("1000"); b.flush(); b.s.run("UPDATE outbox SET post=NULL, png=x'89504e47'"); b.s.db.commit(); b.flush(); assert len(x.posts) == 1

def test_late_vote_ignored(rig):
    t, x, make = rig; b = make(FixedEngine("e7e5", "b8c6")); b.start("1000"); b.tick(); x.say("a", "e4"); b.tick(); t[0] = 101
    real = x.replies
    def then_late(*a): r = real(*a); x.say("z", "Nf3"); return r                    # typed while the bot was still thinking
    x.replies = then_late; b.tick(); x.replies = real; t[0] = 102; b.tick()
    assert b.s.one("SELECT verdict FROM replies WHERE name='z'")["verdict"] == "late" and not b.s.all("SELECT * FROM votes WHERE ply=2")

def test_illegal_engine_move_is_a_human_win(rig, tmp_path):
    t, x, make = rig; b = make(FixedEngine("e8e4")); b.start("1000"); b.tick(); x.say("ann", "e4"); b.tick(); t[0] = 101; b.tick()
    assert "illegal" in x.posts[1][0] and "You win" in x.posts[1][0]; export(b.s, tmp_path / "out")
    w = json.loads((tmp_path / "out" / "wins.json").read_text()); assert w[0]["who"] == ["ann"] and w[0]["how"] == "illegal move"

def test_one_game_per_thread(rig):
    _, _, make = rig; b = make(FixedEngine()); b.start("1000")
    with pytest.raises(SystemExit): b.start("1000")

def test_oauth_signature():
    """Worked example from X's 'Creating a signature' documentation."""
    import bot.x_api as api
    c = XClient(dict(X_API_KEY="xvz1evFS4wEEPTGEFPHBog", X_API_SECRET="kAcSOqF21Fu85e7zjz7ZN2U4ZRhfV3WpwPAoE3Z7kBw", X_ACCESS_TOKEN="370773112-GmHxMAgYyLbNEtIKZeRNFsMKPR9EyMZeS9weJAEb", X_ACCESS_SECRET="LswwdoUaIvS8ltyTt5jkRh4J50vUPVVHtR2YPi5kE"))
    old = api.time.time, api.secrets.token_hex
    try:
        api.time.time = lambda: 1318622958; api.secrets.token_hex = lambda n: "kYjzVBB8Y0ZFabxSWbWovY3uYSQ2pTgmZeNu2VS4cg"
        h = c._auth("POST", "https://api.x.com/1.1/statuses/update.json", dict(status="Hello Ladies + Gentlemen, a signed OAuth request!", include_entities="true"))
    finally: api.time.time, api.secrets.token_hex = old
    assert 'oauth_signature="Ls93hJiZbQ3akF3HF3x1Bz8%2FzU4%3D"' in h, h
