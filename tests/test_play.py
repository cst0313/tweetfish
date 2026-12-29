import json, sys, threading, urllib.error, urllib.request
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
import play
class Script:
    chars = 279
    def __init__(self, *m): self.m = list(m)
    def play(self, fen): return dict(move=self.m.pop(0), depth=1, score=0)

def games(tmp_path, *m): return play.Games(tmp_path / "p.db", Script(*m))
def test_win_is_counted_and_shareable(tmp_path):
    g = games(tmp_path, "e7e5", "b8c6", "g8f6"); id = g.new(True)["id"]
    for m in ("e2e4", "f1c4", "d1h5"): assert g.move(id, m)["mine"] is False; assert g.reply(id)["mine"]
    with pytest.raises(play.Oops): g.card(id)
    s = g.move(id, "h5f7"); assert (s["result"], s["how"], s["turns"]) == ("win", "checkmate", 4)
    assert g.card(id)[:4] == b"\x89PNG"
def test_illegal_reply_wins(tmp_path):
    g = games(tmp_path, "e8e4"); id = g.new(True)["id"]; g.move(id, "e2e4"); s = g.reply(id); assert (s["result"], s["how"], s["bad"], s["turns"]) == ("win", "illegal move", "e8e4", 1)
def test_loss_as_black_and_no_cheating(tmp_path):
    g = games(tmp_path, "e2e4", "d1h5", "f1c4", "h5f7"); id = g.new(False)["id"]
    with pytest.raises(play.Oops): g.move(id, "e7e5")
    g.reply(id)
    with pytest.raises(play.Oops): g.move(id, "e7e4")
    for m in ("e7e5", "b8c6", "g8f6"): g.move(id, m); s = g.reply(id)
    assert s["result"] == "loss" and s["turns"] == 3
    with pytest.raises(play.Oops): g.card(id)
def test_http_with_the_real_engine(tmp_path):
    s = play.server(0, str(tmp_path / "h.db")); threading.Thread(target=s.serve_forever, daemon=True).start(); u = f"http://127.0.0.1:{s.server_port}"
    def post(p, d): return json.loads(urllib.request.urlopen(urllib.request.Request(u + p, json.dumps(d).encode(), {"Content-Type": "application/json"})).read())
    h = urllib.request.urlopen(u).read().decode(); assert play.html.escape(play.SOURCE.read_text()) in h and "__" not in h.split("const PIECES")[0]
    g = post("/api/new", {"white": True}); post("/api/move", {"id": g["id"], "move": "e2e4"}); r = post("/api/reply", {"id": g["id"]}); assert r["mine"] and r["last"]
    for p, d in (("/api/move", {"id": "nope", "move": "e2e4"}), ("/api/move", {}), ("/api/zzz", {}), ("/api/move", {"id": g["id"], "move": 7})):
        with pytest.raises(urllib.error.HTTPError) as e: post(p, d)
        assert e.value.code == 400
    s.shutdown()
def test_animation_runs_the_real_search():
    import shutil, subprocess
    if not shutil.which("node"): pytest.skip("needs node")
    from bot.engine import Engine
    subprocess.run(["node", str(Path(__file__).parent / "check_animation.js"), str(Engine().exe)], check=True, timeout=60)
