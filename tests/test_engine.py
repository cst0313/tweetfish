"""Run: python -m pytest tests -q      (needs gcc and python-chess)"""
import re, subprocess, sys
from pathlib import Path
import chess, pytest
ROOT = Path(__file__).parent.parent; SRC = (ROOT / "engine" / "engine.c").read_text(); HOST = (ROOT / "engine" / "host.c").read_text()
EXE = ROOT / "engine" / ("engine.exe" if sys.platform == "win32" else "engine")
CODE = {k: int(v) for k, v in re.findall(r"case '(\w)': return (\d+);", HOST)} | {"p2": int(re.search(r"#define PAWN2 (\d+)", HOST)[1])}

@pytest.fixture(scope="session", autouse=True)
def build():
    subprocess.run(["gcc", "-std=gnu89", "-w", "-O3", "-march=native", "-fwrapv", str(ROOT / "engine" / "host.c"), "-o", str(EXE)] + ([] if sys.platform == "win32" else ["-pthread"]), check=True)

def ask(fen, depth=3, moves=""):
    p = subprocess.run([str(EXE)], input=f"position fen {fen} {'moves ' + moves if moves else ''}\ngo depth {depth}\nquit\n", capture_output=True, text=True, timeout=60)
    return p.stdout.split("bestmove ")[1].split()[0]

def test_size(): assert len(SRC) <= 280 and SRC.isascii() and "\n" not in SRC

def test_host_uses_the_real_source():
    assert '#define ENGINE "engine.c"' in HOST and "#include ENGINE" in HOST

def test_magic_numbers():
    """T/(x*x^7) is odd exactly for the steps a piece can make on a 10-wide board"""
    R, B, N = {1, 10}, {9, 11}, {8, 12, 19, 21}
    for p, steps in dict(p=B | {10}, p2=B | {10, 20}, n=N, b=B, r=R, q=R | B, k=R | B).items():
        assert {x for x in range(1, 22) if CODE[p] // (x * x ^ 7) % 2} == steps, p
        assert CODE[p] % 9 % 2 == (p in "brq"), p
        assert (CODE[p] % 3 == 0) == (p[0] == "p") and (p[0] == "p" or CODE[p] % 3 % 2), p
    v = {p: CODE[p] / CODE["p"] for p in "nbrq"}
    assert 3 < v["n"] < v["b"] < 3.6 and 4.8 < v["r"] < 5.2 and 9 < v["q"] < 10

@pytest.mark.parametrize("fen,best", [
    ("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 0 1", "h5f7"),
    ("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "d1d8"),
    ("3r2k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1", "d8d1"),
    ("k7/8/8/3q4/4P3/8/8/K7 w - - 0 1", "e4d5"),
    ("7K/P4k2/8/8/8/8/2b5/8 w - - 0 1", "a7a8q")])
def test_tactics(fen, best): assert ask(fen) == best

def test_host_applies_special_moves():
    assert chess.Move.from_uci(ask(chess.STARTING_FEN, 2, "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 e1g1 f6e4"))
    b = chess.Board(); b.push_uci("e2e4"); b.push_uci("a7a6"); b.push_uci("e4e5"); b.push_uci("d7d5"); b.push_uci("e5d6")
    assert chess.Move.from_uci(ask(chess.STARTING_FEN, 2, "e2e4 a7a6 e4e5 d7d5 e5d6")) in b.legal_moves

@pytest.mark.parametrize("fen", ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 1", "8/8/8/8/8/5k2/8/n4K2 b - - 0 1"])
def test_plays_legal(fen): assert chess.Move.from_uci(ask(fen, 2)) in chess.Board(fen).legal_moves

def test_double_push():
    """b2b4 is the only legal move"""
    assert ask("r1b1k2r/ppp5/2p1p2p/1qb3p1/5np1/K4PP1/PPPP3P/R1BQ2NR w kq - 5 19") == "b2b4"

@pytest.mark.parametrize("fen", ["4k3/8/8/8/8/n7/P7/4K3 w - - 0 1", "4k3/8/8/8/n7/8/P7/4K3 w - - 0 1"])
def test_double_push_never_jumps_or_lands_on_a_piece(fen):
    for d in (1, 2, 3): assert chess.Move.from_uci(ask(fen, d)) in chess.Board(fen).legal_moves

def test_known_gap_en_passant():
    """Documented gap: taking en passant is the only legal move here and the engine cannot see it."""
    fen = "2b1kb1r/p1p3p1/2n5/1r1pP2p/3PK3/2P3qN/PPQ3PR/RNB4n w k d6 0 17"; b = chess.Board(fen)
    assert [m.uci() for m in b.legal_moves] == ["e5d6"] and chess.Move.from_uci(ask(fen)) not in b.legal_moves
