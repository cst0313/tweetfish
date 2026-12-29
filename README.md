# Tweetfish and Loopfish

Two small chess engines built the unusual way round.

- **Tweetfish** is an alpha-beta search in 273 characters of C, so it fits in a post on X.
- **Loopfish** is a transformer that runs alpha-beta search. Every weight was written by hand; nothing was trained. It has its own [README](looped-transformer/README.md).

## Play

```
python -m venv .venv
.venv/Scripts/python -m pip install -r bot/requirements.txt
.venv/Scripts/python tools/play.py
```

On Linux and macOS use `.venv/bin/python`. You also need `gcc`; the engine is compiled on first use.

- Tweetfish: http://localhost:8280
- Loopfish: https://cst0313.github.io/tweetfish/loopfish/ with nothing to install, http://localhost:8280/transformer, or open [looped-transformer/web/play.html](looped-transformer/web/play.html) directly

The server listens only on your own machine.

## Tweetfish

The whole engine is [engine/engine.c](engine/engine.c). It has alpha-beta, a capture search past the horizon, material values and a mild pull towards active squares. Each piece is one number that says how it moves, whether it slides, whether it is a pawn and what it is worth.

What the 273 characters leave out:

- The seven piece numbers. They arrive with the board, from the host.
- The host, [engine/host.c](engine/host.c). It reads the position, marks pawns that can still move two squares, deepens the search one move at a time, stops it on time and prints the move. It never corrects a move.

Build it alone with `gcc -std=gnu89 -w -O3 -march=native -fwrapv engine/host.c -o engine/engine`. It speaks UCI.

### Strength

Half a second a move, one thread, short random openings. Ranges are 95% intervals.

| Opponent | Games | Won | Drawn | Lost | Elo difference |
|---|---|---|---|---|---|
| Stockfish 18 limited to 1320 | 200 | 79 | 38 | 83 | −7 (−51 to +37) |
| Toledo Nanochess (used 0.2 s a move, not 0.5) | 200 | 11 | 116 | 73 | −111 (−143 to −82) |
| Tweetfish's own first version, 279 characters | 200 | 62 | 101 | 37 | +44 (+10 to +78) |

That gives two ratings, and they do not agree:

- **1313** on Stockfish's scale.
- **906** if Nanochess is taken at its CCRL Blitz rating of 1017.

In the same setup Nanochess beat Stockfish 1320 by 249 points (140 games, 0.2 s against 0.5 s), which would put Nanochess near 1569 on Stockfish's scale. So the scales are hundreds of points apart here. Nanochess is the stronger engine on every measure, even with less time. Its clock setting jumps from about 0.26 to 1.4 seconds a move, so exactly equal time was not possible.

| | Characters | Elo per character, Stockfish scale | Elo per character, CCRL scale |
|---|---|---|---|
| Tweetfish | 273 | 4.8 | 3.3 |
| Toledo Nanochess | 1,257 non-blank | 1.2 | 0.8 |

This flatters Tweetfish: Nanochess's count is the whole program, with board, input and display.

Totals are in [bench/results](bench/results); the game records stay on the machine that played them. Rerun with [bench/match.py](bench/match.py). Toledo's source is all rights reserved and is not included.

### Rules it does not know

It never castles or captures en passant, does not value promotion ahead of time, takes stalemate for a win, and forgets earlier positions. If its only legal move is one it cannot see, it plays an illegal move. `python tools/check_report.py` tells a known gap from a new bug.

## Reply bot for X

The bot plays people who reply to one of its own posts. **It has been tested only against a fake server, never the real X.**

1. Try it offline: `python -m bot.bot local`
2. Set `X_API_KEY`, `X_API_SECRET`, `X_ACCESS_TOKEN` and `X_ACCESS_SECRET` in the environment. Keep them out of the repo.
3. Post something from the bot account, then `python -m bot.bot start <post url>`
4. `python -m bot.bot run`

X charges for API use, so check the current prices first. Since February 2026 a program may only reply to people who mentioned or quoted it, which is why the bot stays in its own threads.

## Challenge page

[site/index.html](site/index.html) is static. Its report and submission links point to `REPO`, set near the bottom, and open a GitHub issue. It is live at https://cst0313.github.io/tweetfish/, and every push to `main` updates it.

`tools/check_golf.py` compiles and runs C sent in by strangers. Read an entry before running it.

## Credits

The chess piece drawings are by [Colin M.L. Burnett](https://commons.wikimedia.org/wiki/Category:SVG_chess_pieces), used under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). They come with python-chess. Keep the credit on any page or picture that shows them.

## Licence

The code is under the [MIT licence](LICENSE). The piece drawings are not: they stay under CC BY-SA 3.0, including the copies inside `looped-transformer/web/play.html`.

## Tests

```
.venv/Scripts/python -m pip install pytest
.venv/Scripts/python -m pytest -q tests
```
