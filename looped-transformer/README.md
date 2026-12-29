# Loopfish: a chess transformer nobody trained

This is a looped transformer that plays legal chess by running alpha-beta search. Every weight was written by hand as a formula. There is no training, no gradient and no data.

Open [web/play.html](web/play.html) to play it. It is one file and needs no install.

## Results

**It does exactly what the reference program does.** The network and the reference chose the same move, with the same score, every time:

| Network | Moves ahead | Positions | Disagreements |
|---|---|---|---|
| R5 Loopfish (the one you play) | 1, plus captures | 1,050,000 | 0 |
| R5 Loopfish | 2, plus captures | 100,000 | 0 |
| R4 full chess | 2 | 1,050,000 | 0 |
| R3 no pawns | 2 | 179,087 | 0 |

The million-position set holds 1,003,959 distinct positions. In 11,456 of the 1,050,000 the game is already over. There the check only asks that the network plays no move. Its score is not compared, and it can differ: the network reports the same score for checkmate and stalemate when it is handed a finished game. Inside a search it tells them apart. The page plays 2 moves ahead, or 3 when few pieces are left. Depth 3 has not had a large check.

**Size.** The first count is weights that are not zero.

| Network | Not zero | Total | Heads | Neurons |
|---|---|---|---|---|
| R1 king and queen vs king | 1,160 | 56,381 | 13 | 221 |
| R2 king and rook vs king | 1,023 | 44,005 | 9 | 197 |
| R3 no pawns | 1,236 | 60,265 | 12 | 233 |
| R4 full chess | 1,852 | 123,861 | 12 | 351 |
| R5 Loopfish | 1,990 | 138,264 | 13 | 378 |

**Endgames**, tested on every position with White to move:

| Network | Moves ahead | Legal moves | Best possible moves | Games won |
|---|---|---|---|---|
| R1 king and queen vs king | 1 | 100% | 46.3% | 0.4% |
| R1 king and queen vs king | 2 | 100% | 60.3% | 61.3% |
| R2 king and rook vs king | 1 | 100% | 44.3% | 0.3% |
| R2 king and rook vs king | 2 | 100% | 68.3% | 43.8% |

**Strength.** Loopfish looking 2 moves ahead scored 51 wins, 20 draws and 129 losses against Stockfish 18 limited to 1320, both at roughly 0.1 seconds a move. That is 143 points below it (95% range 96 to 195), or about 1177 on Stockfish's scale. Looking 3 moves ahead beat 2 by 186 points in 100 games. An earlier R5 beat R4 by 424 points in 100 games.

All the checks are in [results.csv](results.csv), and the matches are in [../bench/results](../bench/results).

## How it is checked

The network is not judged by how well it plays but by whether it does what an ordinary program does. [ref/search.py](ref/search.py) is that program: plain Python, with its move generator verified by perft (start position depth 3 = 8,902; Kiwipete depth 3 = 97,862). The network must return the same move and the same score on every position where there is a move to play. Any disagreement would be a bug in the weights and is logged with its FEN.

Test positions are 60% from real games (Lichess, January 2013, public domain), 20% from random games and 20% random legal placements.

## How it works

One pass through the network is one step of the search. The program counter, the board, the search stack and all registers live in the residual stream. [ARCHITECTURE.md](ARCHITECTURE.md) has the layout and the purpose of every head and block. [weights/derivation.md](weights/derivation.md) lists every neuron as a formula.

## The picture is the engine

[weights/R5_loopfish.png](weights/R5_loopfish.png) holds the whole network, one pixel per weight, and decodes to exactly the same numbers. To play from the picture alone:

```
python weights/play_png.py weights/R5_loopfish.png "<fen>" 1
```

## Things to know

- **Attention is softmax at zero temperature.** Each head attends only to its best match. That makes the arithmetic exact. The R4 weights gave the same moves with ordinary softmax at inverse temperature 50 on all 60 positions we tried, looking 1 move ahead. R5 was not tested this way.
- **The big runs use compiled weights.** [verify/compile.py](verify/compile.py) turns a weight file into C without knowing any chess. [verify/check_dense.py](verify/check_dense.py) compares it with the plain matrix version, all values, after every loop.
- **The endgame networks (R1, R2) use one extra scoring rule:** push the bare king to the edge and bring the kings together. Its weights are +1 and −1 and were not tuned.
- **Rung order.** The full-chess check finished before the endgame checks. Nothing in the ladder depended on it, but it is not the order we set out to follow.

## Prior work

- [Tracr](https://arxiv.org/abs/2301.05062) (DeepMind, 2023) compiles RASP programs into transformer weights.
- [LoopedWSP](https://huggingface.co/ahmedheakl/LoopedWSP) is a looped transformer with 19,936 hand-set weights that solves mazes.
- [tiny-chess-networks](https://github.com/AkritW/tiny-chess-networks) are small *trained* chess networks. Its authors report 1,440 Elo for a network with 16,498 non-zero weights.

We could not find a source for the K+Q vs K result (38,898,084 parameters, 9.13% of games won) that this project was first compared with, so we make no comparison with it.

## Rebuild and check everything

```
python weights/build.py                      # write the weights
python weights/png.py encode                 # write the pictures
python tools/check_no_training.py            # no training code; weights are reproducible
python tools/smoke.py 1 R5_loopfish          # plain matrix version against the reference
python verify/compile.py                     # needs gcc
python verify/make_positions.py $(seq 0 104)
python verify/equivalence.py R5_loopfish 1
python tools/make_results.py                 # results.csv
```
