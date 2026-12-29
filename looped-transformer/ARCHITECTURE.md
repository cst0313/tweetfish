# Architecture

A looped transformer. One set of 14 blocks is applied again and again to the same 64 tokens; each pass is one step of an alpha-beta search. Nothing is learned: [weights/build.py](weights/build.py) writes every weight, and [weights/derivation.md](weights/derivation.md) lists all of them as formulas.

## Tokens

The 64 squares (a1 = 0 ... h8 = 63) are the only tokens. Two choices keep the network small:

- **Search registers are replicated on every token.** All tokens run the same control logic and always agree, so no broadcast head is needed.
- **Token n also stores stack frame n.** A push writes the registers into the token whose index equals the current ply; a pop reads them back with one attention head. Search depth therefore costs no weights. The stack is bounded at 63 frames, and frame 63 must stay empty.

## The loop

The program counter is one-hot. One iteration does exactly one of these:

| phase | what the iteration does | next |
|---|---|---|
| `SEL` | pick the next own piece below the from-cursor | `NXT`, or `END` if none is left |
| `NXT` | unmake the previous move, compare its score with alpha, then pick the next target | `TRY`, `SEL` if none is left, `END` on a cutoff |
| `TRY` | make the move, look for attackers of the own king, add up material | `NXT` with a score or a rejection, `C1` for castling, or push and `SEL` |
| `C1`, `C2` | castling only: test the crossed square, then the square the king left | as `TRY` |
| `END` | return minus alpha, or a mate or stalemate score, and pop | `NXT` in the parent, or `HLT` at the root |
| `HLT` | stop; `best` holds the move | |

Move generation and check detection share one circuit. A *focus* square is chosen (the moving piece, or the king), eight heads find the nearest piece on each ray from it, and the same masks then mean "squares this piece can reach" or "enemy pieces that can reach this king".

## Five networks from one builder

R1 to R4 are the ladder: K+Q vs K, K+R vs K, pawnless positions, full chess. They count material and search to a fixed depth. **R5, Loopfish**, is R4 plus four additions, and the tables below describe it:

- **Captures past the horizon.** Nodes at or beyond the search depth may decline to capture (alpha is raised to the standing score) and otherwise look only at captures, for up to four more plies.
- **Captures first.** The register `qz` makes every full node run through its pieces twice: captures, then quiet moves.
- **Placement.** Minor pieces and pawns are worth more near the centre, pawns more as they advance, and a king more in a corner.
- **Queens on or off.** One head asks whether any queen is left. When none is, the king is worth more in the centre instead.

[ref/search.py](ref/search.py) defines both searches (`negamax` and `loopfish`) in ordinary Python. The networks must agree with it move for move.

## Attention

Every head has a constant query and a one-dimensional key, and attends uniformly to its top-scoring tokens. That is softmax at zero temperature. It is exact, which the equivalence claim needs; it is also a real difference from a finite-temperature softmax, so it is stated here rather than in a footnote.

<!-- heads -->
| block | head | score of a key token | copies into every token |
|---|---|---|---|
| 2 | pop: read the saved registers from frame token `ply` (token 63, always empty, when not popping) | `64*lk + 8*r + f` | all registers |
| 6 | queens: is there a queen of either colour on the board | `Q` | `hq` |
| 7 | focus: read file, rank and piece type of the focus square (h8 when there is none) | `64*iX + 8*r + f` | `mB`, `mK`, `mN`, `mP`, `mQ`, `mR`, `xf`, `xr` |
| 7 | material: uniform attention, mean of v times 64 = total | `0` | `ev` |
| 9 | ray n: 8 - distance of the nearest piece from the focus, 0 if the ray is empty | `s_n` | `b_n` |
| 9 | ray s: 8 - distance of the nearest piece from the focus, 0 if the ray is empty | `s_s` | `b_s` |
| 9 | ray e: 8 - distance of the nearest piece from the focus, 0 if the ray is empty | `s_e` | `b_e` |
| 9 | ray w: 8 - distance of the nearest piece from the focus, 0 if the ray is empty | `s_w` | `b_w` |
| 9 | ray ne: 8 - distance of the nearest piece from the focus, 0 if the ray is empty | `s_ne` | `b_ne` |
| 9 | ray sw: 8 - distance of the nearest piece from the focus, 0 if the ray is empty | `s_sw` | `b_sw` |
| 9 | ray se: 8 - distance of the nearest piece from the focus, 0 if the ray is empty | `s_se` | `b_se` |
| 9 | ray nw: 8 - distance of the nearest piece from the focus, 0 if the ray is empty | `s_nw` | `b_nw` |
| 13 | pick: highest eligible square; read its index, piece, and offset from the focus | `64*el + 8*r + f` | `fd`, `pc`, `pe`, `pi`, `pk`, `pq` |
<!-- /heads -->

## Blocks

Each block is attention, then an MLP with ReLU, each added to the residual stream. There is no layer norm. Heads sit in blocks 2, 6, 7, 9 and 13; the other nine blocks are MLP only, and blocks 2 and 9 are attention only.

<!-- blocks -->
| block | attention heads | neurons | purpose of the MLP |
|---|--:|--:|---|
| 1 | 0 | 3 | find the stack frame to restore |
| 2 | 1 | 0 | read that frame into the registers |
| 3 | 0 | 33 | mark the squares of the current move; compare score with alpha |
| 4 | 0 | 31 | make or unmake the move on the board; raise alpha and record the best move |
| 5 | 0 | 27 | decode piece codes; compute cutoff, leaf and cursor flags |
| 6 | 1 | 23 | choose the focus square; price every piece |
| 7 | 2 | 8 | read the focus; add up material; offsets from the focus |
| 8 | 0 | 21 | find occupied squares on each ray; decide which piece type each token acts as |
| 9 | 8 | 0 | nearest blocker on each ray (8 heads) |
| 10 | 0 | 24 | mark squares with a clear line to the focus |
| 11 | 0 | 37 | legality masks: pseudo-legal targets, attackers or movable pieces |
| 12 | 0 | 4 | drop candidates the cursor has passed |
| 13 | 1 | 63 | pick the highest remaining candidate; turn the outcome into one event |
| 14 | 0 | 104 | apply the event: registers, stack push/pop, side to move, program counter |
<!-- /blocks -->

## Residual stream

Groups: `const` position embedding, `board` pieces, `pc` program counter, `op` one-shot flags for the next iteration, `reg` registers saved per ply, `global` registers that are not saved, `frame` the stack slot held by this token, `scratch` zero at the start and end of every iteration.

Scores are stored as score + 30000 so that every register is non-negative and one neuron can gate it.

<!-- dims -->
| dim | name | group | meaning |
|--:|---|---|---|
| 0 | `one` | const | always 1; the query of every head |
| 1 | `f` | const | file 0..7 |
| 2 | `r` | const | rank 0..7 |
| 3 | `t` | board | piece code on this square, 0 = empty, 1..6 = P N B R Q K |
| 4 | `own` | board | piece belongs to the side to move |
| 5 | `opp` | board | piece belongs to the other side |
| 6 | `SEL` | pc | program counter: choose the next piece |
| 7 | `NXT` | pc | unmake if needed, then choose its next target |
| 8 | `TRY` | pc | make the move, test own king, evaluate |
| 9 | `C1` | pc | castling: test the square the king crossed |
| 10 | `C2` | pc | castling: test the square the king left |
| 11 | `END` | pc | node exhausted or cut off: return |
| 12 | `HLT` | pc | search finished, best move is final |
| 13 | `um` | op | NXT must unmake first |
| 14 | `sv` | op | register s holds a score to compare |
| 15 | `pop` | op | a frame is being restored |
| 16 | `F` | reg | from-square cursor, 64 = before the first |
| 17 | `T` | reg | to-square cursor |
| 18 | `mv` | reg | code of the moving piece |
| 19 | `cap` | reg | code of the captured piece |
| 20 | `a` | reg | alpha + 30000 |
| 21 | `b` | reg | beta + 30000 |
| 22 | `best` | reg | best move so far: 4096*promo + 64*from + to |
| 23 | `pp` | reg | promotion: code - 1 of the piece now being tried, else 0 |
| 24 | `epc` | reg | move is an en-passant capture |
| 25 | `ep` | reg | en-passant square, 64 = none |
| 26 | `ck` | reg | move castles king-side |
| 27 | `cq` | reg | move castles queen-side |
| 28 | `rk` | reg | side to move may castle king-side |
| 29 | `rq` | reg | ... queen-side |
| 30 | `ok` | reg | opponent may castle king-side |
| 31 | `oq` | reg | ... queen-side |
| 32 | `qz` | reg | 0 = trying captures, 1 = trying quiet moves |
| 33 | `any` | global | a legal move has been found at this node |
| 34 | `s` | global | score + 30000 to compare with alpha |
| 35 | `ply` | global | current stack depth |
| 36 | `dep` | global | search depth (input) |
| 37 | `wh` | global | white is to move |
| 38 | `fr_F` | frame | saved F |
| 39 | `fr_T` | frame | saved T |
| 40 | `fr_mv` | frame | saved mv |
| 41 | `fr_cap` | frame | saved cap |
| 42 | `fr_a` | frame | saved a |
| 43 | `fr_b` | frame | saved b |
| 44 | `fr_best` | frame | saved best |
| 45 | `fr_pp` | frame | saved pp |
| 46 | `fr_epc` | frame | saved epc |
| 47 | `fr_ep` | frame | saved ep |
| 48 | `fr_ck` | frame | saved ck |
| 49 | `fr_cq` | frame | saved cq |
| 50 | `fr_rk` | frame | saved rk |
| 51 | `fr_rq` | frame | saved rq |
| 52 | `fr_ok` | frame | saved ok |
| 53 | `fr_oq` | frame | saved oq |
| 54 | `fr_qz` | frame | saved qz |
| 55 | `lk` | scratch | this token is the frame being restored |
| 56 | `iF` | scratch | this square is the from square |
| 57 | `iT` | scratch | this square is the to square |
| 58 | `gt` | scratch | pending score beats alpha |
| 59 | `Tm` | scratch | square = T-1 |
| 60 | `Tp` | scratch | square = T+1 |
| 61 | `Tmm` | scratch | square = T-2 |
| 62 | `iE` | scratch | pawn removed by en passant |
| 63 | `P` | scratch | piece here is a P |
| 64 | `N` | scratch | piece here is a N |
| 65 | `B` | scratch | piece here is a B |
| 66 | `R` | scratch | piece here is a R |
| 67 | `Q` | scratch | piece here is a Q |
| 68 | `K` | scratch | piece here is a K |
| 69 | `past` | scratch | at or beyond the active cursor (> 0) |
| 70 | `cut` | scratch | alpha >= beta |
| 71 | `cen` | scratch | |2f-7| + |2r-7| |
| 72 | `iP` | scratch | en-passant target square |
| 73 | `more` | scratch | another promotion piece remains |
| 74 | `leaf` | scratch | moves from this ply end the search |
| 75 | `root` | scratch | ply is 0 |
| 76 | `nq` | scratch | all moves are searched at this node |
| 77 | `qc` | scratch | children search captures only |
| 78 | `iX` | scratch | focus square |
| 79 | `v` | scratch | signed worth of this square |
| 80 | `hq` | scratch | a queen is on the board |
| 81 | `xf` | scratch | focus file |
| 82 | `xr` | scratch | focus rank |
| 83 | `ev` | scratch | material balance |
| 84 | `mP` | scratch | focus piece is a P |
| 85 | `mN` | scratch | focus piece is a N |
| 86 | `mB` | scratch | focus piece is a B |
| 87 | `mR` | scratch | focus piece is a R |
| 88 | `mQ` | scratch | focus piece is a Q |
| 89 | `mK` | scratch | focus piece is a K |
| 90 | `fp` | scratch | max(0, file - focus file) |
| 91 | `fn` | scratch | max(0, focus file - file) |
| 92 | `rp` | scratch | max(0, rank - focus rank) |
| 93 | `rn` | scratch | max(0, focus rank - rank) |
| 94 | `dp` | scratch | positive part of file offset - rank offset |
| 95 | `dn` | scratch | negative part of the same |
| 96 | `ap` | scratch | positive part of file offset + rank offset |
| 97 | `an` | scratch | negative part of the same |
| 98 | `s_n` | scratch | 8 - distance if a piece stands here on ray n |
| 99 | `s_s` | scratch | 8 - distance if a piece stands here on ray s |
| 100 | `s_e` | scratch | 8 - distance if a piece stands here on ray e |
| 101 | `s_w` | scratch | 8 - distance if a piece stands here on ray w |
| 102 | `s_ne` | scratch | 8 - distance if a piece stands here on ray ne |
| 103 | `s_sw` | scratch | 8 - distance if a piece stands here on ray sw |
| 104 | `s_se` | scratch | 8 - distance if a piece stands here on ray se |
| 105 | `s_nw` | scratch | 8 - distance if a piece stands here on ray nw |
| 106 | `eP` | scratch | this token acts as a P |
| 107 | `eN` | scratch | this token acts as a N |
| 108 | `eB` | scratch | this token acts as a B |
| 109 | `eR` | scratch | this token acts as a R |
| 110 | `eQ` | scratch | this token acts as a Q |
| 111 | `eK` | scratch | this token acts as a K |
| 112 | `gP` | scratch | focus piece is a pawn choosing a target |
| 113 | `gK` | scratch | focus piece is a king choosing a target |
| 114 | `b_n` | scratch | 8 - distance of the nearest piece on ray n |
| 115 | `b_s` | scratch | 8 - distance of the nearest piece on ray s |
| 116 | `b_e` | scratch | 8 - distance of the nearest piece on ray e |
| 117 | `b_w` | scratch | 8 - distance of the nearest piece on ray w |
| 118 | `b_ne` | scratch | 8 - distance of the nearest piece on ray ne |
| 119 | `b_sw` | scratch | 8 - distance of the nearest piece on ray sw |
| 120 | `b_se` | scratch | 8 - distance of the nearest piece on ray se |
| 121 | `b_nw` | scratch | 8 - distance of the nearest piece on ray nw |
| 122 | `o_n` | scratch | on ray n with nothing in between |
| 123 | `o_s` | scratch | on ray s with nothing in between |
| 124 | `o_e` | scratch | on ray e with nothing in between |
| 125 | `o_w` | scratch | on ray w with nothing in between |
| 126 | `o_ne` | scratch | on ray ne with nothing in between |
| 127 | `o_sw` | scratch | on ray sw with nothing in between |
| 128 | `o_se` | scratch | on ray se with nothing in between |
| 129 | `o_nw` | scratch | on ray nw with nothing in between |
| 130 | `c` | scratch | candidate strength (> 0 = candidate) |
| 131 | `el` | scratch | eligible candidate |
| 132 | `fd` | scratch | something was picked |
| 133 | `pi` | scratch | picked square |
| 134 | `pc` | scratch | piece code on the picked square |
| 135 | `gE` | scratch | this token is frame `ply` |
| 136 | `pe` | scratch | picked square is the en-passant target |
| 137 | `pk` | scratch | picked square's file offset to the right |
| 138 | `pq` | scratch | ... to the left |
| 139 | `e1` | scratch | SEL: piece found |
| 140 | `e2` | scratch | SEL: no piece left |
| 141 | `e3` | scratch | NXT: cutoff |
| 142 | `e5` | scratch | NXT: target found |
| 143 | `e6` | scratch | NXT: no target left |
| 144 | `e7` | scratch | test failed: king attacked |
| 145 | `aL` | scratch | move accepted at a leaf |
| 146 | `aN` | scratch | move accepted at an inner node: push |
| 147 | `xP` | scratch | node finished: pop |
| 148 | `xH` | scratch | root finished: halt |
| 149 | `e4` | scratch | NXT: next promotion piece |
| 150 | `e8` | scratch | castling: go to C1 |
| 151 | `e9` | scratch | castling: go to C2 |
| 152 | `e0` | scratch | switch from captures to quiet moves |
| 153 | `dbl` | scratch | move is a double pawn push |
| 154 | `hTk` | scratch | T is the opponent's king-side corner |
| 155 | `hTq` | scratch | ... queen-side corner |
| 156 | `hFk` | scratch | F is our king-side corner |
| 157 | `hFq` | scratch | ... queen-side corner |
| 158 | `mk` | scratch | mover is a king |
<!-- /dims -->
