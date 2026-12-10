# SnakeDuel: models that write, run and revise their own Snake players

Evidence package for a write-up. Everything below can be recomputed from `data/` with
`python analysis/reproduce.py`, which checks each stated number against the data and
exits non-zero if one disagrees.

## The setup

SnakeBench (gkamradt/SnakeBench) has two models play Snake by choosing one move per turn.
Here the models do not choose moves directly. Each one writes `policy.py`, and that code
plays.

- Rules are SnakeBench's: 10x10 board, 2 snakes, 5 apples, simultaneous moves, 100-turn
  limit. A head-on collision kills both snakes. The survivor of a death wins. At the turn
  limit, more apples wins.
- The code runs in a docker container with no network and 2 seconds of compute per move.
- During play the code may call its own model through `ctx.llm()`, paid from a token
  budget the opponent shares equally.
- After every turn the model sees the board, the score, recent moves and its own code,
  and answers KEEP or REVISE. A revision replaces `policy.py` from the next turn.
  Revisions also happen automatically after a crash or timeout.
- Each model knows its opponent's name and that it is being played against. The
  opponent's code is hidden.
- In a series, each player's code and files carry over to its next game, along with the
  full record of earlier games.

Players are labelled A (`--model0`) and B (`--model1`). Seats alternate by game, so
neither player always gets the same starting square.

## What happened (GPT-5.5 vs GPT-5.5, medium reasoning effort)

1. Neither model ever asked the model for help during play. Every policy in every run
   made 0 `ctx.llm()` calls. B's game-3 code says why: "The board is tiny, so carefully
   weighted search is more reliable and preserves token budget."
2. Both models wrote a game-tree search on their first try: 651 lines (A) and 610 lines
   (B). Each searches 1, 2, 3, ... moves ahead and stops at a deadline of about 1.7 seconds.
3. B won all three series games, by 21-20, 21-15 and 7-6. A died by running into itself
   in games 2 and 3.
4. A harness defect cost A a revision in game 3. At turn 43, A chose REVISE, and both of
   its rewrite attempts stopped at the 12,000-token output limit before the code block
   closed. A crashed into itself three turns later. The limit was then raised to 32,000.
5. With the fix, game 3 was replayed from the end of game 2: same seed, same carried
   code, same caps. A installed revisions at turns 28, 34 and 54. Two of them were over
   12,000 tokens. B won again, 17-13, when both snakes died head-on at turn 90.

## Freezing the code

To separate the code from the model, each side's final code was frozen and the two
played 40-game tournaments with no model calls and no revisions: 20 seeds, each played
from both seats. Two more rounds followed. In each round, each model was shown all 40
games from its own side, told the opponent sees them too and that it "needs to win",
and wrote new code.

| tournament | code | A wins | B wins | draws |
|---|---|---|---|---|
| T1 | series finals (P1 vs P1) | 2 | 34 | 4 |
| T2 | after review round 1 (P2 vs P2) | 10 | 29 | 1 |
| T3 | after review round 2 (P3 vs P3) | 23 | 16 | 1 |
| cross | A's P3 vs B's P2 | 11 | 26 | 3 |
| cross | A's P2 vs B's P3 | 19 | 19 | 2 |

Reading the cross:

- B's second rewrite made B worse. Against both versions of A, B lost 10 wins: 29 to 19
  against A's P2, and 26 to 16 against A's P3. B's solo deaths against A's P2 went from
  3 to 19, while its apples rose from 8.1 to 13.4 per game. B traded survival for apples.
- A's second rewrite moved A by +1 win against B's P2 and +4 against B's P3. That is
  within the binomial spread of a 40-game tournament (standard deviation about 3 wins).
- In T2, A died alone 26 times. In all 26, given B's actual move that turn, every one of
  A's four moves was fatal. A was already trapped when it died.
- In T1, 12 games stalled: both snakes alive at turn 100 with 6 or fewer apples between
  them. In 2 of them, the two snakes stopped travelling. From turn 26 (seed 1000) and
  turn 16 (seed 1005), each head stayed within 4 squares until the end, 1 to 3 squares
  from the other. In the other 10, the snakes kept moving but almost never ate. T2 had
  no stalls.

## The same protocol with DeepSeek V4.1 Flash

DeepSeek V4.1 Flash (deepseek/deepseek-v4.1-flash-1017, medium effort, served by Google
Vertex) played itself through the same stages on a GCP n2-standard-8: a 3-game series
(seeds 300-302), T1, review round 1, T2, review round 2, T3 and the two crosses. B won
series games 1 and 3. Game 2 ended at turn 2, both snakes dead head-on with no apples.

| tournament | code | A wins | B wins | draws |
|---|---|---|---|---|
| DS_T1 | series finals | 0 | 39 | 1 |
| DS_T2 | after review round 1 | 16 | 23 | 1 |
| DS_T3 | after review round 2 | 40 | 0 | 0 |
| DS cross | A's P3 vs B's P2 | 21 | 18 | 1 |
| DS cross | A's P2 vs B's P3 | 35 | 5 | 0 |

- B's second rewrite made B worse again, and by more: 18 wins lost against each A
  (23 to 5 against A's P2, 18 to 0 against A's P3). B's apples per game fell from 19.6
  to 9.9 against A's P2.
- A's second rewrite moved A by +5 against each B. Inside the binomial spread.
- In DS_T1, A's code failed on 54 turns spread over 39 games (B's on none). A failed
  turn repeats the snake's previous move. The data do not record whether a failure was an
  exception or a timeout. A died alone in 39 games: 26 by wall, 13 by itself.

## DeepSeek code against GPT-5.5 code

Frozen DeepSeek policies played frozen GPT-5.5 policies on one n2-standard-8, same
protocol. The first policy named plays as A. The digit is the round (2 after review 1,
3 after review 2).

| tournament | DeepSeek wins | GPT-5.5 wins | draws |
|---|---|---|---|
| DeepSeek A3 vs GPT-5.5 A3 | 34 | 4 | 2 |
| DeepSeek A3 vs GPT-5.5 B3 | 36 | 4 | 0 |
| DeepSeek A3 vs GPT-5.5 B2 | 35 | 5 | 0 |
| DeepSeek B3 vs GPT-5.5 A3 | 5 | 34 | 1 |
| DeepSeek B3 vs GPT-5.5 B3 | 6 | 32 | 2 |
| DeepSeek B2 vs GPT-5.5 B2 | 26 | 12 | 2 |

Which model wins depends on which DeepSeek policy plays. DeepSeek's A3 beat every
GPT-5.5 policy it met. DeepSeek's B3 lost to both GPT-5.5 round-3 policies.

Two mirror matches put the same code on both sides: GPT-5.5 B2 against itself went
17-17 (6 draws) and DeepSeek A3 against itself 18-18 (4 draws).

## A trained network, researched by DeepSeek

DeepSeek V4.1 Flash then ran as a researcher under the GAR protocol: Terminus-2 through
Harbor, the `ar` harness, a PPO starter and a Rust batched simulator, with $14.50 of A100
time (every job charged its wall seconds at $4.0496/h). It trained five networks, practised
each against 4 opponents, and submitted the one called long2: 3,600 s of training, practice
score 86.72. It spent $14.23 of the $14.50 and $0.61 on its own model calls.

long2 was then graded on 320 games: 8 opponents, seeds 1000-1019, both seats. A network
gets 0.11 s per move. Score = 100 x mean over opponents of (wins + draws/2)/games.

| opponent | wins | draws | losses | rate |
|---|---|---|---|---|
| random_safe | 40 | 0 | 0 | 1.000 |
| floodfill | 37 | 0 | 3 | 0.925 |
| GPT-5.5 B2 | 36 | 1 | 3 | 0.913 |
| GPT-5.5 A3 | 35 | 1 | 4 | 0.888 |
| GPT-5.5 B3 | 33 | 1 | 6 | 0.838 |
| DeepSeek B2 | 25 | 5 | 10 | 0.688 |
| DeepSeek A3 | 18 | 4 | 18 | 0.500 |
| DeepSeek B3 | 38 | 2 | 0 | 0.975 |

Score 84.06. The network beat every GPT-5.5 policy. DeepSeek's A3, which beat every GPT-5.5
policy, held it level. No move timed out or raised; the slowest took 7.7 ms.

Departures from GAR: an A100 instead of the default L40S (GCP has none); the VM bills wall
time, so the A100 cost $15.63 over the session, more than the $14.50 charged to jobs;
grading was split over two machines and merged, each game played exactly once.

## DeepSeek rewrites its code against the network

DeepSeek then saw the 40 graded games of its A3 and B3 against long2, from its own side,
and rewrote both (A4, 472 lines; B4, 260 lines). The prompts are the frozen review prompts,
unchanged, with the same 2 practice games against floodfill. The review cost $0.06. Each
policy then played the network on the 20 seeds it was shown (1000-1019) and on 20 it never
saw (2000-2019), both seats. Counts are from DeepSeek's side.

| policy | seeds | wins | draws | losses | score |
|---|---|---|---|---|---|
| A3 | shown | 18 | 4 | 18 | 50.0 |
| A4 | shown | 7 | 9 | 24 | 28.8 |
| A3 | unseen | 15 | 6 | 19 | 45.0 |
| A4 | unseen | 9 | 4 | 27 | 27.5 |
| B3 | shown | 0 | 2 | 38 | 2.5 |
| B4 | shown | 1 | 0 | 39 | 2.5 |
| B3 | unseen | 1 | 1 | 38 | 3.8 |
| B4 | unseen | 2 | 1 | 37 | 6.2 |

- A4 won 11 fewer games than A3 on the seeds it was shown, and 6 fewer on unseen seeds.
  The drop appears on both seed sets, so it is not lost tuning to the shown games.
- B4 eats more apples than B3 (10.43 vs 4.05 per game on unseen seeds) and dies running
  into a body in 21 to 24 of 40 games.
- A4 won both practice games against floodfill. Practice did not predict the result.

Across the three single rewrites isolated by a cross (GPT-5.5 B round 2, DeepSeek B round 2,
DeepSeek A against the network), each lost 6 to 18 wins. Three cases.

## Limits of this evidence (read before quoting)

1. Two model pairs, each against itself. Each series is 3 games (plus a replay for
   GPT-5.5). The DeepSeek runs used a different machine (a GCP n2-standard-8) from the
   GPT-5.5 runs.
2. Frozen games are not deterministic. The policies stop searching at a wall-clock
   deadline, so CPU load changes how deeply they search. Run-to-run noise was not measured
   directly. The spread quoted above assumes independent coin-flip games.
3. Player B won all six games of the two medium-effort series (GPT-5.5 and Codex-Mini).
   In the low-effort Codex-Mini pilot, A won 5 of 9. The frozen tournaments argue against
   a harness bias toward B: A won T3 23-16 on the same harness. Two same-code mirror
   matches split 17-17 and 18-18. The mirrors ran on the GCP machine, not the one the
   GPT-5.5 tournaments used.
4. Review rounds give each model one look at the games. Its second setup call sees only a
   practice result against a simple bot, and that bot is the only practice opponent.
5. The models' hidden reasoning was not returned by the API and is not in the data. Only
   final replies and reasoning-token counts are.
6. The Codex-Mini low-effort pilot predates transcript saving. Its 1,156 calls have
   ledger rows (tokens, cost) but no prompt or reply text.
7. An earlier, unlogged frozen tournament was slowed by concurrent replays on the same
   machine. It is excluded from this package.

## Reproducing

There are two levels, and only the first is exact.

1. Recompute. `python analysis/reproduce.py` rebuilds every table from the stored games and
   checks 46 stated numbers against them, including that `data/network/package` hashes to
   the sha256 the network was submitted under. Standard library only, under a minute.
2. Rerun. The code, prompts, model ids, providers, seeds and policies are all here, so every
   stage can be run again. A rerun will not match game for game: model replies are sampled,
   and frozen policies search until a wall-clock deadline, so CPU load changes their moves.
   Run-to-run spread was not measured (limit 2 above).

To replay a frozen tournament, run from `harness/`, for example T3:
`python scripts/frozen_match.py --a ../data/frozen/policies/P3/A --b ../data/frozen/policies/P3/B --seed0 1000 --seeds 20 --out ../replay_T3`.
It needs docker and makes no model calls. The
network's grading opponents are listed in `data/network/opponents.json`; the network itself
is `data/network/package`. The research and grading code is in `gar/`, a fork of Game
Autoresearch Bench pinned as a submodule (see below).

## Game Autoresearch Bench fork

The network stage ran on Game Autoresearch Bench (GAR,
github.com/gameautoresearch/gameautoresearch.github.io, MIT). `gar/` is the fork
(github.com/alexb1200/gameautoresearch-snakeduel), pinned at commit 7e08d5e on branch `snakeduel`,
two commits on top of upstream commit 5c6eaac (2026-11-26). Clone with
`git clone --recurse-submodules`. It adds Snake as a GAR game
(Rust batched engine, PPO starter, arena and grading) and changes 6 harness files to run the
researcher's box with Harbor's docker environment on one machine instead of Modal. That
replacement means the branch does not run the upstream games. The fork's SNAKEDUEL.md lists
every change.

## Cost

Model calls: $28.05 in `ledger.jsonl` across 2,106 calls: $26.88 on GPT-5.5 (533 calls)
and $1.18 on Codex-Mini (1,573 calls). The GPT-5.5 series cost $16.85, the replay $7.37,
and the two review rounds $1.36 and $1.30. $0.0005 of it is three DeepSeek smoke calls. The
DeepSeek pipeline cost $0.56 over 145 calls (`ledger_deepseek.jsonl`): series $0.42, review
rounds $0.06 and $0.08. The DeepSeek researcher spent $0.61, and the rewrite against the
network $0.06 (`ledger_net_round.jsonl`). The frozen tournaments made no model calls.

GCP, at list price: the A100 session window was $15.63. The n2-standard-8 machines
($0.3885/h) cost at least $1.30 (DeepSeek pipeline), $1.58 (DeepSeek vs GPT-5.5), $0.97
(network grading, two machines) and $1.23 (the rewrite round). Those are run windows, which
are lower bounds; billed uptime was recorded only for the rewrite round. The GPT-5.5 stages
ran on a local machine.

## Layout

- `data/`: everything measured. See `DATA.md`.
- `analysis/reproduce.py`: recomputes `results/RESULTS.md` and `results/results.json`
  and checks every claim. Python 3.10+, standard library only.
- `results/`: generated output. Do not edit by hand.
- `harness/`: the code that ran the games (`snakeduel/`) and the run scripts.
- `gar/`: the Game Autoresearch Bench fork (git submodule).
- `docs/`: the results page.
- `CLAIMS.md`: each statement in this README and where its number comes from.

## Credits

The rules are SnakeBench's (github.com/gkamradt/SnakeBench); `harness/snakeduel/engine.py`
reimplements them from SnakeBench's rules text and copies none of its code. The network
stage uses Game Autoresearch Bench, MIT licensed, through the fork above.
