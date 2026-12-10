# Data guide

All files are UTF-8. `.jsonl` files hold one JSON object per line.

## data/manifest.json

The map from public names to what each run was.

- `series.<run>`: model, reasoning effort, and per game `seat_player`. `seat_player[0]` is the player
  (A or B) in seat 0, the snake called `snake0` in that game's files. `ledger_windows` are the epoch-second
  time ranges of the run, used to attribute ledger rows to it.
- `policy_sets.P1..P3`: the frozen code. P1 is each player's code at the end of the game-3 replay. P2 is
  the output of review round 1, P3 of review round 2.
- `tournaments.<name>`: which policy set A and B used.
- `reviews.round1/round2`: which tournament was shown and which policy set came out.

## data/ledger.jsonl

One row per model call, from all runs, including smoke tests that are not published.

| field | meaning |
|---|---|
| t | epoch seconds when the reply arrived |
| model | OpenRouter model id |
| tag | call kind: `setupN` (writing code before a game), `checkpoint_tN` (KEEP/REVISE after turn N), `revise_tN_aK` (rewrite attempt K at turn N), `ctxllm_tN` (call from the code itself; none occurred) |
| provider | serving provider reported by OpenRouter |
| prompt_tokens, completion_tokens | as reported; completion includes reasoning tokens |
| cached_tokens, reasoning_tokens | as reported |
| cost_usd | OpenRouter's reported cost for the call |

## data/series/<run>/<game>/

- `result.json`: one game. `snakes[seat]` holds per-snake totals: apples (`score`), `death_reason`,
  `installed` (revisions installed), `checkpoint_revises` (REVISE answers), `auto_revisions`,
  `ctx_llm_calls`, and dollar spend split into `setup_usd`, `game_usd` and `checkpoint_usd`.
  `turns[]` holds both moves per turn plus each snake's compute time, notes and errors. `agent_log[seat]`
  lists each call and event. `winner` is a seat index.
- `policy_versions/`: `snake{seat}_v0.py` is the code at the start of the game. `snake{seat}_v{k}_t{N}.py`
  is the k-th installed revision, written at turn N.
- `snake{seat}_transcript.jsonl`: every model call by that seat, with the full `user` prompt and the
  `reply`. These start with the medium-effort runs. The system prompt is not stored per call. For these
  runs it is `harness/snakeduel/prompts.py` `SYSTEM`, rendered by `system_prompt()` in
  `harness/snakeduel/match.py`. That template did not change after these runs started.

Runs:

| run | model | effort | games | transcripts |
|---|---|---|---|---|
| codexmini_low_pilot | gpt-5.1-codex-mini | low | 9 independent games | no |
| codexmini_medium_series | gpt-5.1-codex-mini | medium | 3-game series | yes |
| gpt55_medium_series | gpt-5.5 | medium | 3-game series | yes |
| gpt55_medium_game3_replay | gpt-5.5 | medium | game 3 again, from the end of game 2, with the output-token limit raised from 12,000 to 32,000 | yes |

## data/frozen/

- `policies/P{1,2,3}/{A,B}/policy.py`: frozen code. A's directories also hold `snake_secret.txt`, a
  tie-break seed that A's code reads from its working directory.
- `tournaments/<name>/games.jsonl`: one row per game, keyed by player, not seat. Fields: `seed`,
  `seat0` (who sat in seat 0), `winner` (A, B or null), `end_reason`, `rounds`, `scores`, `deaths`,
  `failed_turns` (moves that errored or timed out), `moves[turn] = [seat0 move, seat1 move]`, and
  `heads[turn] = [seat0 head, seat1 head]` before that turn's move.

## data/review/round{1,2}/

- `{A,B}_transcript.jsonl`: the review prompts and replies. The first `setup1` prompt holds all 40 games
  from that player's side.
- `{A,B}_games_shown.json`: the same games as structured data, also placed in the player's workspace.
- `{A,B}_log.json`: calls and practice-game results.

## data/network/

- `grade_games.jsonl`: the 320 graded games of the submitted network, one row per game, keyed by
  `opponent`, `seed` and `net_seat`. Fields: `result` (1 win, 0.5 draw, 0 loss for the network),
  `winner` ("net", the opponent's name, or null), `end_reason`, `rounds`, `scores` and `deaths` by
  player, `net_faults` (late, error, restart_failed), `net_slowest_move_s`, `moves` (one pair per turn,
  seat order).
- `worker_ledger.json`: the broker's price and worker, and every job: grant, charged seconds, status;
  training config for train jobs; the full practice summary for practice jobs.
- `final.json`: all submissions and the one finalized.
- `session.json`: researcher model, agent, budget mode, status, model token usage and cost, hardware.
- `package/`: the submitted network (long2) byte for byte: `weights.pt`, `model.json`, `config.json` and
  the training `source/`. Its digest is sha256 of the sorted {relative path: file sha256} map over every
  file, `__pycache__` included; `analysis/reproduce.py` checks it against `final.json`.
- `opponents.json`: the 8 grading opponents. The two bots are in the GAR fork; the six programs map to
  folders under `data/frozen/policies`, with each `policy.py` sha256.
- `researcher_trajectory.json`: the researcher's full conversation as Harbor recorded it (Terminus-2).
- `researcher_workspace/`: the researcher's workspace at the end: `NOTES.md`, `configs/`, `training/`.
- `broker_requests.jsonl`: every request the researcher's `ar` tool sent the broker, with time and error.

## data/frozen/policies/DS_P4/ and data/net_round/

- `DS_P4/{A,B}`: DeepSeek's rewrites of DS_P3 A and B after seeing their graded games against the network.
- `net_round/review/{A3,B3}_system.txt`, `_previous.txt`: the exact system prompt and games text shown.
  `_games_shown.json` is the same games as data (moves and both heads per turn), from the program's side.
  `_transcript.jsonl` and `_log.json` as in `data/review/`.
- `net_round/matches/<match>/games.jsonl`: rows in `grade_games.jsonl` format. The program's name is
  `deepseek_P3A`, `deepseek_P4A`, `deepseek_P3B` or `deepseek_P4B`; `manifest.json` `net_round.matches`
  gives each match's policy and seeds.
- `ledger_net_round.jsonl`: the review's model calls, in `ledger.jsonl` format.

## Reproducing the games

`harness/scripts/run_match.py` runs series. `frozen_match.py` runs a frozen tournament from two workspace
directories. `frozen_review.py` runs a review round. Model runs need an `OPENROUTER_API_KEY` and Docker.
Frozen tournaments need only Docker. They run 2 games at a time with a 2-second move limit, and nothing
else should share the CPU, because the policies search until a wall-clock deadline.
