# Claims and their evidence

"checked" means `analysis/reproduce.py` asserts the number on every run and fails if the data disagrees.
Keys refer to `results/results.json`.

| README statement | evidence | checked |
|---|---|---|
| 0 `ctx.llm()` calls in every run | `series.*.games[].players.*.ctx_llm_calls`; ledger has no `ctxllm_*` tags | yes |
| B's game-3 code explains avoiding `ctx.llm()` | `data/series/gpt55_medium_series/game3/policy_versions/snake1_v0.py` lines 5-6 | no (quoted text) |
| First policies 651 (A) and 610 (B) lines, iterative deepening to a deadline of about 1.7 s | `.../game1/policy_versions/snake0_v0.py` (deadline 1.74 s, `for depth in range`) and `snake1_v0.py` (`TIME_LIMIT = 1.72`) | no (read the files) |
| B won series games 21-20, 21-15, 7-6; A died self in games 2 and 3 | `series.gpt55_medium_series.games` | wins yes, scores in RESULTS.md |
| A's two turn-43 rewrite attempts stopped at 12,000 tokens | `series.gpt55_medium_series.games[2].players.A.revision_calls` | yes |
| Replay: A revised at turns 28, 34, 54, and 2 of the 3 were over 12,000 tokens | `series.gpt55_medium_game3_replay.games[0].players.A.revision_calls` | yes |
| Replay: B won 17-13, both head-on at turn 90 | same game, RESULTS.md | winner yes |
| Tournament tables T1, T2, T3 and the two crosses | `frozen.<name>.A_wins/B_wins/draws` | yes |
| B's solo deaths 3 to 19 and apples 8.1 to 13.4, P2 B against P3 B, both facing A's P2 | `frozen.T2` vs `frozen.X_A2_vs_B3` (`solo_deaths.B`, `mean_apples.B`) | in RESULTS.md |
| A's +1 / +4 within binomial spread (sd about 3 wins in 40) | sqrt(40 x 0.5 x 0.5) = 3.16, assuming independent games (unmeasured, see README limit 2) | arithmetic |
| T2: all 26 of A's solo deaths had no surviving move | `frozen.T2.solo_deaths_with_no_surviving_move.A` (engine replay of each last turn) | yes |
| T1: 12 stalls, 2 with both heads pinned from turn 26 (seed 1000) and 16 (seed 1005) | `frozen.T1.stalls`, `frozen.T1.stall_detail` | yes |
| B won all 6 medium-effort series games; A won 5 of 9 in the low-effort pilot | `series.*.wins` | yes |
| Cost totals | `ledger.total_usd`, `ledger.usd_by_model`, `ledger.by_run` | total and reviews yes |
| Every GPT-5.5 call has a transcript | `trace_coverage` | yes |
| DeepSeek series: B won games 1 and 3, game 2 drawn | `series.deepseek_v41flash_series.wins` | yes |
| DeepSeek tournament table | `frozen.DS_*.A_wins/B_wins/draws` | yes |
| DeepSeek vs GPT-5.5 table and the two mirrors | `frozen.CROSS_*`, `frozen.MIRROR_*` | yes |
| DS_T1: 54 failed turns, all A's | `frozen.DS_T1.failed_turns_by_player` | yes |
| DS_T1: A died alone 39 times, 26 by wall | `frozen.DS_T1.solo_death_kinds.A` | in results.json |
| DeepSeek pipeline $0.56, 145 calls; every call has a transcript | `ledger.usd_by_ledger`, `trace_coverage` | yes |
| Network graded score 84.06, per-opponent W/D/L, 320 distinct games | `network.score`, `network.opponents` (recomputed from each game's winner) | yes |
| Network: no timeouts or errors; slowest move 7.7 ms | `network.opponents.*.faults`, `slowest_move_s` | faults yes, slowest in RESULTS.md |
| Network: submitted long2, practice 86.72, worker spend $14.23 | `network.submission`, `network.practice_scores`, `network.worker_usd` | yes |
| Network: model spend $0.61; A100 session $15.63 | `data/network/session.json` model_usage; session log window x $4.0496/h | no (arithmetic) |
| The published network is the one submitted | `network.package_sha256` against `final.json` | yes |
| Rewrite vs network: W/D/L table, every match exactly 20 seeds x 2 seats | `net_round.matches.*` | yes |
| Rewrite vs network: no failed turns, no net faults; review $0.06; A4 472 lines, B4 260 | `net_round`, `policy_lines.DS_P4_*` | yes |
| Rewrite vs network: B4 10.43 vs B3 4.05 apples on unseen seeds; 21 to 24 body deaths | `net_round.matches.*.program_apples`, `program_deaths` | in RESULTS.md |
| A4 won both practice games, B4 lost both | `data/net_round/review/{A3,B3}_log.json` | no |
| n2-standard-8 costs | run windows from the logs x $0.3885/h; billed uptime only for the rewrite round | no (arithmetic) |

Per-tournament 95% intervals (Wilson) and exact two-sided binomial p-values for A's share of decisive
games are in RESULTS.md. They assume independent games. Each seed is played twice with seats swapped,
and `frozen.<name>.seed_pairs` shows how those pairs split.
