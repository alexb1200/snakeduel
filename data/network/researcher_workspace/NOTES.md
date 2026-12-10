# Research notes

## Baseline1 (600s PPO self-play, default config)
- Completed in 576.8s, charged $0.6489.
- Self-play final metrics: update 478, 250.6M samples, mean_rounds 76.75, mean_apples 14.11, draw_rate 0.111, entropy 0.166.
- Public practice score 50.0/100.
  - random_safe: 15 wins, 0 draws, 1 loss (rate 0.9375)
  - floodfill: 9 wins, 0 draws, 7 losses (rate 0.5625)
  - gpt55_P2B: 4 wins, 0 draws, 4 losses (rate 0.5)
  - deepseek_P3A: 0 wins, 0 draws, 8 losses (rate 0.0)
- No policy faults or late moves; slowest move 7.1 ms.
- Weakness is clearly against the search-based DeepSeek program and only even vs GPT program. Next hypotheses:
  1. Tactical inference-time search can fix avoidable losses against stronger opponents.
  2. Training against a mixture of self-play and baseline bots may improve robustness.
  3. Reward shaping/extra features may speed learning and improve apple efficiency.

## Local engine timing (CPU, Python bindings)
- `step_one + state(0)`: ~0.0066 ms per step.
- `observe` n=1: ~0.0202 ms.
- `state(0)`: ~0.0023 ms.
- Implication: shallow search at eval is feasible inside 0.11s; Python-space search depth 2-4 may fit.

## Long1 (1760s PPO self-play, same architecture/config, seed 2)
- Completed successfully, charged 1777.24s (~$2.00).
- Final self-play metrics: update 1531, 802.7M samples, mean_rounds 82.29, mean_apples 15.04, draw_rate 0.150, entropy 0.150.
- Public practice score 76.56/100, a large improvement over baseline1 (50.0).
  - random_safe: 15W-1L (0.9375)
  - floodfill: 13W-3L (0.8125)
  - gpt55_P2B: 7W-1D-0L (0.9375)
  - deepseek_P3A: 3W-5L (0.375)
- No faults or late moves; slowest move 5.9 ms.
- Long1 is now the submitted network.
- Inference-time one-ply minimax search has been added to local policy.py and passed `ar check` with slowest move ~6.5 ms. It needs to be tested in a future run.

## Search1 (2400s PPO with one-ply minimax at inference, seed 3)
- Completed in 2377.4s (~$2.67).
- Public practice score 65.62, worse than long1 (76.56).
  - random_safe: 16W-0L (1.0)
  - floodfill: 15W-1L (0.9375)
  - gpt55_P2B: 3W-1D-4L (0.4375)
  - deepseek_P3A: 2W-6L (0.25)
- No faults or late moves; slowest move 11.6 ms.
- Conclusion: naive one-ply minimax using the self-play value head can overfit to tactical safety and perform worse against stronger search opponents. Restored the original greedy policy. Next experiment: longer default self-play (3600s).

## Long2 (3600s PPO self-play, original greedy inference, seed 4)
- Completed successfully, charged 3577.35s (~$4.02).
- Public practice score 86.72/100, the new best (long1 was 76.56).
  - random_safe: 16W-0L (1.0)
  - floodfill: 15W-1D-0L (0.9688)
  - gpt55_P2B: 6W-1D-1L (0.8125)
  - deepseek_P3A: 5W-1D-2L (0.6875)
- No faults or late moves; slowest move 9.7 ms.
- Long2 is the current submitted network. More default self-play clearly improved all opponent matchups, especially deepseek_P3A.

## Long3 (2100s PPO self-play, original greedy inference, seed 5)
- Completed successfully, charged ~2077s (~$2.34).
- Public practice score 81.25, worse than long2 (86.72).
- Conclusion: long2 remains the best network and is the final submission.
- Total spent approximately $14.50, all runs resolved. Finalizing session.
