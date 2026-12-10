"""$0 saturation test: play hand-written bots against each other on several boards.

If floodfill-vs-floodfill is all draws or decided by start position, and
floodfill crushes random_safe, the board is easy enough that any coding model
will write a bot near the ceiling.
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snakeduel.bots import floodfill, random_safe  # noqa: E402
from snakeduel.engine import Game, GameConfig  # noqa: E402

log = logging.getLogger("saturation")


def play(cfg: GameConfig, bot0, bot1) -> Game:
    """Run one game between two bot functions."""
    g = Game(cfg)
    rng = random.Random(cfg.seed + 999)
    while not g.over:
        moves = {}
        for s, bot in ((0, bot0), (1, bot1)):
            if g.snakes[s].alive:
                st = g.state_for(s)
                moves[s] = bot(st, rng) if bot is random_safe else bot(st)
        g.step(moves)
    return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--sizes", type=int, nargs="+", default=[10, 15, 20])
    ap.add_argument("--max-rounds", type=int, default=100)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    for size in args.sizes:
        for name, b0, b1 in (("ff_vs_ff", floodfill, floodfill), ("ff_vs_rand", floodfill, random_safe)):
            res: Counter[str] = Counter()
            reasons: Counter[str] = Counter()
            rounds: list[int] = []
            scores: list[tuple[int, int]] = []
            for i in range(args.games):
                cfg = GameConfig(width=size, height=size, max_rounds=args.max_rounds, seed=i)
                g = play(cfg, b0, b1)
                res["draw" if g.winner is None else f"s{g.winner}"] += 1
                reasons[g.end_reason or "?"] += 1
                rounds.append(g.round)
                scores.append((g.snakes[0].score, g.snakes[1].score))
            mean0 = sum(s[0] for s in scores) / len(scores)
            mean1 = sum(s[1] for s in scores) / len(scores)
            log.info(
                f"{size}x{size} {name}: results={dict(res)} end={dict(reasons)} "
                f"mean_rounds={sum(rounds)/len(rounds):.1f} mean_apples=({mean0:.1f},{mean1:.1f})"
            )


if __name__ == "__main__":
    main()
