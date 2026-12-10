"""Show each model the frozen tournament from its own side and let it rewrite its policy.

Both players get the same games (seen from their own seat), the same budget
and the same instruction: you need to win the next frozen tournament.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snakeduel import prompts  # noqa: E402
from snakeduel.agent import Agent  # noqa: E402
from snakeduel.engine import GameConfig  # noqa: E402
from snakeduel.llm import Budget, Ledger, OpenRouterClient, openrouter_key  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ABBREV = {"UP": "U", "DOWN": "D", "LEFT": "L", "RIGHT": "R", "-": "-"}
log = logging.getLogger("frozen_review")


def view(row: dict, me: str) -> dict:
    """One frozen game from player `me`'s side."""
    op = "B" if me == "A" else "A"
    my_seat = 0 if row["seat0"] == me else 1
    outcome = "draw" if row["winner"] is None else ("win" if row["winner"] == me else "loss")
    return {
        "seed": row["seed"], "your_seat": my_seat, "outcome": outcome, "end_reason": row["end_reason"],
        "turns": row["rounds"], "your_score": row["scores"][me], "opponent_score": row["scores"][op],
        "your_death": row["deaths"][me], "opponent_death": row["deaths"][op],
        "your_moves": [m[my_seat] for m in row["moves"]], "opponent_moves": [m[1 - my_seat] for m in row["moves"]],
        "your_heads": [h[my_seat] for h in row["heads"]], "opponent_heads": [h[1 - my_seat] for h in row["heads"]],
    }


def describe(games: list[dict]) -> str:
    w = sum(g["outcome"] == "win" for g in games)
    lo = sum(g["outcome"] == "loss" for g in games)
    d = len(games) - w - lo
    lines = [f"Tournament result for you: {w} wins, {lo} losses, {d} draws in {len(games)} games."]
    for i, g in enumerate(games, 1):
        lines.append(
            f"Game {i} (seed {g['seed']}, you are snake {g['your_seat']}): {g['outcome'].upper()} "
            f"({g['end_reason']}, {g['turns']} turns). Apples you {g['your_score']}, opponent {g['opponent_score']}. "
            f"Deaths: you {g['your_death'] or 'survived'}, opponent {g['opponent_death'] or 'survived'}.\n"
            f"  Starts: you {g['your_heads'][0]}, opponent {g['opponent_heads'][0]}.\n"
            f"  Your moves:     {''.join(ABBREV[m] for m in g['your_moves'])}\n"
            f"  Opponent moves: {''.join(ABBREV[m] for m in g['opponent_moves'])}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True, help="A's workspace from the tournament")
    ap.add_argument("--b", type=Path, required=True, help="B's workspace from the tournament")
    ap.add_argument("--games", type=Path, required=True, help="games.jsonl of the frozen tournament")
    ap.add_argument("--model", default="openai/gpt-5.5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--provider", default=None, help="pin one OpenRouter provider")
    ap.add_argument("--practice-rounds", type=int, default=2)
    ap.add_argument("--setup-tokens", type=int, default=150_000)
    ap.add_argument("--setup-usd", type=float, default=1.5)
    ap.add_argument("--compute-s", type=float, default=2.0)
    ap.add_argument("--backend", choices=["docker", "local"], default="docker")
    ap.add_argument("--ledger", type=Path, default=ROOT / "ledger.jsonl")
    ap.add_argument("--cap-usd", type=float, default=50.0)
    ap.add_argument("--earlier", type=Path, nargs="*", default=[],
                    help="games.jsonl of earlier tournaments, oldest first, summarised in one line each")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    rows = [json.loads(line) for line in args.games.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or "moves" not in rows[0]:
        raise ValueError(f"{args.games} has no logged moves")
    ledger = Ledger(args.ledger, args.cap_usd)
    log.info(f"ledger total before review: ${ledger.total():.4f}")
    cfg = GameConfig()
    if args.out.exists():
        raise FileExistsError(f"{args.out} exists; pick a new --out")
    agents = []
    earlier = [[json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
               for p in args.earlier]
    for name, src in (("A", args.a), ("B", args.b)):
        history = "".join(
            f"Tournament {i}, before the review that produced your current code: you won "
            f"{sum(r['winner'] == name for r in t)}, lost {sum(r['winner'] not in (name, None) for r in t)}, "
            f"drew {sum(r['winner'] is None for r in t)}. "
            for i, t in enumerate(earlier, 1))
        if earlier:
            history += f"Tournament {len(earlier) + 1} is the one shown below, played with your current code. "
        ws = args.out / name
        shutil.copytree(src, ws, ignore=shutil.ignore_patterns("__pycache__"))
        games = [view(r, name) for r in rows]
        (ws / "frozen_games.json").write_text(json.dumps(games), encoding="utf-8")
        client = OpenRouterClient(model=args.model, ledger=ledger, api_key=openrouter_key(),
                                  reasoning_effort=args.effort, provider=args.provider)
        system = prompts.system_prompt(
            opponent_model=args.model, model=args.model, width=cfg.width, height=cfg.height,
            num_apples=cfg.num_apples, wm1=cfg.width - 1, hm1=cfg.height - 1, apple_target=cfg.apple_target,
            max_turns=cfg.max_rounds, compute_s=args.compute_s, game_tokens=0,
            checkpoint_every="never (disabled)", series=prompts.FROZEN_SERIES.format(n_games=len(rows), history=history))
        agent = Agent(sid=0, client=client, workspace=ws, system=system, game_budget=Budget(0, 0.0),
                      setup_budget=Budget(args.setup_tokens, args.setup_usd),
                      checkpoint_budget=Budget(0, 0.0), backend=args.backend)
        agents.append((name, agent, describe(games)))

    def run(item: tuple) -> tuple[str, bool]:
        name, agent, previous = item
        ok = agent.setup(args.practice_rounds, cfg, args.compute_s, seed=7000 + (0 if name == "A" else 10),
                         previous=previous, carried_template=prompts.FROZEN_REVIEW)
        (args.out / f"{name}_log.json").write_text(json.dumps(agent.log_rows, indent=1), encoding="utf-8")
        return name, ok

    with ThreadPoolExecutor(2) as ex:
        for name, ok in ex.map(run, agents):
            log.info(f"{name}: setup ok={ok}")
    log.info(f"ledger total after review: ${ledger.total():.4f}")


if __name__ == "__main__":
    main()
