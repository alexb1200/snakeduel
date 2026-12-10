"""One review round against the frozen trained network.

Each player is a frozen program that played the network in grading (arena.py rows). The model sees that
program's graded games from the program's side and writes a new policy.py. The prompts are the frozen review
rounds' prompts, unchanged and filled as scripts/frozen_review.py fills them (round-1 form: no history line).
Practice is the same as in the review rounds: up to 2 iterations against the floodfill bot.

Arena rows hold moves but not heads; each game is replayed on the engine to rebuild them, and the replay
must reproduce the stored end reason, rounds, scores and deaths.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snakeduel import prompts  # noqa: E402
from snakeduel.agent import Agent  # noqa: E402
from snakeduel.engine import Game, GameConfig  # noqa: E402
from snakeduel.llm import Budget, Ledger, OpenRouterClient, openrouter_key  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NET = "net"
PRACTICE_SEED0 = 7100
log = logging.getLogger("net_review")

sys.path.insert(0, str(ROOT / "scripts"))
from frozen_review import describe  # noqa: E402


@dataclass
class Player:
    label: str
    workspace: Path
    program: str  # the program's name in the arena rows


def replay_heads(row: dict, cfg: GameConfig) -> list[list[list[int]]]:
    """Heads at the start of every turn, by seat. Raises if the replay disagrees with the stored game."""
    game = Game(GameConfig(width=cfg.width, height=cfg.height, num_apples=cfg.num_apples,
                           apple_target=cfg.apple_target, max_rounds=cfg.max_rounds, seed=row["seed"]))
    heads = []
    for pair in row["moves"]:
        heads.append([list(game.snakes[s].body[0]) for s in (0, 1)])
        game.step({s: pair[s] for s in (0, 1) if game.snakes[s].alive})
    names = {row["net_seat"]: NET, 1 - row["net_seat"]: row["opponent"]}
    got = (game.end_reason, game.round, {names[s]: game.snakes[s].score for s in (0, 1)},
           {names[s]: game.snakes[s].death_reason for s in (0, 1)})
    want = (row["end_reason"], row["rounds"], row["scores"], row["deaths"])
    if not game.over or got != want:
        raise ValueError(f"replay of {row['opponent']} seed {row['seed']} seat {row['net_seat']} gives {got}, stored {want}")
    return heads


def view(row: dict, heads: list, program: str) -> dict:
    """One arena game from the program's side, in frozen_review.view's format."""
    me = 1 - row["net_seat"]
    outcome = "draw" if row["winner"] is None else ("win" if row["winner"] == program else "loss")
    return {
        "seed": row["seed"], "your_seat": me, "outcome": outcome, "end_reason": row["end_reason"],
        "turns": row["rounds"], "your_score": row["scores"][program], "opponent_score": row["scores"][NET],
        "your_death": row["deaths"][program], "opponent_death": row["deaths"][NET],
        "your_moves": [m[me] for m in row["moves"]], "opponent_moves": [m[1 - me] for m in row["moves"]],
        "your_heads": [h[me] for h in heads], "opponent_heads": [h[1 - me] for h in heads],
    }


def load_games(paths: list[Path], program: str, cfg: GameConfig) -> list[dict]:
    rows = [json.loads(line) for p in paths for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    mine = sorted((r for r in rows if r["opponent"] == program), key=lambda r: (r["seed"], r["net_seat"]))
    if not mine:
        raise ValueError(f"no games against {program} in {[str(p) for p in paths]}")
    if len({(r["seed"], r["net_seat"]) for r in mine}) != len(mine):
        raise ValueError(f"{program}: a (seed, seat) game appears more than once")
    return [view(r, replay_heads(r, cfg), program) for r in mine]


def parse_player(spec: list[str]) -> Player:
    label, ws, program = spec
    return Player(label, Path(ws), program)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--player", nargs=3, action="append", required=True, metavar=("LABEL", "WORKSPACE", "PROGRAM"),
                    help="a starting workspace and its program name in the arena rows; repeat per player")
    ap.add_argument("--games", type=Path, nargs="+", required=True, help="arena games.jsonl files")
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--practice-rounds", type=int, default=2)
    ap.add_argument("--setup-tokens", type=int, default=150_000)
    ap.add_argument("--setup-usd", type=float, default=1.5)
    ap.add_argument("--compute-s", type=float, default=2.0)
    ap.add_argument("--backend", choices=["docker", "local"], default="docker")
    ap.add_argument("--ledger", type=Path, default=ROOT / "ledger.jsonl")
    ap.add_argument("--cap-usd", type=float, default=50.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true", help="build workspaces and prompts, make no model calls")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.out.exists():
        raise FileExistsError(f"{args.out} exists; pick a new --out")
    players = [parse_player(p) for p in args.player]
    cfg = GameConfig()
    ledger = Ledger(args.ledger, args.cap_usd)
    log.info(f"ledger total before review: ${ledger.total():.4f}")
    agents = []
    for i, p in enumerate(players):
        games = load_games(args.games, p.program, cfg)
        ws = args.out / p.label
        shutil.copytree(p.workspace, ws, ignore=shutil.ignore_patterns("__pycache__", "frozen_games.json"))
        (ws / "frozen_games.json").write_text(json.dumps(games), encoding="utf-8")
        # The prompts of the frozen review rounds, filled exactly as scripts/frozen_review.py fills them.
        system = prompts.system_prompt(
            opponent_model=args.model, model=args.model, width=cfg.width, height=cfg.height,
            num_apples=cfg.num_apples, wm1=cfg.width - 1, hm1=cfg.height - 1, apple_target=cfg.apple_target,
            max_turns=cfg.max_rounds, compute_s=args.compute_s, game_tokens=0,
            checkpoint_every="never (disabled)", series=prompts.FROZEN_SERIES.format(n_games=len(games), history=""))
        previous = describe(games)
        (args.out / f"{p.label}_system.txt").write_text(system, encoding="utf-8")
        (args.out / f"{p.label}_previous.txt").write_text(previous, encoding="utf-8")
        log.info(f"{p.label}: {p.program}, {len(games)} games, first line: {previous.splitlines()[0]}")
        if args.dry_run:
            continue
        client = OpenRouterClient(model=args.model, ledger=ledger, api_key=openrouter_key(),
                                  reasoning_effort=args.effort, provider=args.provider)
        agent = Agent(sid=0, client=client, workspace=ws, system=system, game_budget=Budget(0, 0.0),
                      setup_budget=Budget(args.setup_tokens, args.setup_usd),
                      checkpoint_budget=Budget(0, 0.0), backend=args.backend)
        agents.append((p.label, agent, previous, PRACTICE_SEED0 + 10 * i))
    if args.dry_run:
        return

    def run(item: tuple) -> tuple[str, bool]:
        label, agent, previous, seed = item
        ok = agent.setup(args.practice_rounds, cfg, args.compute_s, seed=seed, previous=previous,
                         carried_template=prompts.FROZEN_REVIEW)
        (args.out / f"{label}_log.json").write_text(json.dumps(agent.log_rows, indent=1), encoding="utf-8")
        return label, ok

    with ThreadPoolExecutor(len(agents)) as ex:
        results = list(ex.map(run, agents))
    for label, ok in results:
        log.info(f"{label}: setup ok={ok}")
    log.info(f"ledger total after review: ${ledger.total():.4f}")
    if not all(ok for _, ok in results):
        raise SystemExit("a player produced no valid policy")


if __name__ == "__main__":
    main()
