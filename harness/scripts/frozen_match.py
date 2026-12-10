"""Play two frozen policies against each other: no model calls, no revisions.

Each seed is played twice with seats swapped, so neither policy keeps one
starting position. Each game gets a fresh copy of each workspace, so files a
policy keeps there (for example a secret tie-break seed) start as they were
at the end of the source game.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snakeduel.engine import DIRECTIONS, Game, GameConfig  # noqa: E402
from snakeduel.sandbox import Sandbox  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("frozen_match")


def no_llm(prompt: str, max_tokens: int) -> tuple[str, str | None]:
    return "", "ctx.llm() is disabled in frozen matches"


@dataclass
class GameRow:
    """One finished frozen game, keyed by player name, not seat."""

    seed: int
    seat0: str
    winner: str | None
    end_reason: str
    rounds: int
    scores: dict[str, int]
    deaths: dict[str, str | None]
    failed_turns: dict[str, int]
    moves: list[list[str]]
    heads: list[list[list[int]]]


def play(seed: int, names: list[str], workspaces: list[Path], out: Path, cfg: GameConfig,
         compute_s: float, backend: str) -> GameRow:
    """One game; names[sid] plays seat sid from workspaces[sid]."""
    gdir = out / f"seed{seed}_{names[0]}first"
    if gdir.exists():
        shutil.rmtree(gdir)
    sbs = []
    for sid, ws in enumerate(workspaces):
        dst = gdir / f"snake{sid}"
        shutil.copytree(ws, dst, ignore=shutil.ignore_patterns("__pycache__"))
        sbs.append(Sandbox(dst, backend))
    game = Game(GameConfig(width=cfg.width, height=cfg.height, num_apples=cfg.num_apples,
                           apple_target=cfg.apple_target, max_rounds=cfg.max_rounds, seed=seed))
    failed = [0, 0]
    last = {0: "UP", 1: "UP"}
    move_log: list[list[str]] = []
    head_log: list[list[list[int]]] = []
    try:
        for sid, sb in enumerate(sbs):
            err = sb.start()
            if err:
                raise RuntimeError(f"{names[sid]} failed to start: {err[-500:]}")
        while not game.over:
            alive = [s for s in (0, 1) if game.snakes[s].alive]

            def turn(sid: int) -> str:
                sb = sbs[sid]
                if not sb.alive() and sb.start():
                    return ""
                st = game.state_for(sid)
                st["budget"] = {"you_tokens_left": 0, "opponent_tokens_left": 0}
                st["opponent_model"] = "openai/gpt-5.5"
                r = sb.turn(st, compute_s, no_llm)
                return r.move if r.move in DIRECTIONS else ""

            with ThreadPoolExecutor(2) as ex:
                got = dict(zip(alive, ex.map(turn, alive)))
            moves = {}
            for sid in alive:
                if got[sid]:
                    last[sid] = got[sid]
                else:
                    failed[sid] += 1
                moves[sid] = last[sid]
            move_log.append([moves.get(0, "-"), moves.get(1, "-")])
            head_log.append([list(game.snakes[s].body[0]) for s in (0, 1)])
            game.step(moves)
    finally:
        for sb in sbs:
            sb.kill()
    return GameRow(
        seed=seed, seat0=names[0], winner=None if game.winner is None else names[game.winner],
        end_reason=game.end_reason, rounds=game.round,
        scores={names[s]: game.snakes[s].score for s in (0, 1)},
        deaths={names[s]: game.snakes[s].death_reason for s in (0, 1)},
        failed_turns={names[s]: failed[s] for s in (0, 1)}, moves=move_log, heads=head_log)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True, help="workspace dir holding A's policy.py")
    ap.add_argument("--b", type=Path, required=True, help="workspace dir holding B's policy.py")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--compute-s", type=float, default=2.0)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--backend", choices=["docker", "local"], default="docker")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "frozen")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for p in (args.a, args.b):
        if not (p / "policy.py").exists():
            raise FileNotFoundError(f"{p} has no policy.py")
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = GameConfig()
    jobs = []
    for k in range(args.seeds):
        seed = args.seed0 + k
        jobs.append((seed, ["A", "B"], [args.a, args.b]))
        jobs.append((seed, ["B", "A"], [args.b, args.a]))

    rows_path = args.out / "games.jsonl"

    def run(job: tuple) -> GameRow:
        seed, names, wss = job
        row = play(seed, names, wss, args.out, cfg, args.compute_s, args.backend)
        log.info(json.dumps(asdict(row)))
        with rows_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(row)) + "\n")
        return row

    with ThreadPoolExecutor(args.parallel) as ex:
        rows = list(ex.map(run, jobs))
    wins = {n: sum(1 for r in rows if r.winner == n) for n in ("A", "B")}
    draws = sum(1 for r in rows if r.winner is None)
    log.info(f"FINAL A {wins['A']} B {wins['B']} draws {draws} of {len(rows)}")


if __name__ == "__main__":
    main()
