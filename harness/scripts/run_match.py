"""Run N games between two models.

Spend safety: every OpenRouter call goes through a shared ledger and is
refused once the ledger total would pass --cap-usd.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snakeduel.engine import GameConfig  # noqa: E402
from snakeduel.llm import Ledger, MockClient, ModelClient, OpenRouterClient, SpendCapExceeded, openrouter_key  # noqa: E402
from snakeduel.match import MatchConfig, SeatCarry, play_game, record_for  # noqa: E402
from snakeduel.prompts import SERIES, SINGLE_GAME  # noqa: E402
from snakeduel.sandbox import DockerUnavailable, docker_healthy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GAME_RETRIES = 2
DOCKER_WAIT_S = 900
DOCKER_POLL_S = 30


def wait_for_docker() -> bool:
    """Poll `docker info` until it answers or DOCKER_WAIT_S passes."""
    deadline = time.monotonic() + DOCKER_WAIT_S
    while time.monotonic() < deadline:
        if docker_healthy():
            log.info("docker answers again; replaying game")
            return True
        time.sleep(DOCKER_POLL_S)
    log.error(f"docker still not answering after {DOCKER_WAIT_S}s")
    return False
MOCK_POLICY = ROOT / "snakeduel" / "mock_policy.py"
log = logging.getLogger("run_match")


def make_client(model: str, ledger: Ledger, effort: str | None, provider: str | None) -> ModelClient:
    if model.startswith("mock"):
        return MockClient(model=model, policy_code=MOCK_POLICY.read_text(encoding="utf-8"))
    return OpenRouterClient(model=model, ledger=ledger, api_key=openrouter_key(), reasoning_effort=effort,
                            provider=provider)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model0", required=True)
    ap.add_argument("--model1", required=True)
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--size", type=int, default=10)
    ap.add_argument("--max-rounds", type=int, default=100)
    ap.add_argument("--backend", choices=["docker", "local"], default="docker")
    ap.add_argument("--compute-s", type=float, default=2.0)
    ap.add_argument("--game-tokens", type=int, default=150_000)
    ap.add_argument("--game-usd", type=float, default=0.25)
    ap.add_argument("--setup-tokens", type=int, default=60_000)
    ap.add_argument("--setup-usd", type=float, default=0.10)
    ap.add_argument("--practice-rounds", type=int, default=3)
    ap.add_argument("--checkpoint-every", type=int, default=1, help="0 disables checkpoints")
    ap.add_argument("--checkpoint-usd", type=float, default=0.10)
    ap.add_argument("--parallel", type=int, default=1, help="games run at the same time")
    ap.add_argument("--series", action="store_true",
                    help="carry each player's workspace and the game record into its next game")
    ap.add_argument("--resume", type=Path, default=None,
                    help="series directory whose finished games this run continues")
    ap.add_argument("--effort", default="low", help="reasoning effort passed to OpenRouter; 'none' to omit")
    ap.add_argument("--provider", default=None, help="pin one OpenRouter provider, e.g. DeepSeek")
    ap.add_argument("--ledger", type=Path, default=ROOT / "ledger.jsonl")
    ap.add_argument("--cap-usd", type=float, default=50.0)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "latest")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    ledger = Ledger(args.ledger, args.cap_usd)
    log.info(f"ledger total before run: ${ledger.total():.4f} of ${args.cap_usd:.2f} cap")
    effort = None if args.effort == "none" else args.effort

    # Series state, keyed by player (0 = --model0, 1 = --model1), not by seat.
    carried: dict[int, SeatCarry] = {}
    offset = 0
    if args.resume is not None:
        if not args.series:
            raise ValueError("--resume continues a series; pass --series too")
        prior = sorted(args.resume.glob("game*/result.json"))
        if not prior:
            raise FileNotFoundError(f"no finished games under {args.resume}")
        for j, f in enumerate(prior):
            r = json.loads(f.read_text(encoding="utf-8"))
            players = [0, 1] if j % 2 == 0 else [1, 0]
            for sid, p in enumerate(players):
                prev = carried[p].records if p in carried else []
                carried[p] = SeatCarry(f.parent / f"snake{sid}", prev + [record_for(r, sid, j + 1)])
        offset = len(prior)
        log.info(f"resuming after {offset} games from {args.resume}")

    def one(i: int) -> dict | None:
        seed = args.seed0 + i
        i = offset + i  # position in the series: drives seat order and "game k of n"
        # Alternate seats so neither player always gets snake 0's start.
        players = [0, 1] if i % 2 == 0 else [1, 0]  # players[sid] = player at seat sid
        models = [args.model0, args.model1]
        clients = [make_client(models[p], ledger, effort, args.provider) for p in players]
        mc = MatchConfig(
            game=GameConfig(width=args.size, height=args.size, max_rounds=args.max_rounds, seed=seed),
            compute_s=args.compute_s, game_tokens=args.game_tokens, game_usd=args.game_usd,
            setup_tokens=args.setup_tokens, setup_usd=args.setup_usd, practice_rounds=args.practice_rounds,
            checkpoint_every=args.checkpoint_every, checkpoint_usd=args.checkpoint_usd, backend=args.backend)
        out = args.out / f"game{seed:03d}"
        carry = [carried.get(p) for p in players] if args.series else None
        series = SERIES.format(k=i + 1, n=offset + args.games) if args.series else SINGLE_GAME
        r = None
        for attempt in range(1, GAME_RETRIES + 2):
            try:
                r = play_game(clients, mc, out, carry=carry, series=series)
                break
            except SpendCapExceeded as e:
                log.error(f"game seed {seed} stopped: {e}")
                return None
            except DockerUnavailable as e:
                log.error(f"game seed {seed} attempt {attempt} abandoned: {e}")
                if attempt > GAME_RETRIES or not wait_for_docker():
                    raise
        assert r is not None
        if args.series:
            for sid, p in enumerate(players):
                prev = carried[p].records if p in carried else []
                carried[p] = SeatCarry(out / f"snake{sid}", prev + [record_for(r, sid, i + 1)])
        row = {"seed": seed, "winner_model": r["winner_model"], "end": r["end_reason"], "rounds": r["rounds"],
               "snakes": [{k: s[k] for k in ("model", "score", "death_reason", "setup_usd", "game_usd", "game_tokens",
                                             "checkpoint_usd", "checkpoints", "checkpoint_revises",
                                             "ctx_llm_calls", "revise_requests", "installed", "errors", "timeouts")}
                          for s in r["snakes"]]}
        log.info(json.dumps(row))
        log.info(f"ledger total: ${ledger.total():.4f}")
        return row

    if args.series:
        if args.parallel != 1:
            raise ValueError("--series games depend on each other; use --parallel 1")
        # Plain loop: a failed game must stop the series, never let the next
        # game start without its carried workspace and record.
        summary = []
        for i in range(args.games):
            row = one(i)
            if row is None:
                break
            summary.append(row)
    else:
        with ThreadPoolExecutor(args.parallel) as ex:
            summary = [row for row in ex.map(one, range(args.games)) if row is not None]
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
