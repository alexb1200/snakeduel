"""One game between two code-writing models."""

from __future__ import annotations

import json
import logging
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from . import prompts
from .agent import Agent
from .engine import DIRECTIONS, Game, GameConfig
from .llm import Budget, ModelClient
from .sandbox import MoveResult, Sandbox

log = logging.getLogger(__name__)


@dataclass
class MatchConfig:
    """Everything that is equal for both sides."""

    game: GameConfig
    compute_s: float = 2.0
    game_tokens: int = 150_000
    game_usd: float = 0.25
    setup_tokens: int = 60_000
    setup_usd: float = 0.10
    practice_rounds: int = 3
    checkpoint_every: int = 1  # 0 disables checkpoints
    checkpoint_usd: float = 0.10
    backend: str = "docker"


def _with_meta(state: dict, me: Agent, op: Agent, op_model: str) -> dict:
    state["budget"] = {"you_tokens_left": me.game_budget.remaining_tokens(),
                       "opponent_tokens_left": op.game_budget.remaining_tokens()}
    state["opponent_model"] = op_model
    return state


@dataclass
class SeatCarry:
    """What one seat brings into a series game: the previous workspace and the
    record of every earlier game, from that player's side."""

    workspace: Path
    records: list[dict]


def record_for(result: dict, sid: int, game_index: int) -> dict:
    """One finished game seen from snake sid's side, for the series history."""
    me, op = result["snakes"][sid], result["snakes"][1 - sid]
    outcome = "draw" if result["winner"] is None else ("win" if result["winner"] == sid else "loss")
    return {
        "game": game_index, "outcome": outcome, "end_reason": result["end_reason"], "turns": result["rounds"],
        "your_score": me["score"], "opponent_score": op["score"],
        "your_death": me["death_reason"], "opponent_death": op["death_reason"],
        "your_revisions": me["installed"], "opponent_revisions": op["installed"],
        "start": {"you": result["start"][sid], "opponent": result["start"][1 - sid]},
        # Turn logs use int seat keys in memory and str keys after a JSON round trip.
        "moves": [{"you": t["moves"].get(sid, t["moves"].get(str(sid))),
                   "opponent": t["moves"].get(1 - sid, t["moves"].get(str(1 - sid)))}
                  for t in result["turns"]],
    }


def describe_records(records: list[dict]) -> str:
    """Text summary of earlier series games for the setup prompt."""
    abbrev = {"UP": "U", "DOWN": "D", "LEFT": "L", "RIGHT": "R", None: "-"}
    out = []
    for r in records:
        mine = "".join(abbrev[m["you"]] for m in r["moves"])
        theirs = "".join(abbrev[m["opponent"]] for m in r["moves"])
        out.append(
            f"Game {r['game']}: {r['outcome'].upper()} ({r['end_reason']}, {r['turns']} turns). "
            f"Apples you {r['your_score']}, opponent {r['opponent_score']}. "
            f"Deaths: you {r['your_death'] or 'survived'}, opponent {r['opponent_death'] or 'survived'}. "
            f"Revisions installed: you {r['your_revisions']}, opponent {r['opponent_revisions']}.\n"
            f"  Starts: you {r['start']['you']}, opponent {r['start']['opponent']}.\n"
            f"  Your moves:     {mine}\n  Opponent moves: {theirs}")
    return ("Record of earlier games in this series (U/D/L/R per turn; the same data is in "
            "series_history.json in your workspace):\n" + "\n".join(out))


def play_game(clients: list[ModelClient], mc: MatchConfig, out_dir: Path,
              carry: list[SeatCarry | None] | None = None, series: str = prompts.SINGLE_GAME) -> dict:
    """Run setup for both models, then the game. Returns the result record.

    carry[sid], when given, seeds snake sid's workspace from the previous game
    and gives it the series record.
    """
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    cfg = mc.game
    carry = carry or [None, None]
    agents: list[Agent] = []
    for sid, client in enumerate(clients):
        ws = out_dir / f"snake{sid}"
        if carry[sid] is not None:
            shutil.copytree(carry[sid].workspace, ws, ignore=shutil.ignore_patterns("__pycache__"))
            (ws / "series_history.json").write_text(json.dumps(carry[sid].records), encoding="utf-8")
        else:
            ws.mkdir()
        system = prompts.system_prompt(
            opponent_model=clients[1 - sid].model, model=client.model, width=cfg.width, height=cfg.height,
            num_apples=cfg.num_apples, wm1=cfg.width - 1, hm1=cfg.height - 1, apple_target=cfg.apple_target,
            max_turns=cfg.max_rounds, compute_s=mc.compute_s, game_tokens=mc.game_tokens,
            checkpoint_every=mc.checkpoint_every or "never (disabled)", series=series)
        agents.append(Agent(sid=sid, client=client, workspace=ws, system=system,
                            game_budget=Budget(mc.game_tokens, mc.game_usd),
                            setup_budget=Budget(mc.setup_tokens, mc.setup_usd),
                            checkpoint_budget=Budget(10**9, mc.checkpoint_usd), backend=mc.backend))
        if carry[sid] is not None and not (ws / "policy.py").exists():
            raise FileNotFoundError(f"carried workspace for snake {sid} has no policy.py")
    models = [c.model for c in clients]
    versions = out_dir / "versions"
    versions.mkdir()

    def do_setup(a: Agent) -> bool:
        c = carry[a.sid]
        previous = describe_records(c.records) if c is not None else None
        return a.setup(mc.practice_rounds, cfg, mc.compute_s, cfg.seed * 100 + a.sid * 10, previous)

    with ThreadPoolExecutor(2) as ex:
        ok = list(ex.map(do_setup, agents))
    for a in agents:
        if a.policy_path.exists():
            shutil.copy(a.policy_path, versions / f"snake{a.sid}_v0.py")

    game = Game(cfg)
    start = [[list(c) for c in s.body] for s in game.snakes]
    turns_log: list[dict] = []
    stats = [{"errors": 0, "timeouts": 0, "revise_requests": 0, "checkpoint_revises": 0, "auto_revisions": 0,
              "installed": 0} for _ in agents]
    sandboxes = [Sandbox(a.workspace, mc.backend) for a in agents]
    last_move: dict[int, str] = {}
    try:
        for a, sb in zip(agents, sandboxes):
            if not ok[a.sid]:
                a.events.append("setup produced no code")
                continue
            err = sb.start()
            if err:
                a.events.append(f"initial policy failed to start: {err[-800:]}")

        while not game.over:
            alive = [a for a in agents if game.snakes[a.sid].alive]
            states = {a.sid: _with_meta(game.state_for(a.sid), a, agents[1 - a.sid], models[1 - a.sid]) for a in alive}

            def run_turn(a: Agent) -> MoveResult:
                sb = sandboxes[a.sid]
                if not sb.alive():
                    return MoveResult(move=None, error="no running policy")
                return sb.turn(states[a.sid], mc.compute_s, a.in_game_llm(game.round))

            with ThreadPoolExecutor(2) as ex:
                results = dict(zip([a.sid for a in alive], ex.map(run_turn, alive)))

            moves: dict[int, str] = {}
            reasons: dict[int, str] = {}
            for a in alive:
                r = results[a.sid]
                st = stats[a.sid]
                if r.move in DIRECTIONS:
                    moves[a.sid] = r.move
                else:
                    moves[a.sid] = last_move.get(a.sid, "UP")
                    detail = r.error or f"invalid move {r.move!r}"
                    a.events.append(f"turn {game.round}: {detail[-600:]} -> repeated {moves[a.sid]}")
                    st["timeouts" if r.timed_out else "errors"] += 1
                    reasons[a.sid] = f"your code failed on turn {game.round}: {detail[-600:]}"
                if r.revise:
                    st["revise_requests"] += 1
                    reasons[a.sid] = f"your code requested a revision. Its note: {r.note or '(none)'}"
                last_move[a.sid] = moves[a.sid]
            turns_log.append({"turn": game.round, "moves": moves,
                              "notes": {s: results[s].note for s in results if results[s].note},
                              "errors": {s: (results[s].error or "")[-400:] for s in results if results[s].error},
                              "llm_calls": {s: results[s].llm_calls for s in results},
                              "compute_s": {s: round(results[s].compute_s, 3) for s in results}})
            game.step(moves)
            if game.over:
                break

            if mc.checkpoint_every and game.round % mc.checkpoint_every == 0:
                ask = [a for a in agents if game.snakes[a.sid].alive and a.sid not in reasons and ok[a.sid]]

                def do_check(a: Agent) -> str | None:
                    st = _with_meta(game.state_for(a.sid), a, agents[1 - a.sid], models[1 - a.sid])
                    return a.checkpoint(game, st, models[1 - a.sid])

                with ThreadPoolExecutor(2) as ex:
                    for a, why in zip(ask, ex.map(do_check, ask)):
                        if why:
                            reasons[a.sid] = why
                            stats[a.sid]["checkpoint_revises"] += 1

            todo = [a for a in agents if a.sid in reasons and game.snakes[a.sid].alive]
            if not todo:
                for a in agents:
                    if game.snakes[a.sid].alive and not sandboxes[a.sid].alive() and a.policy_path.exists():
                        sandboxes[a.sid].start()
                continue

            def do_revise(a: Agent) -> bool:
                st = _with_meta(game.state_for(a.sid), a, agents[1 - a.sid], models[1 - a.sid])
                return a.revise(game, st, reasons[a.sid], models[1 - a.sid])

            with ThreadPoolExecutor(2) as ex:
                installed = dict(zip([a.sid for a in todo], ex.map(do_revise, todo)))
            for a in agents:
                if a.sid in installed and "code failed" in reasons[a.sid]:
                    stats[a.sid]["auto_revisions"] += 1
                if installed.get(a.sid):
                    stats[a.sid]["installed"] += 1
                    shutil.copy(a.policy_path, versions / f"snake{a.sid}_v{stats[a.sid]['installed']}_t{game.round}.py")
                    sandboxes[a.sid].kill()
                if game.snakes[a.sid].alive and not sandboxes[a.sid].alive() and a.policy_path.exists():
                    err = sandboxes[a.sid].start()
                    if err:
                        a.events.append(f"turn {game.round}: policy failed to start: {err[-600:]}")
    finally:
        for sb in sandboxes:
            sb.kill()

    result = {
        "models": models,
        "config": {"width": cfg.width, "height": cfg.height, "max_rounds": cfg.max_rounds, "seed": cfg.seed,
                   "compute_s": mc.compute_s, "game_tokens": mc.game_tokens, "game_usd": mc.game_usd,
                   "setup_tokens": mc.setup_tokens, "backend": mc.backend},
        "winner": game.winner, "winner_model": None if game.winner is None else models[game.winner],
        "end_reason": game.end_reason, "rounds": game.round, "start": [s[0] for s in start],
        "snakes": [{
            "model": models[a.sid], "score": game.snakes[a.sid].score, "alive": game.snakes[a.sid].alive,
            "death_reason": game.snakes[a.sid].death_reason, "setup_ok": ok[a.sid],
            "setup_tokens": a.setup_budget.used_tokens, "setup_usd": round(a.setup_budget.used_usd, 5),
            "game_tokens": a.game_budget.used_tokens, "game_usd": round(a.game_budget.used_usd, 5),
            "checkpoint_usd": round(a.checkpoint_budget.used_usd, 5),
            "checkpoints": sum(1 for r in a.log_rows if r["tag"].startswith("checkpoint")),
            "ctx_llm_calls": sum(1 for r in a.log_rows if r["tag"].startswith("ctxllm")),
            **stats[a.sid],
        } for a in agents],
        "agent_log": [a.log_rows for a in agents],
        "turns": turns_log,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result
