"""The model side of one snake: initial setup with practice, and mid-game revisions."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import prompts
from .bots import floodfill
from .engine import Game, GameConfig
from .llm import Budget, ModelClient
from .sandbox import Sandbox

log = logging.getLogger(__name__)

CODE_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL)
PRACTICE_MAX_ROUNDS = 60
# GPT-5.5 full rewrites reach ~12k output tokens (code + reasoning); 12k
# truncated them mid code block. 32k leaves room for both.
SETUP_MAX_TOKENS = 32000
REVISE_MAX_TOKENS = 32000
CHECKPOINT_MAX_TOKENS = 2000
HISTORY_SHOWN = 20
VALIDATION_COMPUTE_S = 10.0


def extract_code(text: str) -> str | None:
    """Last ```python block, or None if the reply has none."""
    blocks = CODE_RE.findall(text)
    return blocks[-1].strip() + "\n" if blocks else None


def wants_keep(text: str) -> bool:
    return extract_code(text) is None and text.strip().upper().endswith("KEEP")


def _history(state: dict) -> tuple[list[dict], str]:
    """Last HISTORY_SHOWN moves, numbered by turn."""
    mh = state["move_history"]
    hist = mh[-HISTORY_SHOWN:]
    text = "\n".join(f"turn {len(mh) - len(hist) + i}: {h['you']} / {h['opponent']}" for i, h in enumerate(hist))
    return hist, text or "(none)"


def _cut_off(limit: int) -> str:
    return (f"Your reply was cut off at the {limit}-token output limit (reasoning counts toward it) before the "
            "code block closed. Send a complete policy.py that fits within the limit.")


def _no_llm(prompt: str, max_tokens: int) -> tuple[str, str | None]:
    return "", "ctx.llm() is disabled during practice and validation"


@dataclass
class Agent:
    """One competitor: a model, its workspace, its budgets and its event log."""

    sid: int
    client: ModelClient
    workspace: Path
    system: str
    game_budget: Budget
    setup_budget: Budget
    checkpoint_budget: Budget
    backend: str
    events: list[str] = field(default_factory=list)
    log_rows: list[dict] = field(default_factory=list)
    last_truncated: bool = False

    @property
    def policy_path(self) -> Path:
        return self.workspace / "policy.py"

    def _call(self, user: str, max_tokens: int, budget: Budget, tag: str) -> str | None:
        est = (len(self.system) + len(user)) // 3 + max_tokens
        why = budget.can_spend(est)
        if why:
            self.events.append(f"{tag} refused: {why}")
            return None
        reply = self.client.complete(
            [{"role": "system", "content": self.system}, {"role": "user", "content": user}], max_tokens, tag)
        budget.charge(reply.usage)
        self.last_truncated = reply.truncated
        self.log_rows.append({"tag": tag, "tokens": reply.usage.tokens, "cost": reply.usage.cost_usd,
                              "reply_chars": len(reply.text), "truncated": reply.truncated})
        self._transcript({"tag": tag, "user": user, "reply": reply.text})
        return reply.text

    def _transcript(self, row: dict) -> None:
        """Full prompt and reply text, kept next to (not inside) the sandbox workspace."""
        path = self.workspace.parent / f"{self.workspace.name}_transcript.jsonl"
        if not path.exists():
            # The system prompt is fixed per agent; record it once so the framing is recoverable.
            with path.open("w", encoding="utf-8") as f:
                f.write(json.dumps({"tag": "system", "system": self.system}) + "\n")
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def validate(self, code: str, state: dict) -> str | None:
        """Run candidate code on one real state in a fresh sandbox. None means OK."""
        vdir = self.workspace.parent / f"{self.workspace.name}_validate"
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "policy.py").write_text(code, encoding="utf-8")
        sb = Sandbox(vdir, self.backend)
        err = sb.start()
        if err:
            return f"import failed:\n{err}"
        try:
            res = sb.turn(state, VALIDATION_COMPUTE_S, _no_llm)
        finally:
            sb.kill()
        if res.error:
            return res.error
        if res.move not in ("UP", "DOWN", "LEFT", "RIGHT"):
            return f"move() returned {res.move!r}, not a direction"
        return None

    def practice(self, code: str, seed: int, cfg: GameConfig, compute_s: float) -> dict:
        """One game of code vs the floodfill bot, llm disabled."""
        pdir = self.workspace.parent / f"{self.workspace.name}_practice"
        pdir.mkdir(parents=True, exist_ok=True)
        for f in pdir.iterdir():
            if f.is_file():
                f.unlink()
        (pdir / "policy.py").write_text(code, encoding="utf-8")
        g = Game(GameConfig(width=cfg.width, height=cfg.height, num_apples=cfg.num_apples,
                            apple_target=cfg.apple_target, max_rounds=PRACTICE_MAX_ROUNDS, seed=seed))
        sb = Sandbox(pdir, self.backend)
        err = sb.start()
        if err:
            return {"result": "your code failed to import", "errors": [err], "game": g}
        errors: list[str] = []
        last = "UP"
        try:
            while not g.over:
                st = g.state_for(0)
                st["budget"] = {"you_tokens_left": 0, "opponent_tokens_left": 0}
                st["opponent_model"] = "practice-bot"
                res = sb.turn(st, compute_s, _no_llm)
                if res.move in ("UP", "DOWN", "LEFT", "RIGHT"):
                    last = res.move
                else:
                    errors.append(f"turn {g.round}: {res.error or 'invalid move ' + repr(res.move)}")
                    if not sb.alive() and sb.start():
                        break
                g.step({0: last, 1: floodfill(g.state_for(1))} if g.snakes[1].alive else {0: last})
        finally:
            sb.kill()
        result = "draw" if g.winner is None else ("you won" if g.winner == 0 else "practice bot won")
        me = g.snakes[0]
        if not me.alive:
            result += f" (you died: {me.death_reason})"
        return {"result": f"{result}; game ended by {g.end_reason}", "errors": errors, "game": g}

    def setup(self, practice_rounds: int, cfg: GameConfig, compute_s: float, seed: int,
              previous: str | None = None, carried_template: str = prompts.CARRIED) -> bool:
        """Write the initial policy with practice feedback. Returns False if no valid code was produced.

        previous: summary of what came before (a series game, or a frozen
        tournament); the carried policy.py is then already in the workspace and
        is kept if setup produces nothing better. carried_template frames it.
        """
        feedback = ""
        code: str | None = None
        if previous is not None and self.policy_path.exists():
            code = self.policy_path.read_text(encoding="utf-8")
            feedback = carried_template.format(previous=previous, code=code.rstrip())
        for it in range(1, practice_rounds + 1):
            user = prompts.SETUP.format(practice_rounds=practice_rounds, setup_tokens=self.setup_budget.tokens,
                                        iteration=it, feedback=feedback)
            text = self._call(user, SETUP_MAX_TOKENS, self.setup_budget, f"setup{it}")
            if text is None:
                break
            new = extract_code(text)
            if new is None:
                feedback = (_cut_off(SETUP_MAX_TOKENS) if self.last_truncated
                            else "Your reply had no ```python block. Reply with a complete policy.py in one.")
                continue
            code = new
            pr = self.practice(code, seed + it, cfg, compute_s)
            g: Game = pr["game"]
            errs = "\n".join(pr["errors"][:5]) or "No errors."
            feedback = prompts.PRACTICE_FEEDBACK.format(
                result=pr["result"], turns=g.round, my_score=g.snakes[0].score, op_score=g.snakes[1].score,
                errors=f"Errors ({len(pr['errors'])}):\n{errs}", board=g.render(), code=code)
            self.log_rows.append({"tag": f"practice{it}", "result": pr["result"], "errors": len(pr["errors"]),
                                  "apples": g.snakes[0].score})
        if code is None:
            return False
        self.policy_path.write_text(code, encoding="utf-8")
        return True

    def checkpoint(self, game: Game, state: dict, opponent_model: str) -> str | None:
        """Ask the model KEEP or REVISE. Returns the revise reason, or None to keep."""
        hist, history = _history(state)
        code = self.policy_path.read_text(encoding="utf-8") if self.policy_path.exists() else ""
        user = prompts.code_prefix(code) + prompts.CHECKPOINT.format(
            turn=game.round, max_turns=game.cfg.max_rounds, sid=self.sid,
            my_score=game.snakes[self.sid].score, op_score=game.snakes[1 - self.sid].score,
            opponent_model=opponent_model, my_tokens=state["budget"]["you_tokens_left"],
            op_tokens=state["budget"]["opponent_tokens_left"], hm1=game.cfg.height - 1, board=game.render(),
            n_hist=len(hist), history=history, events="\n".join(self.events[-10:]) or "(none)")
        text = self._call(user, CHECKPOINT_MAX_TOKENS, self.checkpoint_budget, f"checkpoint_t{game.round}")
        if text is None:
            return None
        line = text.strip().splitlines()[-1].strip() if text.strip() else ""
        if line.upper().startswith("REVISE"):
            self.log_rows.append({"tag": f"chose_revise_t{game.round}", "line": line[:300]})
            return f"you chose REVISE at the checkpoint: {line[6:].lstrip(':').strip()[:500]}"
        return None

    def revise(self, game: Game, state: dict, reason: str, opponent_model: str) -> bool:
        """Offer one revision. Returns True if policy.py was replaced."""
        sid = self.sid
        hist, history = _history(state)
        code = self.policy_path.read_text(encoding="utf-8")
        user = prompts.code_prefix(code) + prompts.REVISE.format(
            turn=game.round, max_turns=game.cfg.max_rounds, reason=reason,
            my_score=game.snakes[sid].score, op_score=game.snakes[1 - sid].score, opponent_model=opponent_model,
            my_tokens=state["budget"]["you_tokens_left"], op_tokens=state["budget"]["opponent_tokens_left"],
            hm1=game.cfg.height - 1, board=game.render(), sid=sid, state_json=prompts.compact_state(state),
            n_hist=len(hist), history=history, events="\n".join(self.events[-15:]) or "(none)")
        self.events = []
        for attempt in (1, 2):
            text = self._call(user, REVISE_MAX_TOKENS, self.game_budget, f"revise_t{game.round}_a{attempt}")
            if text is None:
                return False
            if wants_keep(text):
                self.log_rows.append({"tag": f"keep_t{game.round}"})
                return False
            new = extract_code(text)
            if new is None:
                user += "\n\n" + (_cut_off(REVISE_MAX_TOKENS) if self.last_truncated
                                  else "Your reply had neither a ```python block nor KEEP. Try again.")
                continue
            err = self.validate(new, state)
            if err is None:
                self.policy_path.write_text(new, encoding="utf-8")
                self.log_rows.append({"tag": f"installed_t{game.round}", "chars": len(new)})
                return True
            user += f"\n\nYour new code failed validation on this turn's state:\n{err[-1500:]}\nFix it."
        self.events.append(f"turn {game.round}: revision rejected after 2 attempts; old code kept")
        return False

    def in_game_llm(self, game_round: int):
        """Handler for ctx.llm() calls from this snake's sandbox."""
        def handler(prompt: str, max_tokens: int) -> tuple[str, str | None]:
            max_tokens = max(16, min(int(max_tokens), 4000))
            est = len(prompt) // 3 + max_tokens
            why = self.game_budget.can_spend(est)
            if why:
                return "", why
            reply = self.client.complete([{"role": "user", "content": prompt}], max_tokens, f"ctxllm_t{game_round}")
            self.game_budget.charge(reply.usage)
            self.log_rows.append({"tag": f"ctxllm_t{game_round}", "tokens": reply.usage.tokens,
                                  "cost": reply.usage.cost_usd})
            self._transcript({"tag": f"ctxllm_t{game_round}", "user": prompt, "reply": reply.text})
            return reply.text, None
        return handler
