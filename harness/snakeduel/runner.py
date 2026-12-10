"""Sandbox child process. Stdlib only, so it runs in a bare python image.

Protocol: one JSON object per line on stdin/stdout.

harness -> runner:
  {"type": "turn", "state": {...}}
  {"type": "llm_result", "text": "...", "error": null | "..."}
runner -> harness:
  {"type": "llm", "prompt": "...", "max_tokens": int}
  {"type": "move", "move": "UP", "revise": bool, "note": str}
  {"type": "error", "traceback": "..."}

The policy module is the file named on the command line. It must define
move(state, ctx). It may return "UP"/"DOWN"/"LEFT"/"RIGHT" or a dict
{"move": ..., "revise": bool, "note": str}.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import traceback
from pathlib import Path

# The policy's own print() calls would corrupt the protocol channel, so the
# real stdout is kept for protocol messages and sys.stdout goes to stderr.
_PROTO_OUT = sys.stdout
sys.stdout = sys.stderr


def _send(obj: dict) -> None:
    _PROTO_OUT.write(json.dumps(obj) + "\n")
    _PROTO_OUT.flush()


def _recv() -> dict:
    line = sys.stdin.readline()
    if not line:
        raise SystemExit(0)
    return json.loads(line)


class Ctx:
    """Handle passed to move(). ctx.llm() asks the harness to call this snake's model."""

    def __init__(self) -> None:
        self.calls = 0

    def llm(self, prompt: str, max_tokens: int = 800) -> str:
        """Call your own model through the harness. Costs budget.

        Returns the reply text. Returns "" when the budget is exhausted or the
        call is refused (the reason is in ctx.last_error).
        """
        self.calls += 1
        _send({"type": "llm", "prompt": str(prompt), "max_tokens": int(max_tokens)})
        msg = _recv()
        if msg.get("type") != "llm_result":
            raise RuntimeError(f"protocol error: expected llm_result, got {msg.get('type')}")
        self.last_error = msg.get("error")
        return msg.get("text") or ""

    last_error: str | None = None


def _load(path: Path):
    spec = importlib.util.spec_from_file_location("policy", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["policy"] = mod
    spec.loader.exec_module(mod)
    if not callable(getattr(mod, "move", None)):
        raise AttributeError("policy.py must define move(state, ctx)")
    return mod


def main() -> None:
    path = Path(sys.argv[1])
    try:
        mod = _load(path)
    except BaseException:  # report any import failure to the harness, then exit
        _send({"type": "error", "traceback": traceback.format_exc(limit=8)})
        return
    _send({"type": "ready"})
    ctx = Ctx()
    while True:
        msg = _recv()
        if msg.get("type") != "turn":
            _send({"type": "error", "traceback": f"unexpected message {msg.get('type')}"})
            continue
        try:
            out = mod.move(msg["state"], ctx)
        except BaseException:  # policy bugs are game events, reported not hidden
            _send({"type": "error", "traceback": traceback.format_exc(limit=8)})
            continue
        if isinstance(out, str):
            out = {"move": out}
        if not isinstance(out, dict):
            _send({"type": "error", "traceback": f"move() returned {type(out).__name__}, need str or dict"})
            continue
        _send({
            "type": "move",
            "move": str(out.get("move", "")).strip().upper(),
            "revise": bool(out.get("revise", False)),
            "note": str(out.get("note", ""))[:2000],
        })


if __name__ == "__main__":
    main()
