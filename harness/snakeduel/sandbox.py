"""Harness side of the sandbox: spawn a runner, drive one turn at a time.

Two backends:
- docker: one container per snake, no network, the snake's workspace mounted
  at /ws. The opponent's workspace is not visible. This is the real setting.
- local: a plain subprocess with an emptied environment (no API keys). It does
  not stop a policy from reading the other snake's files, so it is only for
  development with mock models.

The compute clock per move excludes time spent waiting on ctx.llm() calls,
since those are paid for out of the token budget instead.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

RUNNER = Path(__file__).resolve().parent / "runner.py"
# python:3.12-slim for code-writing policies (stdlib only). Trained-network policies need numpy,
# so tournaments that include one set SNAKEDUEL_DOCKER_IMAGE to an image that adds it
# (trainer/Dockerfile.numpy); stdlib policies run unchanged in that image.
DOCKER_IMAGE = os.environ.get("SNAKEDUEL_DOCKER_IMAGE", "python:3.12-slim")
STARTUP_TIMEOUT_S = 60.0

LlmHandler = Callable[[str, int], tuple[str, str | None]]
DOCKER_CMD_TIMEOUT_S = 60
DOCKER_HEALTH_TIMEOUT_S = 20


class DockerUnavailable(RuntimeError):
    """The docker daemon stopped answering. The game result would be wrong,
    so the game is abandoned and the caller decides whether to replay it."""


def docker_healthy() -> bool:
    """True if `docker info` answers within DOCKER_HEALTH_TIMEOUT_S."""
    try:
        r = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], capture_output=True,
                           timeout=DOCKER_HEALTH_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return False
    return r.returncode == 0


@dataclass
class MoveResult:
    """What one turn produced."""

    move: str | None
    revise: bool = False
    note: str = ""
    error: str | None = None
    timed_out: bool = False
    compute_s: float = 0.0
    llm_calls: int = 0


@dataclass
class Sandbox:
    """One live runner process for one snake's policy.py."""

    workspace: Path
    backend: str = "docker"
    proc: subprocess.Popen | None = None
    _q: queue.Queue = field(default_factory=queue.Queue)
    stderr_tail: list[str] = field(default_factory=list)
    # A trained-network entry runs in its own image (torch) with more memory; programs keep these defaults.
    image: str = DOCKER_IMAGE
    memory: str = "512m"

    def __post_init__(self) -> None:
        # cwd is set to the workspace, so a relative path would be resolved twice.
        self.workspace = self.workspace.resolve()

    @property
    def container_name(self) -> str:
        return f"snakeduel-{os.getpid()}-{self.workspace.parent.name}-{self.workspace.name}"

    def _cmd(self) -> list[str]:
        if self.backend == "docker":
            return [
                "docker", "run", "-i", "--rm", "--network", "none", "--name", self.container_name,
                "--memory", self.memory, "--cpus", "1", "--pids-limit", "64",
                "-v", f"{self.workspace.resolve()}:/ws",
                "-v", f"{RUNNER}:/runner.py:ro",
                "-w", "/ws", self.image, "python", "-u", "/runner.py", "/ws/policy.py",
            ]
        if self.backend == "local":
            return [sys.executable, "-u", str(RUNNER), str(self.workspace / "policy.py")]
        raise ValueError(f"unknown backend {self.backend!r}")

    def start(self) -> str | None:
        """Start the runner. Returns None on success or the import error text."""
        env = None
        if self.backend == "local":
            env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "TEMP", "TMP") if k in os.environ}
        self._q = queue.Queue()
        self.proc = subprocess.Popen(
            self._cmd(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            cwd=str(self.workspace), env=env, text=True, encoding="utf-8", bufsize=1,
        )
        # Each pump is bound to this process and this queue, so a killed
        # process's late EOF cannot land in a restarted runner's queue.
        threading.Thread(target=self._pump_out, args=(self.proc, self._q), daemon=True).start()
        threading.Thread(target=self._pump_err, args=(self.proc,), daemon=True).start()
        msg = self._get(STARTUP_TIMEOUT_S)
        if msg is None:
            self.kill()
            if self.backend == "docker" and not docker_healthy():
                raise DockerUnavailable(f"container {self.container_name} did not start and docker info fails")
            return "runner did not start within timeout"
        if msg.get("type") == "error":
            self.kill()
            return msg.get("traceback", "unknown import error")
        if msg.get("type") != "ready":
            self.kill()
            return f"unexpected first message {msg}"
        return None

    @staticmethod
    def _pump_out(proc: subprocess.Popen, q: queue.Queue) -> None:
        assert proc.stdout
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                q.put(json.loads(line))
            except json.JSONDecodeError:
                q.put({"type": "error", "traceback": f"non-JSON on protocol channel: {line[:200]}"})
        q.put({"type": "eof"})

    def _pump_err(self, proc: subprocess.Popen) -> None:
        assert proc.stderr
        for line in proc.stderr:
            self.stderr_tail.append(line.rstrip())
            del self.stderr_tail[:-50]

    def _get(self, timeout: float) -> dict | None:
        try:
            return self._q.get(timeout=max(timeout, 0.001))
        except queue.Empty:
            return None

    def _send(self, obj: dict) -> None:
        assert self.proc and self.proc.stdin
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()

    def turn(self, state: dict, compute_limit_s: float, llm: LlmHandler) -> MoveResult:
        """Send one turn, serve llm requests, return the move.

        On compute timeout the process is killed; the caller restarts it.
        """
        if self.proc is None or self.proc.poll() is not None:
            return MoveResult(move=None, error="runner not running")
        self._send({"type": "turn", "state": state})
        used = 0.0
        calls = 0
        while True:
            t0 = time.monotonic()
            msg = self._get(compute_limit_s - used)
            used += time.monotonic() - t0
            if msg is None:
                self.kill()
                return MoveResult(move=None, timed_out=True, compute_s=used, llm_calls=calls,
                                  error=f"compute limit {compute_limit_s}s exceeded")
            kind = msg.get("type")
            if kind == "llm":
                calls += 1
                text, err = llm(msg.get("prompt", ""), int(msg.get("max_tokens", 800)))
                self._send({"type": "llm_result", "text": text, "error": err})
                continue
            if kind == "move":
                return MoveResult(move=msg["move"], revise=msg["revise"], note=msg["note"],
                                  compute_s=used, llm_calls=calls)
            if kind == "error":
                return MoveResult(move=None, error=msg.get("traceback"), compute_s=used, llm_calls=calls)
            if kind == "eof":
                return MoveResult(move=None, error="runner exited: " + "\n".join(self.stderr_tail[-10:]),
                                  compute_s=used, llm_calls=calls)
            return MoveResult(move=None, error=f"unexpected message {kind}", compute_s=used, llm_calls=calls)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def kill(self) -> None:
        """Stop the runner. For docker, kill the container by name, since
        killing the docker CLI client does not stop the container."""
        proc, self.proc = self.proc, None
        if proc is None:
            return
        hung = False
        if self.backend == "docker":
            try:
                subprocess.run(["docker", "kill", self.container_name], capture_output=True,
                               timeout=DOCKER_CMD_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                hung = True
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=30)
        if hung:
            raise DockerUnavailable(f"docker kill {self.container_name} timed out after {DOCKER_CMD_TIMEOUT_S}s")
