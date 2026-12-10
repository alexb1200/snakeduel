"""Policy the MockClient returns. Exercises every harness path:
ctx.llm on turn 5, a revise request on turn 10, a file in the workspace."""

import json
from collections import deque
from pathlib import Path

D = {"UP": (0, 1), "DOWN": (0, -1), "LEFT": (-1, 0), "RIGHT": (1, 0)}


def move(state, ctx):
    w, h = state["width"], state["height"]
    me = [tuple(c) for c in state["you"]["body"]]
    op = [tuple(c) for c in state["opponent"]["body"]] if state["opponent"]["alive"] else []
    blocked = set(me[:-1]) | set(op)
    apples = {tuple(a) for a in state["apples"]}
    head = me[0]
    note = ""
    if state["turn"] == 5:
        note = "llm said: " + ctx.llm("one word: which direction?", max_tokens=20)[:40]
    mem = Path("memory.json")
    seen = json.loads(mem.read_text()) if mem.exists() else {"turns": 0}
    seen["turns"] += 1
    mem.write_text(json.dumps(seen))
    best = None
    for d, (dx, dy) in D.items():
        n = (head[0] + dx, head[1] + dy)
        if not (0 <= n[0] < w and 0 <= n[1] < h) or n in blocked:
            continue
        dist = _bfs(n, apples, blocked | {head}, w, h)
        if best is None or dist < best[0]:
            best = (dist, d)
    mv = best[1] if best else "UP"
    return {"move": mv, "revise": state["turn"] == 10, "note": note or f"turns seen {seen['turns']}"}


def _bfs(s, targets, blocked, w, h):
    if s in targets:
        return 0
    q, seen = deque([(s, 0)]), {s}
    while q:
        c, k = q.popleft()
        for dx, dy in D.values():
            n = (c[0] + dx, c[1] + dy)
            if 0 <= n[0] < w and 0 <= n[1] < h and n not in seen and n not in blocked:
                if n in targets:
                    return k + 1
                seen.add(n)
                q.append((n, k + 1))
    return 999
