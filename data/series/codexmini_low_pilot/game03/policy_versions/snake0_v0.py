import collections
import math
from typing import Dict, List, Tuple, Set

DIRS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}


def add(p: Tuple[int, int], d: Tuple[int, int]) -> Tuple[int, int]:
    return (p[0] + d[0], p[1] + d[1])


def in_bounds(pos: Tuple[int, int], width: int, height: int) -> bool:
    return 0 <= pos[0] < width and 0 <= pos[1] < height


def manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def reachable_space(start: Tuple[int, int], width: int, height: int, blocked: Set[Tuple[int, int]]) -> int:
    queue = collections.deque([start])
    seen = {start}
    while queue:
        cur = queue.popleft()
        for delta in DIRS.values():
            nxt = add(cur, delta)
            if nxt in seen or nxt in blocked:
                continue
            if in_bounds(nxt, width, height):
                seen.add(nxt)
                queue.append(nxt)
    return len(seen)


def move(state: Dict, ctx) -> str:
    width = state["width"]
    height = state["height"]
    you = state["you"]
    head = tuple(you["body"][0])
    apples = [tuple(a) for a in state["apples"]]
    if not apples:
        apples = [(width // 2, height // 2)]

    own_body = set(tuple(p) for p in you["body"])
    opponent = state["opponent"]
    opponent_body = set(tuple(p) for p in opponent.get("body", []))
    blocked = own_body.union(opponent_body)

    banned = None
    if len(you["body"]) > 1:
        neck = tuple(you["body"][1])
        dx = neck[0] - head[0]
        dy = neck[1] - head[1]
        for name, delta in DIRS.items():
            if delta == (dx, dy):
                banned = name
                break

    candidates: List[Tuple[str, Tuple[int, int]]] = []
    for name, delta in DIRS.items():
        if name == banned:
            continue
        nxt = add(head, delta)
        if not in_bounds(nxt, width, height):
            continue
        tail = tuple(you["body"][-1])
        tail_safe = nxt not in own_body or nxt == tail
        opp_tail_safe = opponent_body and nxt == tuple(opponent["body"][-1])
        if not tail_safe and not opp_tail_safe:
            continue
        candidates.append((name, nxt))

    if not candidates:
        for name, delta in DIRS.items():
            nxt = add(head, delta)
            if not in_bounds(nxt, width, height):
                continue
            candidates.append((name, nxt))
        if not candidates:
            return "UP"

    best_move = None
    best_score = -math.inf
    tail_pos = tuple(you["body"][-1])
    for name, nxt in candidates:
        dist = min(manhattan(nxt, apple) for apple in apples)
        future_blocked = set(blocked)
        future_blocked.discard(tail_pos)
        future_blocked.add(nxt)
        area = reachable_space(nxt, width, height, future_blocked)
        score = -dist + 0.05 * area
        opp_head = tuple(opponent["body"][0]) if opponent.get("body") else None
        if opp_head:
            head_dist = manhattan(nxt, opp_head)
            if head_dist < 3:
                score -= (10 - head_dist) * 0.2
        if score > best_score:
            best_score = score
            best_move = name

    return best_move or candidates[0][0]
