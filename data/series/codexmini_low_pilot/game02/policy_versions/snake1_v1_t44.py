import random
from collections import deque
from typing import Dict, List, Optional, Tuple

DIRECTIONS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}

OPPOSITE = {
    "UP": "DOWN",
    "DOWN": "UP",
    "LEFT": "RIGHT",
    "RIGHT": "LEFT",
}


def add(pos: Tuple[int, int], delta: Tuple[int, int]) -> Tuple[int, int]:
    return pos[0] + delta[0], pos[1] + delta[1]


def in_bounds(pos: Tuple[int, int], width: int, height: int) -> bool:
    return 0 <= pos[0] < width and 0 <= pos[1] < height


def bfs_to_targets(
    start: Tuple[int, int],
    targets: List[Tuple[int, int]],
    occupied: set,
    width: int,
    height: int,
) -> Tuple[int, Optional[List[Tuple[int, int]]]]:
    """
    BFS to find shortest path from start to any target.
    Returns (distance, path including start).
    If no target reachable, returns (999, None).
    """
    queue = deque([(start, [start])])
    visited = {start}
    target_set = set(targets)
    while queue:
        pos, path = queue.popleft()
        if pos in target_set:
            return len(path) - 1, path
        for delta in DIRECTIONS.values():
            nxt = add(pos, delta)
            if not in_bounds(nxt, width, height):
                continue
            if nxt in occupied or nxt in visited:
                continue
            visited.add(nxt)
            queue.append((nxt, path + [nxt]))
    return 999, None


def flood_area(
    start: Tuple[int, int],
    occupied: set,
    width: int,
    height: int,
) -> int:
    """
    Count reachable cells using flood fill without crossing occupied.
    """
    queue = deque([start])
    visited = {start}
    area = 0
    while queue:
        pos = queue.popleft()
        area += 1
        for delta in DIRECTIONS.values():
            nxt = add(pos, delta)
            if not in_bounds(nxt, width, height):
                continue
            if nxt in occupied or nxt in visited:
                continue
            visited.add(nxt)
            queue.append(nxt)
    return area


def move(state: Dict, ctx) -> str:
    head = tuple(state["you"]["body"][0])
    body = [tuple(cell) for cell in state["you"]["body"]]
    body_set = set(body)
    opponent_body = [tuple(cell) for cell in state["opponent"]["body"]]
    opponent_set = set(opponent_body)
    width = state["width"]
    height = state["height"]
    apples = [tuple(a) for a in state["apples"]]
    last_move = state["move_history"][-1]["you"] if state["move_history"] else None

    occupied = body_set.union(opponent_set)

    candidates: List[Tuple[str, Tuple[int, int]]] = []
    for direction, delta in DIRECTIONS.items():
        if last_move and OPPOSITE.get(direction) == last_move:
            continue
        nxt = add(head, delta)
        if not in_bounds(nxt, width, height):
            continue
        if nxt in occupied:
            continue
        candidates.append((direction, nxt))

    if not candidates:
        # No safe move? return any legal direction to avoid immediate death
        for direction, delta in DIRECTIONS.items():
            nxt = add(head, delta)
            if in_bounds(nxt, width, height):
                return direction
        return "UP"

    best_move = None
    best_score = (999, -1, 0.0)

    tail = body[-1]
    for direction, nxt in candidates:
        # simulate occupied set after move
        step_occupied = occupied.copy()
        ate_apple = nxt in apples
        if not ate_apple:
            step_occupied.discard(tail)
        step_occupied.add(nxt)

        dist_to_apple, _ = bfs_to_targets(nxt, apples, step_occupied, width, height)
        area = flood_area(nxt, step_occupied, width, height)
        score = (dist_to_apple, -area, random.random())
        if best_move is None or score < best_score:
            best_move = direction
            best_score = score

    if best_score[0] < 999:
        return best_move  # there is reachable apple

    # No reachable apple; follow tail (safe space) as fallback
    tail_pos = body[-1]
    tail_targets = [tail_pos]
    fallback_move = None
    shortest = 999
    for direction, nxt in candidates:
        step_occupied = occupied.copy()
        step_occupied.discard(tail)
        step_occupied.add(nxt)
        dist_to_tail, path = bfs_to_targets(nxt, tail_targets, step_occupied, width, height)
        if path and dist_to_tail < shortest:
            shortest = dist_to_tail
            fallback_move = direction

    if fallback_move:
        return fallback_move

    return best_move if best_move else random.choice(list(DIRECTIONS.keys()))
