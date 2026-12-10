import random
from collections import deque
from typing import Dict, List, Tuple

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


def flood_distance(
    start: Tuple[int, int],
    targets: List[Tuple[int, int]],
    occupied: set,
    width: int,
    height: int,
) -> Tuple[int, int]:
    """
    BFS to compute shortest distance to any target and reachable area size.
    Returns tuple(distance, area_size).
    """
    visited = {start}
    queue = deque([(start, 0)])
    area = 0
    best_dist = None
    while queue:
        pos, dist = queue.popleft()
        area += 1
        if best_dist is None and pos in targets:
            best_dist = dist
        for delta in DIRECTIONS.values():
            nxt = add(pos, delta)
            if not in_bounds(nxt, width, height):
                continue
            if nxt in occupied or nxt in visited:
                continue
            visited.add(nxt)
            queue.append((nxt, dist + 1))
    return best_dist if best_dist is not None else 999, area


def move(state: Dict, ctx) -> str:
    head = tuple(state["you"]["body"][0])
    body = [tuple(cell) for cell in state["you"]["body"]]
    body_set = set(body)
    opponent_body_set = set(tuple(cell) for cell in state["opponent"]["body"])
    width = state["width"]
    height = state["height"]
    apples = [tuple(a) for a in state["apples"]]
    last_move = state["move_history"][-1]["you"] if state["move_history"] else None

    occupied = body_set.union(opponent_body_set)
    possible_moves: List[Tuple[str, Tuple[int, int]]] = []

    for direction, delta in DIRECTIONS.items():
        if last_move and OPPOSITE.get(direction) == last_move:
            continue
        nxt = add(head, delta)
        if not in_bounds(nxt, width, height):
            continue
        if nxt in occupied:
            continue
        possible_moves.append((direction, nxt))

    if not possible_moves:
        # no safe move, try any valid direction to survive as long as possible
        for direction, delta in DIRECTIONS.items():
            nxt = add(head, delta)
            if in_bounds(nxt, width, height):
                return direction
        return "UP"

    best_move = None
    best_score = (999, -1, 0)
    tail = body[-1]
    for direction, nxt in possible_moves:
        step_occupied = occupied.copy()
        if apples and nxt in apples:
            step_occupied = occupied.copy()
        else:
            tail_cell = tuple(tail)
            step_occupied.discard(tail_cell)
        dist, area = flood_distance(nxt, apples, step_occupied, width, height)
        score = (dist, -area, random.random())
        if score < best_score or best_move is None:
            best_score = score
            best_move = direction

    return best_move if best_move else random.choice(list(DIRECTIONS.keys()))
