import collections
import math
from typing import Dict, List, Tuple

Direction = str
Point = Tuple[int, int]

DIRECTIONS: Dict[Direction, Point] = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}


def add(p: Point, delta: Point) -> Point:
    return p[0] + delta[0], p[1] + delta[1]


def in_bounds(pos: Point, width: int, height: int) -> bool:
    x, y = pos
    return 0 <= x < width and 0 <= y < height


def neighbors(pos: Point, width: int, height: int):
    for direction, delta in DIRECTIONS.items():
        nxt = add(pos, delta)
        if in_bounds(nxt, width, height):
            yield nxt, direction


def bfs_distance(start: Point, goals: set[Point], blocked: set[Point], width: int, height: int):
    queue = collections.deque([(start, 0)])
    seen = {start}
    while queue:
        current, dist = queue.popleft()
        if current in goals:
            return dist
        for nxt, _ in neighbors(current, width, height):
            if nxt in seen or nxt in blocked:
                continue
            seen.add(nxt)
            queue.append((nxt, dist + 1))
    return None


def flood_space(start: Point, blocked: set[Point], width: int, height: int, limit: int | None = None):
    queue = collections.deque([start])
    seen = {start}
    count = 0
    while queue:
        pos = queue.popleft()
        count += 1
        if limit is not None and count >= limit:
            return count
        for nxt, _ in neighbors(pos, width, height):
            if nxt in seen or nxt in blocked:
                continue
            seen.add(nxt)
            queue.append(nxt)
    return count


def move(state: dict, ctx) -> str:
    width = state["width"]
    height = state["height"]
    head = tuple(state["you"]["body"][0])
    my_body = [tuple(p) for p in state["you"]["body"]]
    opp_body = [tuple(p) for p in state["opponent"]["body"]]
    apples = [tuple(p) for p in state["apples"]]
    neck = my_body[1] if len(my_body) >= 2 else None
    tail = my_body[-1] if my_body else None

    occupied = set(my_body + opp_body)
    opponent_head = tuple(opp_body[0]) if opp_body else None
    opponent_adjacent = set()
    if opponent_head:
        for nxt, _ in neighbors(opponent_head, width, height):
            opponent_adjacent.add(nxt)

    move_scores: List[Tuple[float, Direction]] = []
    apple_set = set(apples)

    for nxt, direction in neighbors(head, width, height):
        if nxt == neck:
            continue
        if nxt in occupied:
            if tail and nxt == tail and nxt not in apples:
                pass
            else:
                continue

        blocked = occupied.copy()
        blocked.add(nxt)
        if tail and nxt != tail:
            blocked.discard(tail)

        score = 0.0

        space = flood_space(nxt, blocked, width, height, limit=len(my_body) + 20)
        score += space * 1.8

        apple_dist = bfs_distance(nxt, apple_set, blocked, width, height)
        if apple_dist is not None:
            score += max(30 - apple_dist, 0) * 5
            score += 60 / (1 + apple_dist)

        if nxt in opponent_adjacent:
            score -= 120

        if opponent_head:
            opp_dist = bfs_distance(nxt, {opponent_head}, blocked, width, height)
            if opp_dist is not None:
                if opp_dist == 0:
                    score -= 500
                else:
                    score -= max(0, 5 - opp_dist) * 25

        score += math.sin(len(apples) + score) * 0.5

        move_scores.append((score, direction))

    if not move_scores:
        for nxt, direction in neighbors(head, width, height):
            if nxt == neck:
                continue
            move_scores.append((0.0, direction))
        if not move_scores:
            return "UP"

    move_scores.sort(key=lambda x: (-x[0], x[1]))
    return move_scores[0][1]
