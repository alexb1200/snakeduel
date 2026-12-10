import collections
import math
import random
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
        if limit and count >= limit:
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
    my_body = [tuple(xy) for xy in state["you"]["body"]]
    opp_body = [tuple(xy) for xy in state["opponent"]["body"]]
    apples = [tuple(apple) for apple in state["apples"]]
    neck = my_body[1] if len(my_body) >= 2 else None
    tail = my_body[-1] if my_body else None

    occupied = set(my_body + opp_body)

    move_scores: List[Tuple[float, Direction]] = []
    opponent_head = tuple(opp_body[0]) if opp_body else None
    opponent_adjacent = set()
    if opponent_head:
        for nxt, _ in neighbors(opponent_head, width, height):
            opponent_adjacent.add(nxt)

    for nxt, direction in neighbors(head, width, height):
        if nxt == neck:
            continue
        if nxt in occupied:
            # allow moving into tail if it moves (i.e., we don't eat)
            if tail and nxt == tail and nxt not in apples:
                pass
            else:
                continue

        blocked = occupied.copy()
        blocked.add(nxt)
        if tail and nxt != tail:
            blocked.discard(tail)

        space = flood_space(nxt, blocked, width, height, limit=len(my_body) + 15)
        apple_dist = bfs_distance(nxt, set(apples), blocked, width, height)

        score = 0.0
        if apple_dist is not None:
            score += max(30 - apple_dist, 0) * 4
            score += 50 / (1 + apple_dist)
        score += space * 1.5

        if nxt in opponent_adjacent:
            score -= 80
        if opponent_head:
            opp_dist = bfs_distance(nxt, {opponent_head}, blocked, width, height)
            if opp_dist is not None and opp_dist <= 2:
                score -= (3 - opp_dist) * 20

        # prefer moving toward less traveled area when tied
        score += random.random() * 1e-3

        move_scores.append((score, direction))

    if not move_scores:
        # desperate fallback
        for nxt, direction in neighbors(head, width, height):
            if nxt == neck:
                continue
            move_scores.append((0.0, direction))
        if not move_scores:
            return "UP"

    move_scores.sort(key=lambda x: -x[0])
    return move_scores[0][1]
