import random
from collections import deque

DIRECTIONS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}
REVERSE = {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"}


def add(pos, delta):
    return (pos[0] + delta[0], pos[1] + delta[1])


def in_bounds(pos, width, height):
    return 0 <= pos[0] < width and 0 <= pos[1] < height


def nearest_apple_distance(start, apples, blocked, width, height, max_steps=400):
    if not apples:
        return None, None
    queue = deque([(start, 0, None)])
    seen = {start}
    apple_set = {tuple(a) for a in apples}
    parents = {start: None}
    while queue:
        pos, dist, first_step = queue.popleft()
        if pos in apple_set:
            return dist, first_step
        if dist >= max_steps:
            continue
        for direction, delta in DIRECTIONS.items():
            nxt = add(pos, delta)
            if (
                in_bounds(nxt, width, height)
                and nxt not in seen
                and nxt not in blocked
            ):
                seen.add(nxt)
                parents[nxt] = pos
                step = first_step or direction
                queue.append((nxt, dist + 1, step))
    return None, None


def reachable_area(start, blocked, width, height, limit=500):
    queue = deque([start])
    seen = {start}
    while queue and len(seen) < limit:
        pos = queue.popleft()
        for delta in DIRECTIONS.values():
            nxt = add(pos, delta)
            if (
                in_bounds(nxt, width, height)
                and nxt not in seen
                and nxt not in blocked
            ):
                seen.add(nxt)
                queue.append(nxt)
    return len(seen)


def move(state, ctx):
    width = state["width"]
    height = state["height"]
    you = state["you"]
    opponent = state["opponent"]
    you_body = [tuple(p) for p in you["body"]]
    you_head = you_body[0]
    opponent_body = [tuple(p) for p in opponent["body"]]
    opponent_head = opponent_body[0]
    apples = [tuple(a) for a in state["apples"]]
    history = state.get("move_history", [])
    prev_move = history[-1]["you"] if history else None

    blocked = set(you_body + opponent_body)
    tail_free = you_body[-1]
    safe_moves = []

    for direction, delta in DIRECTIONS.items():
        if prev_move and direction == REVERSE.get(prev_move):
            continue
        candidate = add(you_head, delta)
        if not in_bounds(candidate, width, height):
            continue
        eating = candidate in apples
        if candidate in blocked and not (candidate == tail_free and not eating):
            continue

        next_blocked = set(blocked)
        next_blocked.add(candidate)
        if candidate == tail_free and not eating:
            next_blocked.discard(tail_free)

        area = reachable_area(candidate, next_blocked, width, height)
        apple_dist, apple_first = nearest_apple_distance(
            candidate, apples, next_blocked, width, height
        )
        head_sep = abs(candidate[0] - opponent_head[0]) + abs(candidate[1] - opponent_head[1])

        score = 0
        score += area * 0.25
        if apple_dist is not None:
            score += 100 / (apple_dist + 1)
            if apple_dist == 0:
                score += 50
        else:
            score -= 15

        if candidate in apples:
            score += 30
        if apple_first == direction:
            score += 10  # prefer move that actually leads to apple immediately
        if you["score"] > opponent["score"]:
            score += max(0, 8 - head_sep)
        else:
            if head_sep <= 1:
                score -= 18
            else:
                score += min(5, head_sep)

        if prev_move == direction:
            score += 4
        elif prev_move and direction == REVERSE.get(prev_move):
            score -= 10

        future_safe = reachable_area(candidate, next_blocked | {opponent_head}, width, height)
        if future_safe < 10:
            score -= 20

        safe_moves.append(
            {
                "direction": direction,
                "score": score,
                "area": area,
                "apple_dist": apple_dist if apple_dist is not None else 999,
                "head_sep": head_sep,
            }
        )

    if not safe_moves:
        for direction, delta in DIRECTIONS.items():
            candidate = add(you_head, delta)
            if in_bounds(candidate, width, height):
                return direction
        return "UP"

    safe_moves.sort(
        key=lambda ent: (
            ent["score"],
            ent["area"],
            -ent["head_sep"],
            -ent["apple_dist"],
        ),
        reverse=True,
    )
    return safe_moves[0]["direction"]
