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
    return pos[0] + delta[0], pos[1] + delta[1]


def in_bounds(pos, width, height):
    return 0 <= pos[0] < width and 0 <= pos[1] < height


def flood_fill_size(start, blocked, width, height, limit=None):
    queue = deque([start])
    seen = {start}
    while queue:
        pos = queue.popleft()
        if limit is not None and len(seen) >= limit:
            break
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


def shortest_apple_distance(start, apples, blocked, width, height, max_depth=100):
    queue = deque([(start, 0)])
    seen = {start}
    apples_set = {tuple(a) for a in apples}
    while queue:
        pos, dist = queue.popleft()
        if pos in apples_set:
            return dist
        if dist >= max_depth:
            continue
        for delta in DIRECTIONS.values():
            nxt = add(pos, delta)
            if (
                in_bounds(nxt, width, height)
                and nxt not in seen
                and nxt not in blocked
            ):
                seen.add(nxt)
                queue.append((nxt, dist + 1))
    return None


def evaluate_move(
    direction,
    you_head,
    you_body,
    opponent_head,
    apples,
    width,
    height,
    prev_move,
):
    delta = DIRECTIONS[direction]
    next_head = add(you_head, delta)
    blocked = set(you_body + [opponent_head])
    if you_body:
        blocked.update(you_body)
    if len(you_body) > 1:
        blocked.discard(you_body[-1])
    if next_head in blocked:
        return None

    area = flood_fill_size(next_head, blocked, width, height, limit=400)
    apple_dist = shortest_apple_distance(
        next_head, apples, blocked, width, height
    )
    score = 0.0
    if apple_dist is not None:
        score += 100 / (apple_dist + 1)
        if apple_dist <= 3:
            score += 15
    else:
        score -= 5

    score += area * 0.35

    dist_to_opponent = abs(next_head[0] - opponent_head[0]) + abs(
        next_head[1] - opponent_head[1]
    )
    if dist_to_opponent <= 1:
        score -= 50
    elif dist_to_opponent <= 3:
        score -= 15
    else:
        score += min(5, (dist_to_opponent - 3))

    if prev_move:
        if direction == prev_move:
            score += 3
        elif direction == REVERSE.get(prev_move):
            score -= 6
        else:
            score += 1

    tie = (apple_dist if apple_dist is not None else float("inf"), -area)
    return {"direction": direction, "score": score, "tie": tie}


def move(state, ctx):
    width = state["width"]
    height = state["height"]
    you = state["you"]
    opponent = state["opponent"]
    you_body = [tuple(p) for p in you["body"]]
    you_head = you_body[0]
    opponent_head = tuple(opponent["body"][0])
    apples = [tuple(a) for a in state["apples"]]
    history = state.get("move_history", [])
    prev_move = history[-1]["you"] if history else None

    valid_moves = []
    for direction in DIRECTIONS:
        if prev_move and direction == REVERSE.get(prev_move):
            continue
        nxt = add(you_head, DIRECTIONS[direction])
        if not in_bounds(nxt, width, height):
            continue
        if len(you_body) > 1 and nxt == you_body[-1]:
            pass
        assessment = evaluate_move(
            direction,
            you_head,
            you_body,
            opponent_head,
            apples,
            width,
            height,
            prev_move,
        )
        if assessment:
            valid_moves.append(assessment)

    if not valid_moves:
        for direction in DIRECTIONS:
            nxt = add(you_head, DIRECTIONS[direction])
            if in_bounds(nxt, width, height):
                return direction
        return "UP"

    valid_moves.sort(
        key=lambda entry: (entry["score"], entry["tie"][0], entry["tie"][1]),
        reverse=True,
    )
    return valid_moves[0]["direction"]
