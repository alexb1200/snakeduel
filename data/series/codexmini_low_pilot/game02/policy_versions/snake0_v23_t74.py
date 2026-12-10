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


def lookahead_survivability(direction, you_head, you_body, opponent_body, apples, width, height):
    delta = DIRECTIONS[direction]
    first_head = add(you_head, delta)
    if not in_bounds(first_head, width, height):
        return -1
    blocked = set(you_body + opponent_body)
    body_future = deque(you_body)
    body_future.appendleft(first_head)
    if first_head not in apples:
        body_future.pop()
    else:
        blocked.remove(body_future[-1])
    space = flood_fill_size(first_head, blocked, width, height, limit=30)
    return space


def evaluate_move(
    direction,
    you_head,
    you_body,
    opponent_body,
    apples,
    width,
    height,
    prev_move,
):
    delta = DIRECTIONS[direction]
    next_head = add(you_head, delta)

    if not in_bounds(next_head, width, height):
        return None

    blocked = set(you_body + opponent_body)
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

    survival = lookahead_survivability(
        direction, you_head, you_body, opponent_body, apples, width, height
    )

    score = 0.0
    if apple_dist is not None:
        score += 120 / (apple_dist + 1)
        if apple_dist <= 3:
            score += 25
        if apple_dist <= 1:
            score += 10
    else:
        score -= 5

    score += area * 0.4

    if survival >= 0:
        score += min(10, survival) * 2
    else:
        score -= 100

    if prev_move:
        if direction == prev_move:
            score += 4
        elif direction == REVERSE.get(prev_move):
            score -= 8
        else:
            score += 1

    tie = (
        apple_dist if apple_dist is not None else float("inf"),
        -area,
    )
    return {"direction": direction, "score": score, "tie": tie}


def move(state, ctx):
    width = state["width"]
    height = state["height"]
    you = state["you"]
    opponent = state["opponent"]
    you_body = [tuple(p) for p in you["body"]]
    you_head = you_body[0]
    opponent_body = [tuple(p) for p in opponent["body"]]
    apples = [tuple(a) for a in state["apples"]]
    history = state.get("move_history", [])
    prev_move = history[-1]["you"] if history else None

    valid_moves = []
    for direction in DIRECTIONS:
        if prev_move and direction == REVERSE.get(prev_move):
            continue
        assessment = evaluate_move(
            direction,
            you_head,
            you_body,
            opponent_body,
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
