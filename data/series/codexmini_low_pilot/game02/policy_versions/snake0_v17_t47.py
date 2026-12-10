import math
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


def neighbors(pos):
    for delta in DIRECTIONS.values():
        yield add(pos, delta)


def flood_fill(start, blocked, width, height, limit=None):
    queue = deque([start])
    seen = {start}
    while queue:
        pos = queue.popleft()
        if limit is not None and len(seen) >= limit:
            return len(seen)
        for nxt in neighbors(pos):
            if (
                in_bounds(nxt, width, height)
                and nxt not in seen
                and nxt not in blocked
            ):
                seen.add(nxt)
                queue.append(nxt)
    return len(seen)


def bfs(start, targets, blocked, width, height, max_steps=None):
    queue = deque([(start, 0)])
    seen = {start}
    target_set = set(targets)
    while queue:
        pos, dist = queue.popleft()
        if pos in target_set:
            return dist
        if max_steps is not None and dist >= max_steps:
            continue
        for nxt in neighbors(pos):
            if (
                in_bounds(nxt, width, height)
                and nxt not in seen
                and nxt not in blocked
            ):
                seen.add(nxt)
                queue.append((nxt, dist + 1))
    return None


def evaluate_direction(
    direction,
    you_head,
    you_tail,
    opponent_head,
    apples,
    blocked,
    width,
    height,
    prev_move,
):
    delta = DIRECTIONS[direction]
    next_head = add(you_head, delta)
    if not in_bounds(next_head, width, height):
        return None

    blocked_next = set(blocked)
    eats = next_head in apples
    if not eats and you_tail in blocked_next:
        blocked_next.remove(you_tail)

    if next_head in blocked_next:
        return None
    blocked_next.add(next_head)

    # Area control
    my_area = flood_fill(next_head, blocked_next, width, height, limit=50)
    opp_area = flood_fill(opponent_head, blocked_next, width, height, limit=50)
    area_advantage = my_area - opp_area

    # Apple chasing
    apple_distances = []
    for apple in apples:
        dist = bfs(next_head, [apple], blocked_next, width, height, max_steps=60)
        if dist is not None:
            apple_distances.append(dist)
    apple_distances.sort()
    apple_score = 0
    chase_bonus = 0
    if apple_distances:
        apple_score = 180 / (apple_distances[0] + 1)
        chase_bonus = sum(max(0, 25 - d * 3) for d in apple_distances[:3])
    else:
        chase_bonus = -10
        apple_score = 5

    # Opponent proximity
    opp_dist = bfs(next_head, [opponent_head], blocked_next, width, height, max_steps=10)
    threat = 0
    if opp_dist is not None:
        if opp_dist == 0:
            threat += 400
        elif opp_dist == 1:
            threat += 220
        elif opp_dist == 2:
            threat += 120
        elif opp_dist <= 4:
            threat += 60
        else:
            threat += max(0, 30 - (opp_dist - 4) * 5)

    # Safety
    safety_score = my_area * 0.9
    if not eats and my_area < 10:
        safety_score -= 60
    if flood_fill(next_head, blocked_next, width, height, limit=15) < 10:
        safety_score -= 25

    # Movement preference
    move_bonus = 0
    if prev_move:
        if direction == prev_move:
            move_bonus += 2
        elif direction == REVERSE[prev_move]:
            move_bonus -= 4
        else:
            move_bonus += 1

    score = (
        apple_score
        + chase_bonus * 0.4
        + safety_score * 0.3
        + area_advantage * 1.5
        - threat
        + move_bonus
    )

    tie_breaker = (
        apple_distances[0] if apple_distances else float("inf"),
        my_area,
    )

    return {"direction": direction, "score": score, "tie": tie_breaker}


def move(state, ctx):
    width = state["width"]
    height = state["height"]
    you = state["you"]
    opponent = state["opponent"]
    apples = [tuple(a) for a in state["apples"]]
    you_body = [tuple(p) for p in you["body"]]
    opponent_body = [tuple(p) for p in opponent["body"]]
    you_head = you_body[0]
    you_tail = you_body[-1]
    opponent_head = opponent_body[0]
    prev_move = state.get("move_history", [])
    prev_move = prev_move[-1]["you"] if prev_move else None

    blocked = set(you_body + opponent_body)

    candidates = []
    for direction in DIRECTIONS:
        if prev_move and REVERSE.get(prev_move) == direction:
            continue
        assessment = evaluate_direction(
            direction,
            you_head,
            you_tail,
            opponent_head,
            apples,
            blocked,
            width,
            height,
            prev_move,
        )
        if assessment:
            candidates.append(assessment)

    if not candidates:
        for direction in DIRECTIONS:
            nxt = add(you_head, DIRECTIONS[direction])
            if in_bounds(nxt, width, height) and nxt not in blocked:
                return direction
        return "UP"

    candidates.sort(key=lambda mv: (mv["score"],) + mv["tie"], reverse=True)
    return candidates[0]["direction"]
