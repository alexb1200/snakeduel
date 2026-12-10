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


def flood_fill(start, blocked, width, height, limit=None):
    queue = deque([start])
    seen = {start}
    while queue:
        pos = queue.popleft()
        if limit is not None and len(seen) >= limit:
            return len(seen)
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


def bfs(start, targets, blocked, width, height, max_search=None):
    queue = deque([(start, 0)])
    seen = {start}
    target_set = set(targets)
    while queue:
        pos, dist = queue.popleft()
        if pos in target_set:
            return dist
        if max_search is not None and dist >= max_search:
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


def accessible_apples(head, apples, blocked, width, height):
    distances = []
    for apple in apples:
        dist = bfs(head, [apple], blocked, width, height, max_search=50)
        if dist is not None:
            distances.append(dist)
    distances.sort()
    return distances


def tail_distance(head, tail, blocked, width, height):
    return bfs(head, [tail], blocked, width, height, max_search=50)


def assess_direction(
    direction,
    you_head,
    you_tail,
    opponent_head,
    opponent_tail,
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

    blocked_after = set(blocked)
    eats_apple = next_head in apples
    if not eats_apple and you_tail in blocked_after:
        blocked_after.remove(you_tail)

    if next_head in blocked_after:
        return None
    blocked_after.add(next_head)

    apple_distances = accessible_apples(next_head, apples, blocked_after, width, height)
    apple_score = 0
    apple_pressure = 0
    if apple_distances:
        apple_score = 200 / (apple_distances[0] + 1)
        apple_pressure = sum(max(0, 30 - dist * 2) for dist in apple_distances[:4])
    else:
        apple_score = 8
        apple_pressure = -3

    my_access = flood_fill(next_head, blocked_after, width, height)
    tail_support = flood_fill(you_tail, blocked_after, width, height) if you_tail not in blocked_after else 0
    opponent_forward = flood_fill(opponent_head, blocked_after, width, height)
    area_pressure = my_access - opponent_forward

    proximity_penalty = 0
    dist_to_opponent = bfs(next_head, [opponent_head], blocked_after, width, height, max_search=10)
    if dist_to_opponent is not None:
        if dist_to_opponent == 0:
            proximity_penalty += 300
        elif dist_to_opponent == 1:
            proximity_penalty += 180
        elif dist_to_opponent == 2:
            proximity_penalty += 90
        else:
            proximity_penalty += max(0, 40 - dist_to_opponent * 6)

    trap_penalty = 0
    if my_access < 14:
        trap_penalty += 30
    if flood_fill(next_head, blocked_after, width, height, limit=10) < 10:
        trap_penalty += 25

    tail_chase_bonus = 0
    if my_access < 20 and tail_distance(next_head, you_tail, blocked_after, width, height) is not None:
        dist_tail = tail_distance(next_head, you_tail, blocked_after, width, height)
        tail_chase_bonus += max(0, 15 - dist_tail) * 0.6

    sideways_bonus = 0
    if prev_move and direction != prev_move and direction != REVERSE.get(prev_move):
        sideways_bonus += 2

    score = (
        apple_score * 3.0
        - apple_pressure * 1.0
        - trap_penalty
        - proximity_penalty
        - max(0, 45 - my_access) * 0.6
        + area_pressure * 1.4
        + sideways_bonus
        + tail_support * 0.15
        + tail_chase_bonus
    )

    tie_breaker = (
        apple_distances[0] if apple_distances else float("inf"),
        -my_access,
        -tail_support,
    )

    return {
        "direction": direction,
        "score": score,
        "tie": tie_breaker,
    }


def move(state, ctx):
    width = state["width"]
    height = state["height"]
    you = state["you"]
    opponent = state["opponent"]

    you_body = [tuple(p) for p in you["body"]]
    opponent_body = [tuple(p) for p in opponent["body"]]
    you_head = you_body[0]
    you_tail = you_body[-1]
    opponent_head = opponent_body[0]
    opponent_tail = opponent_body[-1]
    apples = [tuple(a) for a in state["apples"]]

    history = state.get("move_history", [])
    prev_move = history[-1]["you"] if history else None

    base_blocked = set(you_body + opponent_body)

    candidates = []
    for direction in DIRECTIONS:
        if prev_move and REVERSE.get(prev_move) == direction:
            continue
        assessed = assess_direction(
            direction,
            you_head,
            you_tail,
            opponent_head,
            opponent_tail,
            apples,
            base_blocked,
            width,
            height,
            prev_move,
        )
        if assessed:
            candidates.append(assessed)

    if not candidates:
        fallback = []
        for direction in DIRECTIONS:
            nxt = add(you_head, DIRECTIONS[direction])
            if in_bounds(nxt, width, height) and nxt not in base_blocked:
                fallback.append(direction)
        if fallback:
            return random.choice(fallback)
        return random.choice(list(DIRECTIONS.keys()))

    candidates.sort(key=lambda mv: (mv["score"],) + mv["tie"], reverse=True)
    return candidates[0]["direction"]
