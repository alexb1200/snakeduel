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


def bfs_distance(start, targets, blocked, width, height, max_search=None):
    if not targets:
        return None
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


def is_trap(next_head, blocked, width, height, depth_limit=50):
    return flood_fill(next_head, blocked, width, height, limit=depth_limit) < 12


def score_move(
    direction,
    you_head,
    you_tail,
    opponent_head,
    apples,
    base_blocked,
    width,
    height,
    prev_move,
):
    blocked = set(base_blocked)
    delta = DIRECTIONS[direction]
    next_head = add(you_head, delta)
    if not in_bounds(next_head, width, height):
        return None
    eats_apple = next_head in apples
    if not eats_apple:
        blocked.discard(you_tail)
    if next_head in blocked:
        return None

    blocked_after = set(blocked)
    blocked_after.add(next_head)

    apple_dist = bfs_distance(next_head, apples, blocked_after, width, height)
    if apple_dist is None:
        apple_score = 300
    else:
        apple_score = apple_dist * 20

    apple_urgency = 0
    if apple_dist is not None:
        apple_urgency = max(0, 80 - apple_dist * 10)

    area = flood_fill(next_head, blocked_after, width, height)
    tail_support = 0
    if you_tail not in blocked_after:
        tail_support = flood_fill(you_tail, blocked_after, width, height)

    opponent_area = flood_fill(opponent_head, blocked, width, height)
    area_pressure = max(0, opponent_area - area)

    opponent_head_dist = bfs_distance(
        next_head, [opponent_head], blocked_after, width, height, max_search=10
    )
    proximity_penalty = 0
    if opponent_head_dist is not None:
        if opponent_head_dist == 0:
            proximity_penalty += 400
        elif opponent_head_dist == 1:
            proximity_penalty += 220
        elif opponent_head_dist == 2:
            proximity_penalty += 120
        else:
            proximity_penalty += max(0, 40 - opponent_head_dist * 4)

    trap_penalty = 0
    if is_trap(next_head, blocked_after, width, height):
        trap_penalty += 80
    if opponent_area > area and area < 15:
        trap_penalty += 25

    move_score = (
        apple_score * 0.9
        - apple_urgency * 2.5
        + (100 - area) * 0.4
        - tail_support * 0.25
        + area_pressure * 1.1
        + proximity_penalty
        + trap_penalty
    )

    # Tie-breaker info
    tie_breaker = (
        apple_dist if apple_dist is not None else float("inf"),
        -area,
        -tail_support,
    )

    return {
        "direction": direction,
        "score": move_score,
        "tie": tie_breaker,
        "apple_dist": apple_dist,
        "area": area,
    }


def move(state, ctx):
    width = state["width"]
    height = state["height"]
    you = state["you"]
    opponent = state["opponent"]
    apples = [tuple(a) for a in state["apples"]]

    you_body = [tuple(p) for p in you["body"]]
    opponent_body = [tuple(p) for p in opponent["body"]]
    you_head = you_body[0]
    opponent_head = opponent_body[0]
    you_tail = you_body[-1]
    history = state.get("move_history", [])
    prev_move = history[-1]["you"] if history else None

    base_blocked = set(you_body + opponent_body)

    candidates = []
    for direction in DIRECTIONS:
        if prev_move and direction == REVERSE.get(prev_move):
            continue
        scored = score_move(
            direction,
            you_head,
            you_tail,
            opponent_head,
            apples,
            base_blocked,
            width,
            height,
            prev_move,
        )
        if scored:
            candidates.append(scored)

    if not candidates:
        fallback = []
        for direction in DIRECTIONS:
            next_head = add(you_head, DIRECTIONS[direction])
            if in_bounds(next_head, width, height) and next_head not in base_blocked:
                fallback.append(direction)
        if fallback:
            return random.choice(fallback)
        return random.choice(list(DIRECTIONS.keys()))

    candidates.sort(key=lambda mv: (mv["score"],) + mv["tie"])
    return candidates[0]["direction"]
