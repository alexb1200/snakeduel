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


def neighbors(pos):
    for delta in DIRECTIONS.values():
        yield add(pos, delta)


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


def simulate_opponent_best_area(opponent_head, opponent_tail, blocked, width, height):
    options = []
    base_blocked = set(blocked)
    for move in DIRECTIONS.values():
        nxt = add(opponent_head, move)
        if not in_bounds(nxt, width, height):
            continue
        if nxt in base_blocked:
            continue
        temp_blocked = set(base_blocked)
        temp_blocked.add(nxt)
        if opponent_tail in temp_blocked:
            temp_blocked.remove(opponent_tail)
        area = flood_fill(nxt, temp_blocked, width, height)
        options.append(area)
    return max(options) if options else 0


def assess_move(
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
):
    delta = DIRECTIONS[direction]
    next_head = add(you_head, delta)
    if not in_bounds(next_head, width, height):
        return None
    eats_apple = next_head in apples

    blocked = set(base_blocked)
    if not eats_apple and you_tail in blocked:
        blocked.remove(you_tail)
    if next_head in blocked:
        return None
    blocked_after = set(blocked)
    blocked_after.add(next_head)

    apple_dist = bfs_distance(next_head, apples, blocked_after, width, height)
    if apple_dist is None:
        apple_score = 300
    else:
        apple_score = apple_dist * 20
    apple_pressure = 0 if apple_dist is None else max(0, 70 - apple_dist * 8)

    my_area = flood_fill(next_head, blocked_after, width, height)
    tail_support = flood_fill(you_tail, blocked_after, width, height) if you_tail not in blocked_after else 0

    opponent_sim_area = simulate_opponent_best_area(
        opponent_head, opponent_tail, blocked, width, height
    )
    area_pressure = opponent_sim_area - my_area

    opponent_dist = bfs_distance(
        next_head,
        [opponent_head],
        blocked_after,
        width,
        height,
        max_search=10,
    )
    proximity_penalty = 0
    if opponent_dist is not None:
        if opponent_dist == 0:
            proximity_penalty += 400
        elif opponent_dist == 1:
            proximity_penalty += 200
        elif opponent_dist == 2:
            proximity_penalty += 120
        else:
            proximity_penalty += max(0, 40 - opponent_dist * 4)

    trap_penalty = 0
    if my_area < 14:
        trap_penalty += 25
    if flood_fill(next_head, blocked_after, width, height, limit=12) < 10:
        trap_penalty += 40

    score = (
        apple_score * 0.85
        - apple_pressure * 3
        + (100 - my_area) * 0.5
        - tail_support * 0.3
        + area_pressure * 1.5
        + proximity_penalty
        + trap_penalty
    )

    tie_breaker = (
        apple_dist if apple_dist is not None else float("inf"),
        -my_area,
        -tail_support,
    )

    return {
        "direction": direction,
        "score": score,
        "area": my_area,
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
    opponent_head = opponent_body[0]
    you_tail = you_body[-1]
    opponent_tail = opponent_body[-1]
    apples = [tuple(a) for a in state["apples"]]

    history = state.get("move_history", [])
    prev_move = history[-1]["you"] if history else None

    base_blocked = set(you_body + opponent_body)

    candidates = []
    for direction in DIRECTIONS:
        if prev_move and direction == REVERSE.get(prev_move):
            continue
        scored = assess_move(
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
