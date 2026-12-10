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
    return flood_fill(next_head, blocked, width, height, limit=depth_limit) < 8


def move(state, ctx):
    width = state["width"]
    height = state["height"]
    you = state["you"]
    opponent = state["opponent"]
    apples = [tuple(a) for a in state["apples"]]
    apple_set = set(apples)

    you_body = [tuple(p) for p in you["body"]]
    opponent_body = [tuple(p) for p in opponent["body"]]
    you_head = you_body[0]
    opponent_head = opponent_body[0]
    you_tail = you_body[-1]
    history = state.get("move_history", [])
    prev_move = history[-1]["you"] if history else None

    base_blocked = set(you_body + opponent_body)

    moves = []

    for direction, delta in DIRECTIONS.items():
        if prev_move and direction == REVERSE.get(prev_move):
            continue
        next_head = add(you_head, delta)
        if not in_bounds(next_head, width, height):
            continue

        eats_apple = next_head in apple_set
        blocked = set(base_blocked)
        if not eats_apple:
            blocked.discard(you_tail)
        if next_head in blocked:
            continue

        blocked_after = set(blocked)
        blocked_after.add(next_head)

        dist_to_apple = bfs_distance(
            next_head, apples, blocked_after, width, height, max_search=100
        )
        if dist_to_apple is None:
            apple_score = 500
        else:
            apple_score = dist_to_apple * 30
            apple_score = max(apple_score, 5)

        apple_urgency = 0
        if dist_to_apple is not None:
            apple_urgency = max(0, 50 - dist_to_apple * 5)

        area = flood_fill(next_head, blocked_after, width, height)
        tail_support = 0
        if you_tail not in blocked_after:
            tail_support = flood_fill(you_tail, blocked_after, width, height)

        opponent_area = flood_fill(opponent_head, blocked, width, height)
        area_pressure = max(0, opponent_area - area)

        opponent_head_dist = bfs_distance(
            next_head, [opponent_head], blocked_after, width, height, max_search=6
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
        if next_head == opponent_head:
            proximity_penalty += 360

        tail_chase_bonus = 0
        if opponent_body:
            opponent_tail = opponent_body[-1]
            tail_dist = bfs_distance(
                next_head, [opponent_tail], blocked_after, width, height, max_search=12
            )
            if tail_dist is not None:
                tail_chase_bonus = max(0, 35 - tail_dist * 4)

        trap_penalty = 0
        if is_trap(next_head, blocked_after, width, height):
            trap_penalty += 100
        if opponent_area > area and area < 15:
            trap_penalty += 40

        moves.append(
            {
                "direction": direction,
                "apple_score": apple_score,
                "apple_urgency": apple_urgency,
                "area": area,
                "area_pressure": area_pressure,
                "tail_support": tail_support,
                "proximity_penalty": proximity_penalty,
                "tail_bonus": tail_chase_bonus,
                "trap_penalty": trap_penalty,
            }
        )

    if not moves:
        fallback = []
        for direction, delta in DIRECTIONS.items():
            next_head = add(you_head, delta)
            if in_bounds(next_head, width, height) and next_head not in base_blocked:
                fallback.append(direction)
        if fallback:
            return random.choice(fallback)
        return random.choice(list(DIRECTIONS.keys()))

    max_area = max(mv["area"] for mv in moves) or 1
    max_tail = max(mv["tail_support"] for mv in moves) or 1
    max_pressure = max(mv["area_pressure"] for mv in moves) or 1

    best_move = None
    best_score = float("inf")

    for mv in moves:
        normalized_area = (max_area - mv["area"]) / max_area
        normalized_tail = (max_tail - mv["tail_support"]) / max_tail
        normalized_pressure = mv["area_pressure"] / max_pressure if max_pressure else 0

        score = (
            mv["apple_score"] * 0.8
            - mv["apple_urgency"] * 1.5
            + normalized_area * 45
            + normalized_tail * 15
            + normalized_pressure * 20
            + mv["proximity_penalty"]
            - mv["tail_bonus"]
            + mv["trap_penalty"]
        )

        if score < best_score:
            best_score = score
            best_move = mv["direction"]

    return best_move
