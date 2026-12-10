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
    max_area = 0
    max_tail = 0

    for direction, delta in DIRECTIONS.items():
        if prev_move and direction == REVERSE.get(prev_move):
            continue
        next_head = add(you_head, delta)
        if not in_bounds(next_head, width, height):
            continue

        eats = next_head in apple_set
        blocked = set(base_blocked)
        if not eats:
            blocked.discard(you_tail)
        if next_head in blocked:
            continue

        blocked_after = set(blocked)
        blocked_after.add(next_head)

        dist_to_apple = bfs_distance(next_head, apples, blocked_after, width, height)
        if dist_to_apple is None:
            apple_score = 200  # discourage moves that isolate us from apples
        else:
            apple_score = dist_to_apple * 8
            if dist_to_apple == 0:
                apple_score = -40  # immediate reward

        area = flood_fill(next_head, blocked_after, width, height)
        max_area = max(max_area, area)

        tail_support = 0
        if you_tail not in blocked_after:
            tail_support = flood_fill(you_tail, blocked_after, width, height)
            max_tail = max(max_tail, tail_support)

        opponent_area = flood_fill(opponent_head, blocked, width, height)

        dist_to_opponent = bfs_distance(
            next_head, [opponent_head], blocked_after, width, height, max_search=4
        )
        proximity_penalty = 0
        if dist_to_opponent is not None:
            if dist_to_opponent == 0:
                proximity_penalty += 300
            elif dist_to_opponent == 1:
                proximity_penalty += 120
            elif dist_to_opponent == 2:
                proximity_penalty += 40
            else:
                proximity_penalty += max(0, 10 - dist_to_opponent * 2)

        head_on_collision = next_head == opponent_head
        if head_on_collision:
            proximity_penalty += 200

        tail_chase_bonus = 0
        if opponent_body[-1] not in base_blocked:
            tail_dist = bfs_distance(next_head, [opponent_body[-1]], blocked_after, width, height, max_search=10)
            if tail_dist is not None and tail_dist <= 3:
                tail_chase_bonus = -tail_dist * 5

        moves.append(
            {
                "direction": direction,
                "apple_score": apple_score,
                "area": area,
                "opponent_area": opponent_area,
                "proximity_penalty": proximity_penalty,
                "tail_support": tail_support,
                "tail_bonus": tail_chase_bonus,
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

    area_norm = max_area or 1
    tail_norm = max_tail or 1

    best_move = None
    best_score = float("inf")

    for mv in moves:
        area_penalty = (area_norm - mv["area"]) * 1.7
        tail_penalty = (tail_norm - mv["tail_support"]) * 0.4
        score = (
            mv["apple_score"]
            + area_penalty
            + tail_penalty
            + mv["proximity_penalty"]
            + mv["tail_bonus"]
        )
        if score < best_score:
            best_score = score
            best_move = mv["direction"]

    return best_move
