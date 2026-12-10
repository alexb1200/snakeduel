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
            if in_bounds(nxt, width, height) and nxt not in seen and nxt not in blocked:
                seen.add(nxt)
                queue.append(nxt)
    return len(seen)


def bfs_distance(start, targets, blocked, width, height):
    if not targets:
        return None
    queue = deque([(start, 0)])
    seen = {start}
    target_set = set(targets)
    while queue:
        pos, dist = queue.popleft()
        if pos in target_set:
            return dist
        for delta in DIRECTIONS.values():
            nxt = add(pos, delta)
            if in_bounds(nxt, width, height) and nxt not in seen and nxt not in blocked:
                seen.add(nxt)
                queue.append((nxt, dist + 1))
    return None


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
    you_tail = you_body[-1]
    history = state.get("move_history", [])
    prev_move = history[-1]["you"] if history else None

    base_blocked = set(you_body + opponent_body)
    possible_moves = []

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
            apple_score = -len(apples) * 25
        else:
            apple_score = -max(1, dist_to_apple) * 10
            if dist_to_apple == 0:
                apple_score -= 40

        accessible_area = flood_fill(next_head, blocked_after, width, height)
        opponent_head = tuple(opponent_body[0])
        adjacency_penalty = 0
        if next_head == opponent_head:
            adjacency_penalty += 200
        else:
            for delta2 in DIRECTIONS.values():
                if add(next_head, delta2) == opponent_head:
                    adjacency_penalty += 60
                    break

        tail_support = 0
        if you_tail not in blocked_after:
            tail_support = flood_fill(you_tail, blocked_after, width, height)

        possible_moves.append(
            {
                "direction": direction,
                "apple_score": apple_score,
                "area": accessible_area,
                "penalty": adjacency_penalty,
                "tail_score": tail_support,
            }
        )

    if not possible_moves:
        fallback = []
        for direction, delta in DIRECTIONS.items():
            next_head = add(you_head, delta)
            if in_bounds(next_head, width, height) and next_head not in base_blocked:
                fallback.append(direction)
        if fallback:
            return random.choice(fallback)
        return random.choice(list(DIRECTIONS.keys()))

    max_area = max(m["area"] for m in possible_moves)
    max_tail = max(m["tail_score"] for m in possible_moves)
    best_move = None
    best_score = float("inf")

    for move_info in possible_moves:
        area_penalty = (max_area - move_info["area"]) * 2
        tail_penalty = (max_tail - move_info["tail_score"]) * 0.5
        score = (
            move_info["apple_score"]
            + area_penalty
            + move_info["penalty"]
            + tail_penalty
            + random.random() * 4
        )
        if score < best_score:
            best_score = score
            best_move = move_info["direction"]

    return best_move
