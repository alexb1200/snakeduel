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
    you_head = tuple(you_body[0])
    you_tail = you_body[-1]
    opponent_head = tuple(opponent_body[0])
    history = state.get("move_history", [])
    prev_move = history[-1]["you"] if history else None

    base_blocked = set(you_body + opponent_body)
    possible_moves = []

    for direction, delta in DIRECTIONS.items():
        if prev_move and direction == REVERSE.get(prev_move):
            continue
        nxt = add(you_head, delta)
        if not in_bounds(nxt, width, height):
            continue

        blocked = set(base_blocked)
        eats = nxt in apple_set
        if you["score"] == len(you_body) - 1 and you_tail in blocked and not eats:
            blocked.discard(you_tail)
        if nxt in blocked:
            continue

        blocked_after = set(blocked)
        blocked_after.add(nxt)

        dist_to_apple = bfs_distance(nxt, apples, blocked_after, width, height)
        apple_score = 0
        if dist_to_apple is not None:
            apple_score = max(0, 120 - dist_to_apple * 10)
            if dist_to_apple == 0:
                apple_score += 200
        elif apples:
            apple_score = -40

        reachable_area = flood_fill(nxt, blocked_after, width, height)
        area_score = reachable_area * 3

        head_adjacent = sum(1 for delta2 in DIRECTIONS.values() if add(nxt, delta2) == opponent_head)
        opponent_penalty = 0
        if nxt == opponent_head:
            opponent_penalty = 250
        elif head_adjacent:
            opponent_penalty = 60

        tail_reachable = 0
        if you_tail not in blocked_after:
            tail_reachable = flood_fill(you_tail, blocked_after, width, height)
        tail_bonus = tail_reachable * 0.5

        score = (
            -apple_score
            - area_score
            + opponent_penalty
            - tail_bonus
            + random.random() * 5
        )
        possible_moves.append((score, direction))

    if possible_moves:
        possible_moves.sort()
        return possible_moves[0][1]

    fallback = []
    for direction, delta in DIRECTIONS.items():
        nxt = add(you_head, delta)
        if in_bounds(nxt, width, height) and nxt not in base_blocked:
            fallback.append(direction)
    if fallback:
        return random.choice(fallback)
    return random.choice(list(DIRECTIONS.keys()))
