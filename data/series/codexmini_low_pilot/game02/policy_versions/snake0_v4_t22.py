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


def tail_will_vacate(snake):
    return snake["score"] == len(snake["body"]) - 1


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


def opponent_next_heads(opponent, width, height):
    head = tuple(opponent["body"][0])
    body = [tuple(p) for p in opponent["body"]]
    tail = body[-1]
    vacates = tail_will_vacate(opponent)
    blocked = set(body)
    if vacates:
        blocked.discard(tail)
    result = []
    for delta in DIRECTIONS.values():
        nxt = add(head, delta)
        if in_bounds(nxt, width, height) and nxt not in blocked:
            result.append(nxt)
    return result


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
    opponent_tail = opponent_body[-1]

    history = state.get("move_history", [])
    prev_move = history[-1]["you"] if history else None

    base_blocked = set(you_body + opponent_body)

    opponent_moves = opponent_next_heads(opponent, width, height)
    opponent_threat_cells = set(opponent_moves)
    opponent_head = tuple(opponent_body[0])

    length = len(you_body)
    candidates = []

    for direction, delta in DIRECTIONS.items():
        if prev_move and direction == REVERSE.get(prev_move):
            continue
        nxt = add(you_head, delta)
        if not in_bounds(nxt, width, height):
            continue

        blocked = set(base_blocked)

        eats = nxt in apple_set

        if tail_will_vacate(you):
            if you_tail in blocked and not eats:
                blocked.discard(you_tail)

        if nxt in blocked:
            continue

        blocked_after = set(blocked)
        blocked_after.add(nxt)
        if eats:
            new_length = length + 1
        else:
            new_length = length

        area = flood_fill(nxt, blocked_after, width, height, limit=width * height)
        tail_accessible = flood_fill(you_tail, blocked_after, width, height, limit=new_length)

        distance = bfs_distance(nxt, apples, blocked_after, width, height)
        dist_score = distance if distance is not None else max(width, height) + 1

        trap_penalty = 0
        if area < new_length:
            trap_penalty = 50

        opponent_proximity = sum(
            1 for delta2 in DIRECTIONS.values() if add(nxt, delta2) == opponent_head
        )
        risky_head_to_head = 0
        if nxt == opponent_head:
            risky_head_to_head = 200
        elif nxt in opponent_threat_cells:
            risky_head_to_head = 100
        elif opponent_proximity:
            risky_head_to_head = 20

        apple_bonus = 0
        if distance is not None:
            apple_bonus = max(0, 30 - distance * 3)
        elif apples:
            apple_bonus = -10

        score = (
            trap_penalty + risky_head_to_head - apple_bonus - area,
            dist_score,
            -area,
            random.random(),
        )
        candidates.append((score, direction))

    if candidates:
        candidates.sort()
        return candidates[0][1]

    for direction, delta in DIRECTIONS.items():
        nxt = add(you_head, delta)
        if in_bounds(nxt, width, height) and nxt not in base_blocked:
            return direction

    return random.choice(list(DIRECTIONS.keys()))
