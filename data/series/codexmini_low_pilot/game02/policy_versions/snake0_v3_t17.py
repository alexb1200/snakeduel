import random
from collections import deque

DIRECTIONS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}


def add(pos, delta):
    return pos[0] + delta[0], pos[1] + delta[1]


def in_bounds(pos, width, height):
    return 0 <= pos[0] < width and 0 <= pos[1] < height


def tail_will_vacate(snake):
    return snake["score"] == len(snake["body"]) - 1


def flood_fill(start, blocked, width, height):
    queue = deque([start])
    seen = {start}
    while queue:
        pos = queue.popleft()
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
    opponent_head = tuple(opponent_body[0])

    you_tail = you_body[-1]
    opponent_tail = opponent_body[-1]

    history = state.get("move_history", [])
    prev_move = history[-1]["you"] if history else None

    base_blocked = set(you_body + opponent_body)

    opponent_moves = opponent_next_heads(opponent, width, height)
    opponent_threat_cells = set(opponent_moves)

    candidates = []

    for direction, delta in DIRECTIONS.items():
        if prev_move and direction == {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"}[prev_move]:
            continue
        nxt = add(you_head, delta)
        if not in_bounds(nxt, width, height):
            continue

        blocked = set(base_blocked)

        eats = nxt in apple_set
        if you_tail not in blocked:
            pass
        else:
            if not eats and tail_will_vacate(you):
                blocked.discard(you_tail)
        if nxt in blocked:
            continue

        blocked_after = set(blocked)
        blocked_after.add(nxt)

        distance = bfs_distance(nxt, apples, blocked_after, width, height)
        area = flood_fill(nxt, blocked_after, width, height)

        hostile = nxt in opponent_threat_cells
        kill_risk = 1 if hostile else 0
        head_to_head_penalty = 0
        if hostile and opponent["score"] >= you["score"]:
            head_to_head_penalty = 3

        apple_bonus = 0
        if distance is not None:
            apple_bonus = max(0, 10 - distance)
        elif apples:
            apple_bonus = -5

        score = (
            1000 * head_to_head_penalty + 100 * kill_risk - apple_bonus - area,
            distance if distance is not None else 999,
            -area,
            random.random(),
        )
        candidates.append((score, direction))

    if candidates:
        candidates.sort()
        return candidates[0][1]

    # fallback
    for direction, delta in DIRECTIONS.items():
        nxt = add(you_head, delta)
        if not in_bounds(nxt, width, height):
            continue
        if nxt not in base_blocked:
            return direction

    return random.choice(list(DIRECTIONS.keys()))
