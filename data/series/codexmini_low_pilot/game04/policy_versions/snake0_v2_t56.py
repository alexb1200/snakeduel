import random
from collections import deque

DIRS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}

REVERSE = {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"}


def neighbors(pos, width, height):
    x, y = pos
    for d, (dx, dy) in DIRS.items():
        nx, ny = x + dx, y + dy
        if 0 <= nx < width and 0 <= ny < height:
            yield d, (nx, ny)


def occupied_positions(state, include_tail=True):
    you = [tuple(p) for p in state["you"]["body"]]
    opp = [tuple(p) for p in state["opponent"]["body"]]
    occupied = set()
    if you:
        limit = len(you) if include_tail else len(you) - 1
        if limit > 0:
            occupied.update(you[:limit])
    occupied.update(opp)
    return occupied


def opponent_threats(state):
    opp = state["opponent"]["body"]
    threats = set()
    if opp:
        head = tuple(opp[0])
        threats.add(head)
        for _, nxt in neighbors(head, state["width"], state["height"]):
            threats.add(nxt)
    return threats


def flood_fill_area(start, width, height, occupied, unsafe, limit=800):
    queue = deque([start])
    visited = {start}
    count = 0
    while queue and count < limit:
        current = queue.popleft()
        count += 1
        for _, nxt in neighbors(current, width, height):
            if nxt in visited or nxt in occupied or nxt in unsafe:
                continue
            visited.add(nxt)
            queue.append(nxt)
    return count


def bfs(state, start, goals, occupied, unsafe):
    width = state["width"]
    height = state["height"]
    queue = deque([(start, [])])
    visited = {start}
    while queue:
        pos, path = queue.popleft()
        if pos in goals:
            return path
        for d, nxt in neighbors(pos, width, height):
            if (
                nxt in visited
                or nxt in occupied
                or nxt in unsafe
            ):
                continue
            visited.add(nxt)
            queue.append((nxt, path + [d]))
    return None


def best_safe_move(state, head, occupied, unsafe, opponent_head):
    width = state["width"]
    height = state["height"]
    best_dir = None
    best_value = -float("inf")
    for d, (dx, dy) in DIRS.items():
        nxt = (head[0] + dx, head[1] + dy)
        if (
            not (0 <= nxt[0] < width and 0 <= nxt[1] < height)
            or nxt in occupied
            or nxt in unsafe
        ):
            continue
        area = flood_fill_area(nxt, width, height, occupied | {nxt}, unsafe, limit=400)
        dist_to_opponent_head = (
            abs(nxt[0] - opponent_head[0]) + abs(nxt[1] - opponent_head[1])
            if opponent_head
            else 0
        )
        value = area - dist_to_opponent_head * 0.4
        if value > best_value:
            best_value = value
            best_dir = d
    return best_dir


def closest_apple_path(state, head, occupied, unsafe):
    apples = set(tuple(a) for a in state["apples"])
    if not apples:
        return None
    return bfs(state, head, apples, occupied, unsafe)


def move(state, ctx):
    head = tuple(state["you"]["body"][0])
    occupied = occupied_positions(state, include_tail=False)
    unsafe = opponent_threats(state)
    opponent_head = tuple(state["opponent"]["body"][0]) if state["opponent"]["body"] else None

    path = closest_apple_path(state, head, occupied, unsafe)
    if path:
        return path[0]

    fallback = best_safe_move(state, head, occupied, unsafe, opponent_head)
    if fallback:
        return fallback

    legal = []
    for d, nxt in neighbors(head, state["width"], state["height"]):
        if nxt not in occupied and nxt not in unsafe:
            legal.append(d)
    if legal:
        return random.choice(legal)

    for d, nxt in neighbors(head, state["width"], state["height"]):
        if nxt not in occupied:
            return d

    return "UP"
