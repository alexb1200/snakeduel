import random
from collections import deque

DIRS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def in_bounds(pos, width, height):
    return 0 <= pos[0] < width and 0 <= pos[1] < height


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def flood_fill_size(start, width, height, blocked, max_cells=None):
    if start in blocked:
        return 0
    visited = {start}
    q = deque([start])
    count = 0
    while q:
        pos = q.popleft()
        count += 1
        if max_cells is not None and count >= max_cells:
            return count
        for delta in DIRS.values():
            nxt = add(pos, delta)
            if (
                in_bounds(nxt, width, height)
                and nxt not in blocked
                and nxt not in visited
            ):
                visited.add(nxt)
                q.append(nxt)
    return count


def safe_moves(state):
    width = state["width"]
    height = state["height"]
    you_body = [tuple(p) for p in state["you"]["body"]]
    opponent_body = [tuple(p) for p in state["opponent"]["body"]]
    you_head = you_body[0]
    apples = set(tuple(a) for a in state["apples"])
    occupied = set(you_body + opponent_body)
    tail = you_body[-1]
    candidates = []
    for move, delta in DIRS.items():
        nxt = add(you_head, delta)
        if not in_bounds(nxt, width, height):
            continue
        grows = nxt in apples
        future_occupied = set(occupied)
        if not grows:
            future_occupied.discard(tail)
        if nxt in future_occupied:
            continue
        candidates.append((move, nxt, grows))
    return candidates


def avoid_head_on(candidates, state):
    opp_head = tuple(state["opponent"]["body"][0])
    avoid = {add(opp_head, delta) for delta in DIRS.values()}
    safe = []
    opp_len = len(state["opponent"]["body"])
    you_len = len(state["you"]["body"])
    for entry in candidates:
        nxt = entry[1]
        if nxt in avoid and opp_len >= you_len:
            continue
        safe.append(entry)
    return safe if safe else candidates


def nearest_apple(head, apples):
    if not apples:
        return None
    apples = sorted(apples, key=lambda apple: manhattan(head, apple))
    return apples[0]


def bfs_path_to_apple(start, state, occupied):
    apples = set(tuple(a) for a in state["apples"])
    width = state["width"]
    height = state["height"]
    visited = {start}
    q = deque([[start]])
    while q:
        path = q.popleft()
        head = path[-1]
        if head in apples:
            return path[1] if len(path) > 1 else head
        for delta in DIRS.values():
            nxt = add(head, delta)
            if (
                in_bounds(nxt, width, height)
                and nxt not in occupied
                and nxt not in visited
            ):
                visited.add(nxt)
                q.append(path + [nxt])
    return None


def move(state: dict, ctx):
    width = state["width"]
    height = state["height"]
    you_body = [tuple(p) for p in state["you"]["body"]]
    you_head = you_body[0]
    apples = [tuple(a) for a in state["apples"]]
    if not apples:
        return random.choice(list(DIRS.keys()))
    candidates = safe_moves(state)
    if not candidates:
        return random.choice(list(DIRS.keys()))

    candidates = avoid_head_on(candidates, state)
    occupied = set(you_body + [tuple(p) for p in state["opponent"]["body"]])
    tail = you_body[-1]
    you_len = len(you_body)
    apple = nearest_apple(you_head, apples)
    apple_target = bfs_path_to_apple(you_head, state, occupied)

    best_move = None
    best_score = -float("inf")
    for move_name, nxt, grows in candidates:
        future_occupied = set(occupied)
        if not grows:
            future_occupied.discard(tail)
        future_occupied.add(nxt)
        needed_space = you_len + (1 if grows else 0)
        space = flood_fill_size(nxt, width, height, future_occupied, max_cells=needed_space * 3)
        score = space * 1.2
        if apple:
            score -= manhattan(nxt, apple) * 0.5
        if grows:
            score += 3
        if apple_target and nxt == apple_target:
            score += 2
        center = (width // 2, height // 2)
        score -= manhattan(nxt, center) * 0.05
        opp_head = tuple(state["opponent"]["body"][0])
        if manhattan(nxt, opp_head) == 1 and len(state["opponent"]["body"]) >= you_len:
            score -= 4
        if score > best_score:
            best_score = score
            best_move = move_name

    if best_move:
        return best_move
    return random.choice(list(DIRS.keys()))
