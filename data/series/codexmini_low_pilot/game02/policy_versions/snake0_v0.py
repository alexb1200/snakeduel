import random
from collections import deque

DIRECTIONS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}

OPPOSITE = {
    "UP": "DOWN",
    "DOWN": "UP",
    "LEFT": "RIGHT",
    "RIGHT": "LEFT",
}


def add(pos, delta):
    return pos[0] + delta[0], pos[1] + delta[1]


def in_bounds(pos, width, height):
    return 0 <= pos[0] < width and 0 <= pos[1] < height


def flood_fill_area(start, blocked, width, height):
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
    queue = deque([(start, 0)])
    seen = {start}
    targets = set(targets)
    while queue:
        pos, dist = queue.popleft()
        if pos in targets:
            return dist
        for delta in DIRECTIONS.values():
            nxt = add(pos, delta)
            if in_bounds(nxt, width, height) and nxt not in seen and nxt not in blocked:
                seen.add(nxt)
                queue.append((nxt, dist + 1))
    return None


def normalize_move(move):
    if isinstance(move, str):
        return move
    if isinstance(move, dict) and "move" in move:
        return move["move"]
    return None


def move(state, ctx):
    width = state["width"]
    height = state["height"]
    you = state["you"]
    you_body = [tuple(p) for p in you["body"]]
    you_head = you_body[0]
    opponent = state["opponent"]
    opponent_body = [tuple(p) for p in opponent["body"]]
    opponent_head = tuple(opponent_body[0])
    apples = {tuple(a) for a in state["apples"]}

    blocked = set(you_body + opponent_body)
    history = state.get("move_history") or []
    prev_move = None
    if history:
        prev_move = history[-1]["you"]

    tail_will_vacate = you["score"] == len(you_body) - 1
    tail_cell = you_body[-1]
    if tail_will_vacate:
        blocked.discard(tail_cell)

    safe_moves = []
    preferred = ["UP", "RIGHT", "DOWN", "LEFT"]
    if prev_move:
        # bias toward previous move but never go back immediately
        preferred = [prev_move] + [d for d in preferred if d != prev_move]

    for direction in preferred:
        if prev_move and direction == OPPOSITE.get(prev_move):
            continue
        delta = DIRECTIONS[direction]
        nxt = add(you_head, delta)
        if not in_bounds(nxt, width, height):
            continue
        if nxt in blocked and not (tail_will_vacate and nxt == tail_cell):
            continue
        # check potential head-to-head: avoid moving where opponent could move too
        safe_head = True
        for delta_opp in DIRECTIONS.values():
            opponent_future = add(opponent_head, delta_opp)
            if opponent_future == nxt:
                safe_head = False
                break
        if not safe_head and opponent["alive"]:
            continue

        blocked_after = set(blocked)
        blocked_after.add(nxt)
        if tail_will_vacate and nxt != tail_cell:
            blocked_after.discard(tail_cell)

        area = flood_fill_area(nxt, blocked_after, width, height)
        dist = float("inf")
        if apples:
            apple_dist = bfs_distance(nxt, apples, blocked_after, width, height)
            if apple_dist is not None:
                dist = apple_dist
        score = (area, -dist if dist != float("inf") else -1000, preferred.index(direction))
        safe_moves.append((score, direction))

    if safe_moves:
        safe_moves.sort(key=lambda x: (-x[0][0], x[0][1], x[0][2]))
        return safe_moves[0][1]

    # fallback: any valid move
    for direction in preferred:
        delta = DIRECTIONS[direction]
        nxt = add(you_head, delta)
        if in_bounds(nxt, width, height) and nxt not in blocked:
            return direction

    # last resort: random valid direction
    candidates = []
    for direction in DIRECTIONS:
        delta = DIRECTIONS[direction]
        nxt = add(you_head, delta)
        if in_bounds(nxt, width, height):
            candidates.append(direction)
    if candidates:
        return random.choice(candidates)
    return "UP"
