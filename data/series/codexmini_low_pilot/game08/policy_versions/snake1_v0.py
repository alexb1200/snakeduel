import random
from collections import deque

DIRECTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]
DIR_VECTORS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}


def add(pos, direction):
    dx, dy = DIR_VECTORS[direction]
    return pos[0] + dx, pos[1] + dy


def in_bounds(pos, width, height):
    x, y = pos
    return 0 <= x < width and 0 <= y < height


def build_occupied(state, include_tails=True):
    occ = set()
    for snake in (state["you"]["body"], state["opponent"]["body"]):
        for cell in snake:
            occ.add(tuple(cell))
    if not include_tails:
        tail = tuple(state["you"]["body"][-1])
        occ.discard(tail)
    return occ


def safe_moves(state, include_tail=True):
    head = tuple(state["you"]["body"][0])
    occ = build_occupied(state, include_tails=include_tail)
    moves = []
    for direction in DIRECTIONS:
        new_pos = add(head, direction)
        if (
            in_bounds(new_pos, state["width"], state["height"])
            and new_pos not in occ
        ):
            moves.append(direction)
    return moves


def bfs(start, targets, state, avoid_tail=True):
    width = state["width"]
    height = state["height"]
    occ = build_occupied(state, include_tails=not avoid_tail)
    queue = deque([(start, [])])
    seen = {start}
    while queue:
        pos, path = queue.popleft()
        if pos in targets and path:
            return path[0], len(path)
        for direction in DIRECTIONS:
            nxt = add(pos, direction)
            if (
                nxt in seen
                or not in_bounds(nxt, width, height)
                or nxt in occ
            ):
                continue
            seen.add(nxt)
            queue.append((nxt, path + [direction]))
    return None, None


def reachable_area(start, state, limit=50):
    width = state["width"]
    height = state["height"]
    occ = build_occupied(state)
    queue = deque([start])
    seen = {start}
    count = 0
    while queue and count < limit:
        pos = queue.popleft()
        count += 1
        for direction in DIRECTIONS:
            nxt = add(pos, direction)
            if (
                nxt not in seen
                and in_bounds(nxt, width, height)
                and nxt not in occ
            ):
                seen.add(nxt)
                queue.append(nxt)
    return count


def avoid_head_on(move, state):
    head = tuple(state["you"]["body"][0])
    opp_head = tuple(state["opponent"]["body"][0])
    safe = []
    for direction in move:
        nxt = add(head, direction)
        if abs(nxt[0] - opp_head[0]) + abs(nxt[1] - opp_head[1]) <= 1:
            continue
        safe.append(direction)
    return safe if safe else move


def move(state, ctx):
    you = state["you"]
    head = tuple(you["body"][0])
    apples = {tuple(a) for a in state["apples"]}
    opp_head = tuple(state["opponent"]["body"][0])

    moves = safe_moves(state, include_tail=True)
    if not moves:
        return random.choice(DIRECTIONS)

    best_choice = None
    best_score = float("-inf")

    for apple in apples:
        direction, dist = bfs(head, {apple}, state)
        if not direction:
            continue
        opp_direction, opp_dist = bfs(opp_head, {apple}, state)
        if opp_direction is None:
            opp_dist = float("inf")
        advantage = (opp_dist - dist) if dist else float("inf")
        area_after = reachable_area(add(head, direction), state)
        score = advantage * 2 + area_after * 0.1 - dist * 0.5
        if best_choice is None or score > best_score:
            best_choice = direction
            best_score = score

    if best_choice:
        safe = avoid_head_on([best_choice], state)
        return safe[0]

    moves = avoid_head_on(moves, state)
    moves = sorted(moves, key=lambda d: -reachable_area(add(head, d), state))
    return moves[0]
