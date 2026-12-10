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


def build_occupied(state, include_tails=True, exclude_self_tail=False):
    occ = set()
    for snake in (state["you"]["body"], state["opponent"]["body"]):
        for cell in snake:
            occ.add(tuple(cell))
    if not include_tails and state["you"]["body"]:
        occ.discard(tuple(state["you"]["body"][-1]))
        occ.discard(tuple(state["opponent"]["body"][-1]))
    if exclude_self_tail and state["you"]["body"]:
        occ.discard(tuple(state["you"]["body"][-1]))
    return occ


def safe_moves(state):
    head = tuple(state["you"]["body"][0])
    occ = build_occupied(state, include_tails=False)
    moves = []
    for direction in DIRECTIONS:
        new_pos = add(head, direction)
        if in_bounds(new_pos, state["width"], state["height"]) and new_pos not in occ:
            moves.append(direction)
    return moves


def bfs(start, targets, state, avoid_tail=True):
    width = state["width"]
    height = state["height"]
    occ = build_occupied(state, include_tails=not avoid_tail, exclude_self_tail=avoid_tail)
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


def reachable_area(start, state, limit=200):
    width = state["width"]
    height = state["height"]
    occ = build_occupied(state, include_tails=False, exclude_self_tail=True)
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


def avoid_head_collision(moves, state):
    head = tuple(state["you"]["body"][0])
    opp_head = tuple(state["opponent"]["body"][0])
    safe = []
    for direction in moves:
        nxt = add(head, direction)
        if abs(nxt[0] - opp_head[0]) + abs(nxt[1] - opp_head[1]) <= 1:
            continue
        safe.append(direction)
    return safe or moves


def apple_heuristic(pos, state):
    apples = {tuple(a) for a in state["apples"]}
    if not apples:
        return None, None
    _, dist = bfs(pos, apples, state, avoid_tail=False)
    return dist


def score_move(direction, state):
    head = tuple(state["you"]["body"][0])
    nxt_pos = add(head, direction)

    if not in_bounds(nxt_pos, state["width"], state["height"]):
        return float("-inf")

    occ = build_occupied(state, include_tails=True)
    occ.discard(tuple(state["you"]["body"][-1]))
    if nxt_pos in occ:
        return float("-inf")

    score = 0.0

    apple_dist = apple_heuristic(nxt_pos, state)
    if apple_dist is None:
        score -= 3
    else:
        score += max(0, 15 - apple_dist * 1.8)
        if apple_dist == 1:
            score += 6

    area = reachable_area(nxt_pos, state)
    score += area * 0.12

    opp_head = tuple(state["opponent"]["body"][0])
    head_dist = abs(nxt_pos[0] - opp_head[0]) + abs(nxt_pos[1] - opp_head[1])
    if head_dist <= 1:
        score -= 4
    score -= max(0, 3 - head_dist)

    tail = tuple(state["you"]["body"][-1])
    if nxt_pos == tail:
        score += 2

    if state["opponent"]["score"] - state["you"]["score"] > 0 and apple_dist is not None:
        score += (state["opponent"]["score"] - state["you"]["score"]) * 0.5 / (apple_dist + 1)

    return score


def move(state, ctx):
    moves = safe_moves(state)
    if not moves:
        return random.choice(DIRECTIONS)

    moves = avoid_head_collision(moves, state)
    scored = sorted(moves, key=lambda m: score_move(m, state), reverse=True)
    return scored[0]
