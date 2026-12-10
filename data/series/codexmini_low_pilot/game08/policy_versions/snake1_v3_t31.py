import random
from collections import deque

WIDTH = 10
HEIGHT = 10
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
    if not include_tails:
        if state["you"]["body"]:
            occ.discard(tuple(state["you"]["body"][-1]))
        if state["opponent"]["body"]:
            occ.discard(tuple(state["opponent"]["body"][-1]))
    if exclude_self_tail and state["you"]["body"]:
        occ.discard(tuple(state["you"]["body"][-1]))
    return occ


def safe_moves(state):
    head = tuple(state["you"]["body"][0])
    occ = build_occupied(state, include_tails=False)
    safe = []
    for direction in DIRECTIONS:
        nxt = add(head, direction)
        if in_bounds(nxt, state["width"], state["height"]) and nxt not in occ:
            safe.append(direction)
    return safe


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


def reachable_area(start, state, limit=500):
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


def predict_opp_next_positions(state):
    opp_head = tuple(state["opponent"]["body"][0])
    occ = build_occupied(state, include_tails=False)
    positions = set()
    for direction in DIRECTIONS:
        nxt = add(opp_head, direction)
        if in_bounds(nxt, state["width"], state["height"]) and nxt not in occ:
            positions.add(nxt)
    return positions


def evaluate_move(direction, state):
    head = tuple(state["you"]["body"][0])
    nxt_pos = add(head, direction)
    if not in_bounds(nxt_pos, state["width"], state["height"]):
        return float("-inf")
    occ = build_occupied(state, include_tails=True)
    if state["you"]["body"]:
        occ.discard(tuple(state["you"]["body"][-1]))
    if nxt_pos in occ:
        return float("-inf")

    score = 0.0
    # Apple proximity
    apples = {tuple(a) for a in state["apples"]}
    if apples:
        _, dist = bfs(nxt_pos, apples, state, avoid_tail=False)
        if dist is not None:
            score += max(0, 30 - dist * 3)
            if dist == 1:
                score += 8
        else:
            score -= 5
    else:
        score -= 5

    # Space/area
    area = reachable_area(nxt_pos, state, limit=600)
    score += area * 0.1

    # Opponent head distance and conflict avoiding
    opp_head = tuple(state["opponent"]["body"][0])
    head_dist = abs(nxt_pos[0] - opp_head[0]) + abs(nxt_pos[1] - opp_head[1])
    if head_dist <= 1:
        score -= 6
    score -= max(0, 4 - head_dist) * 0.5

    # Avoid moving into opponent reachable square
    opp_next = predict_opp_next_positions(state)
    if nxt_pos in opp_next:
        if state["opponent"]["score"] >= state["you"]["score"]:
            score -= 10
        else:
            score -= 5  # avoid head-to-head

    # Prefer following own tail for survival
    tail = tuple(state["you"]["body"][-1])
    if nxt_pos == tail:
        score += 3

    # If trailing, bias to aggressive apple chase
    if state["you"]["score"] < state["opponent"]["score"]:
        score += (state["opponent"]["score"] - state["you"]["score"]) * 0.5

    return score


def move(state, ctx):
    moves = safe_moves(state)
    if not moves:
        return random.choice(DIRECTIONS)

    scored = []
    for m in moves:
        scored.append((evaluate_move(m, state), m))
    scored.sort(reverse=True)
    best_score, best_move = scored[0]
    if best_score == float("-inf"):
        return random.choice(moves)
    return best_move
