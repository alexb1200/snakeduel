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
    if not include_tails:
        tail = tuple(state["you"]["body"][-1])
        occ.discard(tail)
        tail = tuple(state["opponent"]["body"][-1])
        occ.discard(tail)
    if exclude_self_tail:
        tail = tuple(state["you"]["body"][-1])
        occ.discard(tail)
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


def reachable_area(start, state, limit=100):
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


def avoid_head_collision(move_options, state):
    head = tuple(state["you"]["body"][0])
    opp_head = tuple(state["opponent"]["body"][0])
    safe = []
    for direction in move_options:
        nxt = add(head, direction)
        distance = abs(nxt[0] - opp_head[0]) + abs(nxt[1] - opp_head[1])
        if distance <= 1:
            continue
        safe.append(direction)
    return safe if safe else move_options


def score_move(direction, state):
    head = tuple(state["you"]["body"][0])
    nxt_pos = add(head, direction)
    if not in_bounds(nxt_pos, state["width"], state["height"]):
        return float("-inf")
    occupied_after = build_occupied(state, include_tails=True)
    occupied_after.discard(tuple(state["you"]["body"][-1]))
    if nxt_pos in occupied_after:
        return float("-inf")
    apples = {tuple(a) for a in state["apples"]}
    best_dist = float("inf")
    best_advantage = -float("inf")
    for apple in apples:
        _, dist = bfs(nxt_pos, {apple}, state)
        if not dist:
            continue
        opp_dir, opp_dist = bfs(tuple(state["opponent"]["body"][0]), {apple}, state)
        advantage = (opp_dist - dist) if opp_dist is not None else 0
        if dist < best_dist or (
            dist == best_dist and advantage > best_advantage
        ):
            best_dist = dist
            best_advantage = advantage
    if best_dist == float("inf"):
        best_dist = 20
    area = reachable_area(nxt_pos, state)
    opp_head = tuple(state["opponent"]["body"][0])
    head_dist = abs(nxt_pos[0] - opp_head[0]) + abs(nxt_pos[1] - opp_head[1])
    penalty = 0
    if head_dist <= 1:
        penalty = 5
    score = -best_dist * 1.2 + area * 0.18 + best_advantage * 1.0 - penalty
    return score


def move(state, ctx):
    moves = safe_moves(state)
    if not moves:
        return random.choice(DIRECTIONS)

    moves = avoid_head_collision(moves, state)
    scored = sorted(moves, key=lambda d: score_move(d, state), reverse=True)
    return scored[0]
