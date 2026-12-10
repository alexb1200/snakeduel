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


def neighbors(pos):
    for move, delta in DIRECTIONS.items():
        yield move, add(pos, delta)


def build_occupancy(state, include_tail=True, simulate_head=None):
    you = [tuple(p) for p in state["you"]["body"]]
    opponent = [tuple(p) for p in state["opponent"]["body"]]
    occupied = set(you + opponent)
    if not include_tail:
        if you:
            occupied.discard(you[-1])
        if opponent:
            occupied.discard(opponent[-1])
    if simulate_head is not None:
        occupied.add(simulate_head)
    return occupied


def safe_moves(state):
    width, height = state["width"], state["height"]
    head = tuple(state["you"]["body"][0])
    occ = build_occupancy(state, include_tail=False)
    possible = []
    for move, nxt in neighbors(head):
        if not in_bounds(nxt, width, height):
            continue
        if nxt in occ:
            continue
        possible.append(move)
    return possible


def flood_fill(start, state, occupancy=None, max_cells=500):
    width, height = state["width"], state["height"]
    if occupancy is None:
        occupancy = build_occupancy(state, include_tail=False)
    queue = deque([tuple(start)])
    visited = {tuple(start)}
    area = 0
    while queue and area < max_cells:
        current = queue.popleft()
        area += 1
        for _, nxt in neighbors(current):
            if not in_bounds(nxt, width, height):
                continue
            if nxt in occupancy or nxt in visited:
                continue
            visited.add(nxt)
            queue.append(nxt)
    return area


def bfs_path(start, targets, state, occupancy=None, max_nodes=1000):
    width, height = state["width"], state["height"]
    target_set = {tuple(t) for t in targets}
    if tuple(start) in target_set:
        return []
    if occupancy is None:
        occupancy = build_occupancy(state, include_tail=False)
    queue = deque([(tuple(start), [])])
    visited = {tuple(start)}
    nodes = 0
    while queue and nodes < max_nodes:
        current, path = queue.popleft()
        nodes += 1
        for move, nxt in neighbors(current):
            if not in_bounds(nxt, width, height):
                continue
            if nxt in occupancy and nxt not in target_set:
                continue
            if nxt in visited:
                continue
            visited.add(nxt)
            new_path = path + [move]
            if nxt in target_set:
                return new_path
            queue.append((nxt, new_path))
    return []


def opponent_reachable(state):
    width, height = state["width"], state["height"]
    opp_body = [tuple(p) for p in state["opponent"]["body"]]
    if not opp_body:
        return set()
    head = opp_body[0]
    tail = opp_body[-1]
    occ = set(opp_body)
    reachable = set()
    for _, nxt in neighbors(head):
        if not in_bounds(nxt, width, height):
            continue
        if nxt in occ and nxt != tail:
            continue
        reachable.add(nxt)
    return reachable


def opponent_distance(start, state, max_depth=30):
    width, height = state["width"], state["height"]
    occ = build_occupancy(state, include_tail=False)
    queue = deque([(tuple(start), 0)])
    visited = {tuple(start)}
    while queue:
        current, dist = queue.popleft()
        if dist >= max_depth:
            continue
        for _, nxt in neighbors(current):
            if not in_bounds(nxt, width, height):
                continue
            if nxt in occ:
                continue
            if nxt in visited:
                continue
            visited.add(nxt)
            queue.append((nxt, dist + 1))
    return visited


def evaluate_moves(state):
    head = tuple(state["you"]["body"][0])
    apples = [tuple(a) for a in state["apples"]]
    moves = safe_moves(state)
    if not moves:
        return []

    occ_static = build_occupancy(state, include_tail=False)
    opp_reach = opponent_reachable(state)
    width = state["width"]
    height = state["height"]
    candidates = []

    for move in moves:
        delta = DIRECTIONS[move]
        nxt_head = add(head, delta)

        occ_after = build_occupancy(state, include_tail=False, simulate_head=nxt_head)
        area = flood_fill(nxt_head, state, occupancy=occ_after)

        path = bfs_path(nxt_head, apples, state, occupancy=occ_after)
        dist_to_apple = len(path) if path else None

        apple_score = 0
        if path:
            apple_score = max(0, 25 - dist_to_apple) + 10  # prioritize reachable apples
        else:
            # prefer moving towards center when no apple path
            center_x = width / 2 - nxt_head[0]
            center_y = height / 2 - nxt_head[1]
            apple_score = - (abs(center_x) + abs(center_y)) * 0.3

        risk = 0
        if nxt_head in opp_reach:
            risk -= 20  # avoid head-on
        if state["opponent"]["body"]:
            opp_head = tuple(state["opponent"]["body"][0])
            if abs(opp_head[0] - nxt_head[0]) + abs(opp_head[1] - nxt_head[1]) == 1:
                risk -= 5

        center_dist = abs(width / 2 - nxt_head[0]) + abs(height / 2 - nxt_head[1])
        center_bonus = -center_dist * 0.1

        score = apple_score + area * 0.1 + risk + center_bonus + random.uniform(0, 0.01)
        candidates.append(
            {
                "move": move,
                "score": score,
                "dist": dist_to_apple if dist_to_apple is not None else 999,
                "path": path,
            }
        )

    candidates.sort(key=lambda c: (-c["score"], c["dist"], c["move"]))
    return candidates


def move(state, ctx):
    moves = safe_moves(state)
    if not moves:
        if state["move_history"]:
            return state["move_history"][-1]["you"]
        return "UP"

    candidates = evaluate_moves(state)
    if not candidates:
        return random.choice(moves)

    best = candidates[0]
    if best["path"]:
        return best["move"]

    last_move = state["move_history"][-1]["you"] if state["move_history"] else None
    if last_move and last_move in moves:
        return last_move
    return best["move"]
