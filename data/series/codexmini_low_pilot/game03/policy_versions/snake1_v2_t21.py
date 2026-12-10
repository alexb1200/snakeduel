import heapq
import random
from collections import deque

DIRECTIONS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def in_bounds(pos, width, height):
    return 0 <= pos[0] < width and 0 <= pos[1] < height


def neighbors(pos):
    for move, delta in DIRECTIONS.items():
        yield move, add(pos, delta)


def build_occupancy(state, include_tail=True, simulate_head=None):
    you_body = [tuple(p) for p in state["you"]["body"]]
    opp_body = [tuple(p) for p in state["opponent"]["body"]]
    occupied = set(you_body + opp_body)
    if not include_tail:
        if you_body:
            occupied.discard(you_body[-1])
        if opp_body:
            occupied.discard(opp_body[-1])
    if simulate_head is not None:
        occupied.add(simulate_head)
    return occupied


def safe_moves(state):
    width, height = state["width"], state["height"]
    head = tuple(state["you"]["body"][0])
    occupied = build_occupancy(state, include_tail=False)
    moves = []
    for move, nxt in neighbors(head):
        if not in_bounds(nxt, width, height):
            continue
        if nxt in occupied:
            continue
        moves.append(move)
    return moves


def opponent_reachable_positions(state):
    width, height = state["width"], state["height"]
    opp_body = [tuple(p) for p in state["opponent"]["body"]]
    if not opp_body:
        return set()
    head = opp_body[0]
    tail = opp_body[-1] if opp_body else None
    occ = set(opp_body)
    reachable = set()
    for _, nxt in neighbors(head):
        if not in_bounds(nxt, width, height):
            continue
        if nxt in occ and nxt != tail:
            continue
        reachable.add(nxt)
    return reachable


def flood_fill(start, state, occupancy=None, max_cells=200):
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


def bfs_path(start, targets, state, occupancy=None, max_nodes=500):
    width, height = state["width"], state["height"]
    target_set = {tuple(t) for t in targets}
    if start in target_set:
        return []
    queue = deque([(start, [])])
    visited = {start}
    nodes = 0
    while queue and nodes < max_nodes:
        current, path = queue.popleft()
        nodes += 1
        for move, nxt in neighbors(current):
            if not in_bounds(nxt, width, height):
                continue
            if occupancy and nxt in occupancy:
                continue
            if nxt in visited:
                continue
            visited.add(nxt)
            new_path = path + [move]
            if nxt in target_set:
                return new_path
            queue.append((nxt, new_path))
    return []


def evaluate_moves(state):
    head = tuple(state["you"]["body"][0])
    moves = safe_moves(state)
    if not moves:
        return []

    occ_static = build_occupancy(state, include_tail=False)
    opponent_front = opponent_reachable_positions(state)
    apples = state["apples"]
    width = state["width"]
    height = state["height"]
    candidates = []

    for move in moves:
        delta = DIRECTIONS[move]
        nxt_head = add(head, delta)

        occ_move = build_occupancy(state, include_tail=False, simulate_head=nxt_head)
        path = bfs_path(nxt_head, apples, state, occupancy=occ_move)
        area = flood_fill(nxt_head, state, occupancy=occ_move)
        head_to_head_risk = -1 if nxt_head in opponent_front else 0

        dist_score = 0
        if path:
            dist = len(path)
            dist_score = max(0, 20 - dist)
            apple_dist_factor = (1 / (1 + dist))
        else:
            apple_dist_factor = 0.05

        center_x = width / 2 - nxt_head[0]
        center_y = height / 2 - nxt_head[1]
        center_dist = abs(center_x) + abs(center_y)
        center_score = -center_dist * 0.01

        score = dist_score + area * 0.05 + head_to_head_risk + center_score + random.uniform(0, 0.01)

        candidates.append({
            "move": move,
            "score": score,
            "dist": len(path) if path else 999,
            "path": path,
            "risk": head_to_head_risk,
        })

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

    last = state["move_history"][-1]["you"] if state["move_history"] else None
    if last and last in moves:
        return last

    return best["move"]
