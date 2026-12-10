import random
from collections import deque

WIDTH = 10
HEIGHT = 10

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
    head = tuple(state["you"]["body"][0])
    occ = build_occupancy(state, include_tail=False)
    width = state["width"]
    height = state["height"]
    moves = []
    for move, nxt in neighbors(head):
        if not in_bounds(nxt, width, height):
            continue
        if nxt in occ:
            continue
        moves.append(move)
    return moves


def bfs_paths(start, targets, state, occupancy=None, max_nodes=2000):
    width = state["width"]
    height = state["height"]
    target_set = {tuple(t) for t in targets}
    if tuple(start) in target_set:
        return [[]]  # already on apple
    if occupancy is None:
        occupancy = build_occupancy(state, include_tail=False)
    queue = deque([(tuple(start), [])])
    visited = {tuple(start)}
    nodes = 0
    paths = []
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
                paths.append(new_path)
                continue
            queue.append((nxt, new_path))
    return paths


def flood_fill(start, state, occupancy=None, max_cells=500):
    width = state["width"]
    height = state["height"]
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


def opponent_head_neighbors(state):
    if not state["opponent"]["body"]:
        return set()
    head = tuple(state["opponent"]["body"][0])
    width = state["width"]
    height = state["height"]
    neigh = set()
    occ = build_occupancy(state, include_tail=False)
    for _, nxt in neighbors(head):
        if not in_bounds(nxt, width, height):
            continue
        if nxt in occ:
            continue
        neigh.add(nxt)
    return neigh


def evaluate_moves(state):
    head = tuple(state["you"]["body"][0])
    apples = [tuple(a) for a in state["apples"]]
    moves = safe_moves(state)
    if not moves:
        return []

    occ_static = build_occupancy(state, include_tail=False)
    opponent_head = tuple(state["opponent"]["body"][0]) if state["opponent"]["body"] else None
    opp_neighbors = opponent_head_neighbors(state)

    candidates = []

    for move in moves:
        delta = DIRECTIONS[move]
        nxt_head = add(head, delta)

        occ_after = build_occupancy(state, include_tail=False, simulate_head=nxt_head)
        paths = bfs_paths(nxt_head, apples, state, occupancy=occ_after)
        best_path = min(paths, key=len) if paths else None
        dist_to_apple = len(best_path) if best_path is not None else None

        apple_bonus = 0
        if best_path:
            apple_bonus = 20 + (30 - dist_to_apple)  # heavily favor short apple paths
        else:
            # reward being closer to apple cloud even when path not found
            apple_dists = [abs(nxt_head[0] - a[0]) + abs(nxt_head[1] - a[1]) for a in apples]
            if apple_dists:
                apple_bonus = -min(apple_dists) * 0.5

        area = flood_fill(nxt_head, state, occupancy=occ_after)
        area_score = area * 0.12

        risk = 0
        if opponent_head and nxt_head == opponent_head:
            risk -= 100  # avoid head-on
        if nxt_head in opp_neighbors:
            risk -= 35
        if nxt_head in occ_static and nxt_head != opponent_head:
            risk -= 100
        if nxt_head == opponent_head:
            risk -= 100

        center_dist = abs(state["width"] / 2 - nxt_head[0]) + abs(state["height"] / 2 - nxt_head[1])
        center_bonus = -center_dist * 0.05

        candidates.append(
            {
                "move": move,
                "score": apple_bonus + area_score + risk + center_bonus + random.uniform(0, 0.01),
                "dist": dist_to_apple if dist_to_apple is not None else float("inf"),
                "path": best_path,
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
