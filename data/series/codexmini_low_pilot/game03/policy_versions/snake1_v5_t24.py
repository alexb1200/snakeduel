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


def in_bounds(pos):
    return 0 <= pos[0] < WIDTH and 0 <= pos[1] < HEIGHT


def build_occupancy(state, include_tail=True, simulate_head=None, ignore_body=None):
    you = [tuple(p) for p in state["you"]["body"]]
    opponent = [tuple(p) for p in state["opponent"]["body"]]
    if ignore_body == "you":
        you = [tuple(state["you"]["body"][0])]
    if ignore_body == "opponent":
        opponent = [tuple(state["opponent"]["body"][0])]
    occupied = set(you + opponent)
    if not include_tail:
        if you:
            occupied.discard(you[-1])
        if opponent:
            occupied.discard(opponent[-1])
    if simulate_head is not None:
        occupied.add(simulate_head)
    return occupied


def neighbors(pos):
    for move, delta in DIRECTIONS.items():
        yield move, add(pos, delta)


def safe_moves(state):
    head = tuple(state["you"]["body"][0])
    occ = build_occupancy(state, include_tail=False)
    moves = []
    for move, nxt in neighbors(head):
        if not in_bounds(nxt):
            continue
        if nxt in occ:
            continue
        moves.append(move)
    return moves


def flood_fill(start, occupancy):
    queue = deque([start])
    visited = {start}
    area = 0
    while queue:
        current = queue.popleft()
        area += 1
        for _, nxt in neighbors(current):
            if not in_bounds(nxt):
                continue
            if nxt in occupancy or nxt in visited:
                continue
            visited.add(nxt)
            queue.append(nxt)
    return area


def bfs_to_targets(start, targets, occupancy, max_steps=200):
    queue = deque([(start, [])])
    seen = {start}
    target_set = {tuple(t) for t in targets}
    while queue and max_steps > 0:
        current, path = queue.popleft()
        if current in target_set:
            return path
        for move, nxt in neighbors(current):
            if not in_bounds(nxt):
                continue
            if nxt in occupancy and nxt not in target_set:
                continue
            if nxt in seen:
                continue
            seen.add(nxt)
            queue.append((nxt, path + [move]))
        max_steps -= 1
    return None


def opponent_head_options(state):
    head = tuple(state["opponent"]["body"][0]) if state["opponent"]["body"] else None
    neigh = set()
    if head is None:
        return neigh
    occ = build_occupancy(state, include_tail=False)
    for _, nxt in neighbors(head):
        if not in_bounds(nxt):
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
    opp_head = tuple(state["opponent"]["body"][0]) if state["opponent"]["body"] else None
    opp_neighbors = opponent_head_options(state)
    best_candidates = []

    for move in moves:
        nxt = add(head, DIRECTIONS[move])
        occ_sim = build_occupancy(state, include_tail=False, simulate_head=nxt)
        path = bfs_to_targets(nxt, apples, occ_sim)
        path_len = len(path) if path else None

        score = 0.0
        if path_len is not None:
            score += 25 - path_len  # nearer apples better
        else:
            dists = [abs(nxt[0] - a[0]) + abs(nxt[1] - a[1]) for a in apples]
            if dists:
                score += max(0, 15 - min(dists)) * 0.5

        area = flood_fill(nxt, occ_sim)
        score += min(area, 20) * 0.3

        if opp_head and nxt == opp_head:
            score -= 200
        if nxt in opp_neighbors:
            score -= 40
        edge_penalty = min(nxt[0], WIDTH - 1 - nxt[0], nxt[1], HEIGHT - 1 - nxt[1])
        score += edge_penalty * 0.05

        tail_following = flood_fill(tuple(state["you"]["body"][-1]), occ_static - {tuple(state["you"]["body"][-1])})
        score += min(tail_following, 5) * 0.2

        score += random.uniform(0, 0.01)
        best_candidates.append(
            {
                "move": move,
                "score": score,
                "path_len": path_len if path_len is not None else float("inf"),
            }
        )
    best_candidates.sort(key=lambda c: (-c["score"], c["path_len"]))
    return best_candidates


def move(state, ctx):
    moves = safe_moves(state)
    if not moves:
        if state["move_history"]:
            return state["move_history"][-1]["you"]
        return "UP"

    candidates = evaluate_moves(state)
    if not candidates:
        return random.choice(moves)

    best = candidates[0]["move"]
    last_move = state["move_history"][-1]["you"] if state["move_history"] else None
    if last_move in moves and last_move != best:
        near_apple = any(apl == tuple(state["you"]["body"][0]) for apl in state["apples"])
        if near_apple:
            return last_move
    return best
