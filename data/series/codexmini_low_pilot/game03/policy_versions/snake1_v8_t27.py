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
OPPOSITE = {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"}


def add(pos, delta):
    return pos[0] + delta[0], pos[1] + delta[1]


def in_bounds(pos):
    return 0 <= pos[0] < WIDTH and 0 <= pos[1] < HEIGHT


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


def neighbors(pos):
    for move, delta in DIRECTIONS.items():
        yield move, add(pos, delta)


def safe_moves(state):
    head = tuple(state["you"]["body"][0])
    occ = build_occupancy(state, include_tail=False)
    safe = []
    for move, nxt in neighbors(head):
        if not in_bounds(nxt):
            continue
        if nxt in occ:
            continue
        safe.append(move)
    return safe


def bfs(start, targets, occupancy, max_depth=300):
    queue = deque([(start, [])])
    seen = {start}
    target_set = {tuple(t) for t in targets}
    depth = 0
    while queue and depth < max_depth:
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
        depth += 1
    return None


def reachable_space(start, occupancy, max_nodes=400):
    queue = deque([start])
    visited = {start}
    count = 0
    while queue and count < max_nodes:
        current = queue.popleft()
        count += 1
        for _, nxt in neighbors(current):
            if not in_bounds(nxt):
                continue
            if nxt in occupancy or nxt in visited:
                continue
            visited.add(nxt)
            queue.append(nxt)
    return count


def predict_opponent_safe(state):
    head = tuple(state["opponent"]["body"][0])
    occ = build_occupancy(state, include_tail=False)
    moves = []
    for _, nxt in neighbors(head):
        if not in_bounds(nxt):
            continue
        if nxt in occ:
            continue
        moves.append(nxt)
    return moves


def move(state, ctx):
    head = tuple(state["you"]["body"][0])
    opponent_head = (
        tuple(state["opponent"]["body"][0]) if state["opponent"]["body"] else None
    )
    apples = [tuple(a) for a in state["apples"]]
    safe = safe_moves(state)

    if not safe:
        if state["move_history"]:
            return state["move_history"][-1]["you"]
        return "UP"

    occ_base = build_occupancy(state, include_tail=False)

    last_move = state["move_history"][-1]["you"] if state["move_history"] else None
    opponent_moves = predict_opponent_safe(state)

    evaluations = []
    for move in safe:
        nxt = add(head, DIRECTIONS[move])
        occ_sim = build_occupancy(state, include_tail=False, simulate_head=nxt)
        path = bfs(nxt, apples, occ_sim)
        path_len = len(path) if path is not None else float("inf")

        reachable = reachable_space(nxt, occ_sim)

        score = 0.0
        if path is not None:
            score += max(0, 60 - path_len * 3)
        else:
            dists = [abs(nxt[0] - a[0]) + abs(nxt[1] - a[1]) for a in apples]
            if dists:
                score += max(0, 25 - min(dists) * 2)

        score += min(reachable, 80) * 0.35

        if opponent_head:
            dist = abs(nxt[0] - opponent_head[0]) + abs(nxt[1] - opponent_head[1])
            score += dist * 0.4
            if nxt == opponent_head:
                score -= 200
            elif dist == 1:
                if nxt in opponent_moves:
                    score -= 18
                else:
                    score += 6

        edge_dist = min(
            nxt[0], WIDTH - 1 - nxt[0], nxt[1], HEIGHT - 1 - nxt[1]
        )
        score += edge_dist * 0.25

        if last_move and move == OPPOSITE.get(last_move):
            score -= 4

        score += random.uniform(0, 0.01)

        evaluations.append(
            {
                "move": move,
                "score": score,
                "path_len": path_len,
                "reachable": reachable,
            }
        )

    evaluations.sort(
        key=lambda x: (-x["score"], x["path_len"], -x["reachable"])
    )
    best_move = evaluations[0]["move"]

    if opponent_head:
        nxt_best = add(head, DIRECTIONS[best_move])
        if nxt_best in opponent_moves:
            for candidate in evaluations[1:]:
                alt = add(head, DIRECTIONS[candidate["move"]])
                if alt not in opponent_moves:
                    best_move = candidate["move"]
                    break

    return best_move
