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


def bfs(start, targets, occupancy, max_depth=200):
    queue = deque([(start, [])])
    seen = {start}
    target_set = {tuple(t) for t in targets}
    while queue and max_depth > 0:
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
        max_depth -= 1
    return None


def area_reachable(start, occupancy, max_nodes=200):
    queue = deque([start])
    visited = {start}
    area = 0
    while queue and area < max_nodes:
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


def evaluate_moves(state):
    head = tuple(state["you"]["body"][0])
    opponent_head = tuple(state["opponent"]["body"][0]) if state["opponent"]["body"] else None
    apples = [tuple(a) for a in state["apples"]]
    safe = safe_moves(state)
    if not safe:
        return []

    occ = build_occupancy(state, include_tail=False)
    candidates = []

    for move in safe:
        nxt = add(head, DIRECTIONS[move])
        occ_sim = build_occupancy(state, include_tail=False, simulate_head=nxt)
        path = bfs(nxt, apples, occ_sim)
        path_len = len(path) if path else None

        score = 0.0
        # direct apple scoring
        if path_len is not None:
            score += 40 - path_len * 1.5
        else:
            dists = [abs(nxt[0] - a[0]) + abs(nxt[1] - a[1]) for a in apples]
            if dists:
                score += 10 - min(dists) * 0.8

        # area control
        reachable = area_reachable(nxt, occ_sim)
        score += min(reachable, 50) * 0.3

        # avoid opponent head clashes
        if opponent_head:
            dist_to_opp = abs(nxt[0] - opponent_head[0]) + abs(nxt[1] - opponent_head[1])
            score += dist_to_opp * 0.4
            if nxt == opponent_head:
                score -= 100
            # discourage stepping adjacent to opponent head if opponent can move there
            if dist_to_opp == 1:
                score -= 15

        # positional bonuses
        edge_dist = min(nxt[0], WIDTH - 1 - nxt[0], nxt[1], HEIGHT - 1 - nxt[1])
        score += edge_dist * 0.05

        # slight random tie-breaker
        score += random.uniform(0, 0.01)

        candidates.append(
            {
                "move": move,
                "score": score,
                "path_len": path_len if path_len is not None else float("inf"),
                "reachable": reachable,
            }
        )

    candidates.sort(key=lambda c: (-c["score"], c["path_len"], -c["reachable"]))
    return candidates


def move(state, ctx):
    safe = safe_moves(state)
    if not safe:
        if state["move_history"]:
            return state["move_history"][-1]["you"]
        return "UP"

    candidates = evaluate_moves(state)
    if candidates:
        best = candidates[0]["move"]
        last_move = state["move_history"][-1]["you"] if state["move_history"] else None
        if last_move in safe and last_move != best:
            head = tuple(state["you"]["body"][0])
            if tuple(head) in [tuple(a) for a in state["apples"]]:
                return last_move
        return best
    return random.choice(safe)
