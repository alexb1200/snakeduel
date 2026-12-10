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


def predict_opponent_moves(state):
    head = tuple(state["opponent"]["body"][0])
    safe = []
    occ = build_occupancy(state, include_tail=False)
    for move, nxt in neighbors(head):
        if not in_bounds(nxt):
            continue
        if nxt in occ:
            continue
        safe.append(nxt)
    return safe


def move(state, ctx):
    head = tuple(state["you"]["body"][0])
    opponent_head = tuple(state["opponent"]["body"][0]) if state["opponent"]["body"] else None
    apples = [tuple(a) for a in state["apples"]]
    safe = safe_moves(state)

    if not safe:
        # no safe move, repeat previous if possible
        if state["move_history"]:
            return state["move_history"][-1]["you"]
        return "UP"

    occ_base = build_occupancy(state, include_tail=False)

    target_paths = []
    for move in safe:
        nxt = add(head, DIRECTIONS[move])
        occ_sim = build_occupancy(state, include_tail=False, simulate_head=nxt)

        path = bfs(nxt, apples, occ_sim)
        path_len = len(path) if path else float("inf")

        # reachable area heuristic
        reachable = area_reachable(nxt, occ_sim)

        score = 0.0

        # apple proximity: value shorter path heavily
        if path is not None:
            score += max(0, 50 - path_len * 2)
        else:
            dists = [abs(nxt[0] - a[0]) + abs(nxt[1] - a[1]) for a in apples]
            if dists:
                score += max(0, 20 - min(dists) * 1.5)

        # reward more open area
        score += min(reachable, 60) * 0.4

        # discourage stepping into danger zone near opponent head if we can't escape
        if opponent_head:
            opp_dist = abs(nxt[0] - opponent_head[0]) + abs(nxt[1] - opponent_head[1])
            score += opp_dist * 0.5
            if nxt == opponent_head:
                score -= 200
            elif opp_dist == 1:
                opp_moves = predict_opponent_moves(state)
                if nxt not in opp_moves:
                    score += 5  # opponent cannot block us here
                else:
                    score -= 15  # potential head-on

        # encourage center and avoid edges that trap
        edge_dist = min(nxt[0], WIDTH - 1 - nxt[0], nxt[1], HEIGHT - 1 - nxt[1])
        score += edge_dist * 0.2

        # last move bias away from oscillation by penalizing opposite direction
        last_move = state["move_history"][-1]["you"] if state["move_history"] else None
        if last_move and move == OPPOSITE.get(last_move):
            score -= 5

        score += random.uniform(0, 0.01)

        target_paths.append(
            {
                "move": move,
                "score": score,
                "path_len": path_len,
                "reachable": reachable,
            }
        )

    target_paths.sort(key=lambda x: (-x["score"], x["path_len"], -x["reachable"]))
    best_move = target_paths[0]["move"]

    # if we have a safe alternative but still want to avoid immediate clash, check neighbor collision
    if opponent_head:
        nxt_best = add(head, DIRECTIONS[best_move])
        nxt_opp_moves = predict_opponent_moves(state)
        if nxt_best in nxt_opp_moves:
            # try to find a move that avoids head-on if possible
            for candidate in target_paths[1:]:
                alternative = add(head, DIRECTIONS[candidate["move"]])
                if alternative not in nxt_opp_moves:
                    best_move = candidate["move"]
                    break

    return best_move
