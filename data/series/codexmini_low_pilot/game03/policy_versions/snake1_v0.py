import random
from collections import deque

DIRECTIONS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}


def in_bounds(pos, width, height):
    x, y = pos
    return 0 <= x < width and 0 <= y < height


def add(pos, move):
    return pos[0] + move[0], pos[1] + move[1]


def neighbors(pos):
    x, y = pos
    for move, (dx, dy) in DIRECTIONS.items():
        yield move, (x + dx, y + dy)


def build_occupancy(state, include_tail=True):
    you_body = [tuple(p) for p in state["you"]["body"]]
    opp_body = [tuple(p) for p in state["opponent"]["body"]]
    occupied = set(you_body + opp_body)
    if include_tail:
        tail = you_body[-1]
        occupied.discard(tail)
    return occupied


def safe_moves(state):
    width = state["width"]
    height = state["height"]
    you_head = tuple(state["you"]["body"][0])
    occupied = build_occupancy(state, include_tail=False)
    safe = []
    for move, nxt in neighbors(you_head):
        if not in_bounds(nxt, width, height):
            continue
        if nxt in occupied:
            continue
        safe.append(move)
    return safe


def opponent_next_head_positions(state):
    opp_head = tuple(state["opponent"]["body"][0])
    opp_body = set(tuple(p) for p in state["opponent"]["body"])
    opp_tail = tuple(state["opponent"]["body"][-1])
    positions = set()
    width = state["width"]
    height = state["height"]
    for _, nxt in neighbors(opp_head):
        if not in_bounds(nxt, width, height):
            continue
        if nxt in opp_body and nxt != opp_tail:
            continue
        positions.add(nxt)
    return positions


def bfs_path(start, targets, state, occupancy=None):
    """Return path moves from start to any target (first found)."""
    width = state["width"]
    height = state["height"]
    if occupancy is None:
        occupancy = build_occupancy(state, include_tail=False)
    target_set = {tuple(t) for t in targets}
    queue = deque([(tuple(start), [])])
    visited = {tuple(start)}
    while queue:
        current, path = queue.popleft()
        if current in target_set:
            return path
        for move, nxt in neighbors(current):
            if not in_bounds(nxt, width, height):
                continue
            if nxt in visited:
                continue
            if nxt in occupancy:
                continue
            visited.add(nxt)
            queue.append((nxt, path + [move]))
    return []


def flood_fill_area(start, state, ignore_tail=True, max_cells=200):
    width = state["width"]
    height = state["height"]
    occupancy = build_occupancy(state, include_tail=not ignore_tail)
    queue = deque([tuple(start)])
    visited = {tuple(start)}
    area = 0
    while queue and area < max_cells:
        current = queue.popleft()
        area += 1
        for _, nxt in neighbors(current):
            if not in_bounds(nxt, width, height):
                continue
            if nxt in visited:
                continue
            if nxt in occupancy:
                continue
            visited.add(nxt)
            queue.append(nxt)
    return area


def prefer_move_by_history(move_history, candidates):
    if not move_history:
        return None
    last = move_history[-1]["you"]
    if last in candidates:
        return last
    return None


def evaluate_moves(state):
    you_head = tuple(state["you"]["body"][0])
    apples = state["apples"]
    safe = safe_moves(state)
    if not safe:
        return []
    opponent_positions = opponent_next_head_positions(state)
    candidates = []
    for move in safe:
        delta = DIRECTIONS[move]
        nxt_head = add(you_head, delta)
        if nxt_head in opponent_positions:
            continue
        occupancy = build_occupancy(state, include_tail=False)
        # simulate moving into apple: if we move onto apple, tail doesn't free that turn
        if list(nxt_head) in apples:
            occupancy.add(tuple(state["you"]["body"][-1]))
        path = bfs_path(nxt_head, apples, state, occupancy=occupancy)
        area = flood_fill_area(nxt_head, state, ignore_tail=True)
        distance_score = 0
        if path:
            distance_score = max(0, 50 - len(path))
        score = distance_score + area * 0.1 + random.random() * 0.01
        candidates.append(
            {
                "move": move,
                "score": score,
                "path": path,
                "area": area,
            }
        )
    if not candidates:
        return []
    candidates.sort(key=lambda c: (-c["score"], c["move"]))
    return candidates


def move(state, ctx):
    safe = safe_moves(state)
    if not safe:
        # no safe moves, just keep the last direction or default up
        if state["move_history"]:
            return state["move_history"][-1]["you"]
        return "UP"

    candidates = evaluate_moves(state)

    if not candidates:
        return random.choice(safe)

    # Check if we have a clear apple path from best candidate
    best = candidates[0]
    if best["path"]:
        return best["move"]

    history_pref = prefer_move_by_history(state["move_history"], safe)
    if history_pref:
        return history_pref

    return best["move"]
