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


def add(pos, delta):
    return pos[0] + delta[0], pos[1] + delta[1]


def neighbors(pos):
    x, y = pos
    for move, (dx, dy) in DIRECTIONS.items():
        yield move, (x + dx, y + dy)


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
    you_head = tuple(state["you"]["body"][0])
    occupied = build_occupancy(state, include_tail=False)
    moves = []
    for move, nxt in neighbors(you_head):
        if not in_bounds(nxt, width, height):
            continue
        if nxt in occupied:
            continue
        moves.append(move)
    return moves


def opponent_next_head_positions(state):
    width, height = state["width"], state["height"]
    opp_body = [tuple(p) for p in state["opponent"]["body"]]
    opp_head = opp_body[0]
    opp_tail = opp_body[-1] if len(opp_body) else None
    positions = set()
    for _, nxt in neighbors(opp_head):
        if not in_bounds(nxt, width, height):
            continue
        if nxt in opp_body and nxt != opp_tail:
            continue
        positions.add(nxt)
    return positions


def bfs(start, targets, state, occupancy=None, max_cells=1000):
    width, height = state["width"], state["height"]
    target_set = {tuple(t) for t in targets}
    queue = deque([(tuple(start), [])])
    visited = {tuple(start)}
    while queue:
        current, path = queue.popleft()
        if current in target_set or (not targets and len(path) >= max_cells):
            return path
        for move, nxt in neighbors(current):
            if not in_bounds(nxt, width, height):
                continue
            if nxt in visited:
                continue
            if occupancy and nxt in occupancy:
                continue
            visited.add(nxt)
            queue.append((nxt, path + [move]))
    return []


def flood_fill(start, state, occupancy=None, max_cells=1000):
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
            if nxt in visited:
                continue
            if nxt in occupancy:
                continue
            visited.add(nxt)
            queue.append(nxt)
    return area


def avoid_head_to_head(move, state):
    you_head = tuple(state["you"]["body"][0])
    nxt = add(you_head, DIRECTIONS[move])
    opponent_positions = opponent_next_head_positions(state)
    if nxt in opponent_positions:
        return False
    return True


def evaluate_moves(state):
    you_head = tuple(state["you"]["body"][0])
    apples = state["apples"]
    safe = safe_moves(state)
    if not safe:
        return []
    candidates = []
    opponent_occupancy = set(tuple(p) for p in state["opponent"]["body"])
    for move in safe:
        delta = DIRECTIONS[move]
        nxt_head = add(you_head, delta)
        occupied = build_occupancy(state, include_tail=False, simulate_head=nxt_head)

        path = bfs(nxt_head, apples, state, occupancy=occupied)
        area = flood_fill(nxt_head, state, occupancy=occupied)
        head_to_head_penalty = 0 if avoid_head_to_head(move, state) else -100
        distance_score = 0
        if path:
            distance_score = max(0, 40 - len(path))
        score = distance_score + area * 0.08 + head_to_head_penalty + random.random() * 0.01
        candidates.append(
            {
                "move": move,
                "score": score,
                "distance": len(path) if path else 100,
                "path_to_apple": path,
                "area": area,
            }
        )
    if not candidates:
        return []
    candidates.sort(key=lambda c: (-c["score"], c["distance"], c["move"]))
    return candidates


def move(state, ctx):
    safe = safe_moves(state)
    if not safe:
        if state["move_history"]:
            return state["move_history"][-1]["you"]
        return "UP"

    candidates = evaluate_moves(state)
    if not candidates:
        return random.choice(safe)

    best = candidates[0]
    if best["path_to_apple"]:
        return best["move"]

    recent = state["move_history"][-1]["you"] if state["move_history"] else None
    if recent and recent in safe:
        return recent

    return best["move"]
