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


def valid_cell(pos, width, height):
    x, y = pos
    return 0 <= x < width and 0 <= y < height


def build_occupied(state):
    occupied = set()
    for agent_key in ("you", "opponent"):
        body = state.get(agent_key, {}).get("body") or []
        if len(body) > 1:
            for segment in body[:-1]:  # assume tail vacates
                occupied.add(tuple(segment))
    return occupied


def list_safe_moves(head, width, height, occupied):
    safe_moves = []
    for move_dir, delta in DIRECTIONS.items():
        nxt = add(head, delta)
        if not valid_cell(nxt, width, height):
            continue
        if nxt in occupied:
            continue
        safe_moves.append((move_dir, nxt))
    return safe_moves


def bfs_to_target(start, targets, width, height, occupied, max_depth=200):
    if not targets:
        return None
    queue = deque()
    queue.append((start, []))
    visited = {start}

    depth = 0
    while queue and depth < max_depth:
        for _ in range(len(queue)):
            current, path = queue.popleft()
            if current in targets and path:
                return path
            for move_dir, delta in DIRECTIONS.items():
                nxt = add(current, delta)
                if not valid_cell(nxt, width, height):
                    continue
                if nxt in visited or nxt in occupied:
                    continue
                visited.add(nxt)
                queue.append((nxt, path + [move_dir]))
        depth += 1
    return None


def flood_fill_area(start, occupied, width, height, limit=None):
    if limit is None:
        limit = width * height
    queue = deque([start])
    seen = {start}
    area = 0
    while queue and area < limit:
        current = queue.popleft()
        area += 1
        for delta in DIRECTIONS.values():
            neighbor = add(current, delta)
            if not valid_cell(neighbor, width, height):
                continue
            if neighbor in occupied or neighbor in seen:
                continue
            seen.add(neighbor)
            queue.append(neighbor)
    return area


def closest_distance(cell, targets, default):
    if not targets:
        return default
    return min(abs(cell[0] - ax) + abs(cell[1] - ay) for ax, ay in targets)


def opponent_head_neighbors(opponent_head, width, height):
    neighbors = set()
    if opponent_head is None:
        return neighbors
    for delta in DIRECTIONS.values():
        pos = add(opponent_head, delta)
        if valid_cell(pos, width, height):
            neighbors.add(pos)
    return neighbors


def is_head_on_risky(pos, state, width, height):
    opponent_body = state["opponent"].get("body") or []
    if not opponent_body:
        return False
    opponent_head = tuple(opponent_body[0])
    opp_neighbors = opponent_head_neighbors(opponent_head, width, height)
    if pos not in opp_neighbors:
        return False
    my_length = len(state["you"]["body"])
    opponent_length = len(opponent_body)
    return my_length <= opponent_length


def score_move(move_dir, nxt, state, occupied, width, height, apples):
    score = 0
    new_occupied = set(occupied)
    new_occupied.add(nxt)

    # Prefer moves into apples
    if nxt in apples:
        score += 40

    # Larger reachable area is safer
    area = flood_fill_area(nxt, new_occupied, width, height, limit=200)
    score += area * 2

    # Prefer being closer to apples but not desperate
    dist_to_apple = closest_distance(nxt, apples, width + height)
    score -= dist_to_apple * 3

    # Stay away from opponent head unless we can win head to head
    opponent_body = state["opponent"].get("body") or []
    opponent_head = tuple(opponent_body[0]) if opponent_body else None
    if opponent_head:
        head_dist = abs(nxt[0] - opponent_head[0]) + abs(nxt[1] - opponent_head[1])
        score += head_dist  # prefer distance
        if is_head_on_risky(nxt, state, width, height):
            score -= 40

    # Slight preference for keeping center to avoid getting trapped next to wall too early
    center = ((width - 1) / 2, (height - 1) / 2)
    center_dist = abs(nxt[0] - center[0]) + abs(nxt[1] - center[1])
    score -= center_dist * 0.5

    return score


def move(state: dict, ctx) -> str:
    width = state["width"]
    height = state["height"]
    apples = {tuple(a) for a in state["apples"]}
    head = tuple(state["you"]["body"][0])
    occupied = build_occupied(state)

    # Try to target apples via BFS path
    path = bfs_to_target(head, apples, width, height, occupied)
    if path:
        next_move = path[0]
        next_pos = add(head, DIRECTIONS[next_move])
        if not is_head_on_risky(next_pos, state, width, height):
            return next_move

    safe_moves = list_safe_moves(head, width, height, occupied)
    if safe_moves:
        best_move = None
        best_score = -float("inf")
        for move_dir, nxt in safe_moves:
            score = score_move(move_dir, nxt, state, occupied, width, height, apples)
            if score > best_score:
                best_score = score
                best_move = move_dir
        return best_move or safe_moves[0][0]

    if path:
        return path[0]

    # Desperation move if surrounded
    return random.choice(list(DIRECTIONS.keys()))
