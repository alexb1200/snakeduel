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
    return 0 <= pos[0] < width and 0 <= pos[1] < height


def neighbors(pos, width, height):
    for delta in DIRECTIONS.values():
        nxt = add(pos, delta)
        if valid_cell(nxt, width, height):
            yield nxt


def build_occupied(state):
    occupied = set()
    for agent in ("you", "opponent"):
        body = state.get(agent, {}).get("body") or []
        for segment in body:
            occupied.add(tuple(segment))
    return occupied


def safe_moves(state, width, height, apples):
    my_body = state["you"]["body"]
    if not my_body:
        return []
    head = tuple(my_body[0])
    tail = tuple(my_body[-1])
    occupied = build_occupied(state)
    safe = []

    second = tuple(my_body[1]) if len(my_body) > 1 else None

    for move_dir, delta in DIRECTIONS.items():
        nxt = add(head, delta)
        if not valid_cell(nxt, width, height):
            continue
        if second and nxt == second:
            continue
        if nxt in occupied:
            if nxt == tail and nxt not in apples:
                # tail will vacate
                pass
            else:
                continue
        safe.append((move_dir, nxt))
    return safe


def bfs_to_targets(start, targets, width, height, occupied, max_depth=500):
    if not targets:
        return None
    queue = deque([(start, [])])
    visited = {start}

    while queue:
        current, path = queue.popleft()
        if current in targets and path:
            return path
        if len(path) >= max_depth:
            continue
        for move_dir, delta in DIRECTIONS.items():
            nxt = add(current, delta)
            if not valid_cell(nxt, width, height):
                continue
            if nxt in visited:
                continue
            if nxt in occupied:
                continue
            visited.add(nxt)
            queue.append((nxt, path + [move_dir]))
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
        for neighbor in neighbors(current, width, height):
            if neighbor in occupied or neighbor in seen:
                continue
            seen.add(neighbor)
            queue.append(neighbor)
    return area


def closest_distance(cell, targets, default):
    if not targets:
        return default
    return min(abs(cell[0] - ax) + abs(cell[1] - ay) for ax, ay in targets)


def area_after_move(nxt, occupied, tail, grows, width, height):
    new_occupied = set(occupied)
    new_occupied.add(nxt)
    if not grows and tail is not None:
        new_occupied.discard(tail)
    return flood_fill_area(nxt, new_occupied, width, height, limit=(width * height) // 2)


def is_risky_against_opponent(next_pos, state, opponent_head, my_len, opp_len):
    if not opponent_head:
        return False
    head_dist = abs(next_pos[0] - opponent_head[0]) + abs(next_pos[1] - opponent_head[1])
    if head_dist > 1:
        return False
    return my_len <= opp_len


def evaluate_move(move_pos, state, occupied, apples, width, height, opponent_head, opponent_len):
    my_body = state["you"]["body"]
    my_tail = tuple(my_body[-1])
    my_len = len(my_body)
    grows = move_pos in apples
    score = 0

    if grows:
        score += 210
    else:
        score += 10

    area = area_after_move(move_pos, occupied, my_tail, grows, width, height)
    score += area * 3

    dist_to_apple = closest_distance(move_pos, apples, width + height)
    score -= dist_to_apple * 3

    center = ((width - 1) / 2, (height - 1) / 2)
    center_dist = abs(move_pos[0] - center[0]) + abs(move_pos[1] - center[1])
    score -= center_dist * 0.8

    if opponent_head:
        dist_head = abs(move_pos[0] - opponent_head[0]) + abs(move_pos[1] - opponent_head[1])
        score += max(0, (5 - dist_head) * 2)
        if is_risky_against_opponent(move_pos, state, opponent_head, my_len, opponent_len):
            score -= 130

    if my_len > opponent_len + 2:
        tail_dist = abs(move_pos[0] - my_tail[0]) + abs(move_pos[1] - my_tail[1])
        score += max(0, 8 - tail_dist)

    if move_pos[0] in (0, width - 1) or move_pos[1] in (0, height - 1):
        if my_len < 5:
            score += 5
        else:
            score -= 6

    score += random.uniform(-1.5, 1.5)
    return score


def move(state: dict, ctx) -> str:
    width = state["width"]
    height = state["height"]
    apples = {tuple(a) for a in state["apples"]}
    my_body = state["you"]["body"]
    if not my_body:
        return random.choice(list(DIRECTIONS.keys()))
    head = tuple(my_body[0])

    occupied = build_occupied(state)
    tail = tuple(my_body[-1])

    opponent_body = state["opponent"].get("body") or []
    opponent_head = tuple(opponent_body[0]) if opponent_body else None
    opponent_len = len(opponent_body)

    occupied_for_bfs = set(occupied)
    if tail:
        occupied_for_bfs.discard(tail)

    path = bfs_to_targets(head, apples, width, height, occupied_for_bfs)
    if path:
        next_move = path[0]
        next_pos = add(head, DIRECTIONS[next_move])
        if not is_risky_against_opponent(next_pos, state, opponent_head, len(my_body), opponent_len):
            if next_pos not in occupied or (tail and next_pos == tail and next_pos not in apples):
                return next_move

    safe = safe_moves(state, width, height, apples)
    if safe:
        best_move = None
        best_score = -float("inf")
        for move_dir, nxt in safe:
            score = evaluate_move(nxt, state, occupied, apples, width, height, opponent_head, opponent_len)
            if score > best_score:
                best_score = score
                best_move = move_dir
        if best_move:
            return best_move

    if path:
        return path[0]

    return random.choice(list(DIRECTIONS.keys()))
