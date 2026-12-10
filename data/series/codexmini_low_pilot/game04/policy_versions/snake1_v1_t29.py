import random
from collections import deque

DIRECTIONS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}


def in_bounds(x, y, width, height):
    return 0 <= x < width and 0 <= y < height


def neighbors(pos, width, height):
    x, y = pos
    for move, (dx, dy) in DIRECTIONS.items():
        nx, ny = x + dx, y + dy
        if in_bounds(nx, ny, width, height):
            yield move, (nx, ny)


def build_blocked(state):
    blocked = set(tuple(segment) for segment in state["you"]["body"])
    you_tail = tuple(state["you"]["body"][-1]) if state["you"]["body"] else None
    apples = {tuple(a) for a in state["apples"]}
    if state["turn"] and you_tail is not None and you_tail not in apples:
        blocked.discard(you_tail)

    blocked.update(tuple(segment) for segment in state["opponent"]["body"])
    opp_tail = tuple(state["opponent"]["body"][-1]) if state["opponent"]["body"] else None
    if state["turn"] and opp_tail is not None and opp_tail not in apples:
        blocked.discard(opp_tail)

    return blocked


def find_path(start, goals, width, height, blocked):
    if not goals:
        return []
    queue = deque([(tuple(start), [])])
    visited = {tuple(start)}
    while queue:
        current, path = queue.popleft()
        if current in goals:
            return path
        for move_name, next_pos in neighbors(current, width, height):
            if next_pos in blocked or next_pos in visited:
                continue
            queue.append((next_pos, path + [move_name]))
            visited.add(next_pos)
    return []


def reachable_area(start, width, height, blocked, limit=400):
    queue = deque([tuple(start)])
    visited = {tuple(start)}
    count = 0
    while queue and count < limit:
        current = queue.popleft()
        count += 1
        for _, nxt in neighbors(current, width, height):
            if nxt in blocked or nxt in visited:
                continue
            visited.add(nxt)
            queue.append(nxt)
    return len(visited)


def potential_conflict(target, opponent_body, width, height):
    head = tuple(opponent_body[0])
    opp_neighbors = {pos for _, pos in neighbors(head, width, height)}
    return target in opp_neighbors


def move(state, ctx):
    width = state["width"]
    height = state["height"]
    you = state["you"]
    apples = {tuple(a) for a in state["apples"]}
    head = tuple(you["body"][0])
    blocked = build_blocked(state)

    opponent = state["opponent"]
    opponent_head = tuple(opponent["body"][0])
    opponent_neighbors = {pos for _, pos in neighbors(opponent_head, width, height)}

    safe_moves = []
    for move_name, (dx, dy) in DIRECTIONS.items():
        nx, ny = head[0] + dx, head[1] + dy
        if not in_bounds(nx, ny, width, height):
            continue
        if (nx, ny) in blocked:
            continue
        if (nx, ny) == opponent_head and len(opponent["body"]) <= len(you["body"]):
            continue
        safe_moves.append((move_name, (nx, ny)))

    if not safe_moves:
        return random.choice(list(DIRECTIONS.keys()))

    path_to_apple = find_path(head, apples, width, height, blocked)
    if path_to_apple:
        candidate = path_to_apple[0]
        if any(move_name == candidate for move_name, _ in safe_moves):
            return candidate

    best_move = None
    best_score = -float("inf")
    for move_name, target in safe_moves:
        future_blocked = set(blocked)
        future_blocked.add(target)
        area = reachable_area(target, width, height, future_blocked)

        dist = min(
            abs(target[0] - ax) + abs(target[1] - ay) for ax, ay in apples
        ) if apples else width + height

        conflict_penalty = 0
        if target in opponent_neighbors:
            # If opponent could move into the same cell, penalize heavily unless we are longer
            conflict_penalty = -15 if len(opponent["body"]) >= len(you["body"]) else -5

        apple_bonus = 0
        if target in apples:
            apple_bonus = 30

        score = area - dist * 2 + conflict_penalty + apple_bonus
        if score > best_score:
            best_score = score
            best_move = move_name

    return best_move if best_move else random.choice([move_name for move_name, _ in safe_moves])
