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
    """
    Build blocked set from both snakes, accounting for tail vacating.
    """
    blocked = set()
    for segment in state["you"]["body"]:
        blocked.add(tuple(segment))
    you_tail = tuple(state["you"]["body"][-1]) if state["you"]["body"] else None
    # if tail will move (no apple there), allow entering
    if state["turn"] and you_tail is not None and tuple(state["you"]["body"][-1]) not in {tuple(a) for a in state["apples"]}:
        blocked.discard(you_tail)
    for segment in state["opponent"]["body"]:
        blocked.add(tuple(segment))
    opp_tail = tuple(state["opponent"]["body"][-1]) if state["opponent"]["body"] else None
    if state["turn"] and opp_tail is not None and tuple(state["opponent"]["body"][-1]) not in {tuple(a) for a in state["apples"]}:
        blocked.discard(opp_tail)
    return blocked


def find_path(start, goals, width, height, blocked):
    if not goals:
        return []
    queue = deque([(tuple(start), [])])
    visited = {tuple(start)}
    while queue:
        (x, y), path = queue.popleft()
        for move_name, (nx, ny) in neighbors((x, y), width, height):
            if (nx, ny) in blocked or (nx, ny) in visited:
                continue
            new_path = path + [move_name]
            if (nx, ny) in goals:
                return new_path
            visited.add((nx, ny))
            queue.append(((nx, ny), new_path))
    return []


def reachable_area(start, width, height, blocked, budget=400):
    queue = deque([start])
    visited = {start}
    count = 0
    while queue and count < budget:
        x, y = queue.popleft()
        count += 1
        for _, (nx, ny) in neighbors((x, y), width, height):
            if (nx, ny) in blocked or (nx, ny) in visited:
                continue
            visited.add((nx, ny))
            queue.append((nx, ny))
    return len(visited)


def snake_next_head_positions(body, width, height):
    head = tuple(body[0])
    positions = set()
    for _, (nx, ny) in neighbors(head, width, height):
        positions.add((nx, ny))
    return positions


def move(state, ctx):
    width = state["width"]
    height = state["height"]
    you = state["you"]
    apples = {tuple(a) for a in state["apples"]}
    head = tuple(you["body"][0])
    blocked = build_blocked(state)

    # Avoid moving directly into opponent possible head positions when there is risk.
    opponent_head = tuple(state["opponent"]["body"][0])
    opponent_future = snake_next_head_positions(state["opponent"]["body"], width, height)

    safe_moves = []
    for move_name, (dx, dy) in DIRECTIONS.items():
        nx, ny = head[0] + dx, head[1] + dy
        if not in_bounds(nx, ny, width, height):
            continue
        if (nx, ny) in blocked:
            continue
        # avoid head-on collision
        if (nx, ny) == opponent_head and len(state["opponent"]["body"]) <= len(you["body"]):
            continue
        safe_moves.append((move_name, (nx, ny)))

    if not safe_moves:
        # No safe moves, return arbitrary move.
        return random.choice(list(DIRECTIONS.keys()))

    path = find_path(head, apples, width, height, blocked)
    if path:
        direct_move = path[0]
        # ensure direct move is safe
        for move_name, _ in safe_moves:
            if direct_move == move_name:
                return direct_move

    best_move = None
    best_score = -float("inf")
    for move_name, target in safe_moves:
        future_blocked = set(blocked)
        future_blocked.add(target)
        area = reachable_area(target, width, height, future_blocked)
        dist = min(abs(target[0] - ax) + abs(target[1] - ay) for ax, ay in apples) if apples else 0
        head_penalty = -5 if target in opponent_future else 0
        score = area - dist * 2 + head_penalty
        if score > best_score:
            best_score = score
            best_move = move_name

    if best_move is not None:
        return best_move

    return random.choice([move_name for move_name, _ in safe_moves])
