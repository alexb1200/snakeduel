import random
from collections import deque


DIRS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}


def neighbors(pos, width, height):
    x, y = pos
    for d, (dx, dy) in DIRS.items():
        nx, ny = x + dx, y + dy
        if 0 <= nx < width and 0 <= ny < height:
            yield d, (nx, ny)


def get_occupied(state, include_tail=True):
    you = state["you"]["body"]
    opp = state["opponent"]["body"]
    occupied = set()

    if you:
        limit = len(you) if include_tail else len(you) - 1
        occupied.update(map(tuple, you[:limit]))
    if opp:
        occupied.update(map(tuple, opp))
    return occupied


def opponent_threats(opponent):
    threats = set()
    if opponent["alive"] and opponent["body"]:
        head = tuple(opponent["body"][0])
        threats.add(head)
        for _, pos in neighbors(head, 10, 10):
            threats.add(pos)
    return threats


def bfs_to_targets(start, goals, width, height, occupied, unsafe):
    queue = deque([(start, [])])
    visited = {start}
    while queue:
        current, path = queue.popleft()
        if current in goals:
            return path
        for d, nxt in neighbors(current, width, height):
            if nxt in visited or nxt in occupied or nxt in unsafe:
                continue
            visited.add(nxt)
            queue.append((nxt, path + [d]))
    return None


def flood_fill_area(start, width, height, occupied, unsafe, limit=600):
    queue = deque([start])
    visited = {start}
    count = 0
    while queue and count < limit:
        current = queue.popleft()
        count += 1
        for _, nxt in neighbors(current, width, height):
            if nxt in visited or nxt in occupied or nxt in unsafe:
                continue
            visited.add(nxt)
            queue.append(nxt)
    return count


def best_safe_direction(state, head, occupied, unsafe, opponent_head):
    width = state["width"]
    height = state["height"]
    best_dir = None
    best_score = -1
    for d, (dx, dy) in DIRS.items():
        nxt = (head[0] + dx, head[1] + dy)
        if (
            not (0 <= nxt[0] < width and 0 <= nxt[1] < height)
            or nxt in occupied
            or nxt in unsafe
        ):
            continue
        # Prioritize distance from opponent head to avoid head-on conflicts.
        score = flood_fill_area(nxt, width, height, occupied | {nxt}, unsafe, limit=400)
        if opponent_head:
            score += abs(opponent_head[0] - nxt[0]) + abs(opponent_head[1] - nxt[1])
        if score > best_score:
            best_score = score
            best_dir = d
    return best_dir


def move(state, ctx):
    width = state["width"]
    height = state["height"]
    head = tuple(state["you"]["body"][0])
    apples = set(map(tuple, state["apples"]))

    occupied = get_occupied(state, include_tail=False)
    opponent = state["opponent"]
    opponent_head = tuple(opponent["body"][0]) if opponent["body"] else None
    unsafe = opponent_threats(opponent)

    path = bfs_to_targets(head, apples, width, height, occupied, unsafe)
    if path:
        next_move = path[0]
        return next_move

    # If no path to apple, try safest direction using area estimate.
    fallback = best_safe_direction(state, head, occupied, unsafe, opponent_head)
    if fallback:
        return fallback

    # Last resort: pick any safe direction ignoring flood fill.
    for d, nxt in neighbors(head, width, height):
        if nxt not in occupied and nxt not in unsafe:
            return d

    # As ultimate fallback move in any legal direction.
    for d, nxt in neighbors(head, width, height):
        if nxt not in occupied:
            return d

    return "UP"
