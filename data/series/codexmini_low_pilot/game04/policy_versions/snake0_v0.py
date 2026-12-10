import random
from collections import deque


def get_occupied(state):
    you = state["you"]["body"]
    opp = state["opponent"]["body"]
    occupied = set()

    if you:
        occupied.update(map(tuple, you[:-1]))  # leave tail potentially freeing
    if opp:
        occupied.update(map(tuple, opp))
    return occupied


def neighbors(pos, width, height):
    x, y = pos
    for d, (dx, dy) in [
        ("UP", (0, 1)),
        ("DOWN", (0, -1)),
        ("LEFT", (-1, 0)),
        ("RIGHT", (1, 0)),
    ]:
        nx, ny = x + dx, y + dy
        if 0 <= nx < width and 0 <= ny < height:
            yield d, (nx, ny)


def bfs_path(start, goals, width, height, occupied, unsafe):
    queue = deque()
    queue.append((start, []))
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


def opponent_head_threats(opponent):
    threats = set()
    if opponent["alive"] and opponent["body"]:
        head = tuple(opponent["body"][0])
        threats.add(head)
        for _, pos in neighbors(head, 10, 10):
            threats.add(pos)
    return threats


def safest_direction(head, width, height, occupied, unsafe, opponent_head):
    best = None
    best_score = -1
    for d, nxt in neighbors(head, width, height):
        if nxt in occupied or nxt in unsafe:
            continue
        score = 0
        if opponent_head:
            ox, oy = opponent_head
            score = abs(nxt[0] - ox) + abs(nxt[1] - oy)
        if best is None or score > best_score:
            best = d
            best_score = score
    return best


def move(state, ctx):
    width = state["width"]
    height = state["height"]
    head = tuple(state["you"]["body"][0])
    apples = {tuple(a) for a in state["apples"]}
    occupied = get_occupied(state)

    opponent = state["opponent"]
    opponent_head = tuple(opponent["body"][0]) if opponent["body"] else None
    unsafe = opponent_head_threats(opponent)

    path = bfs_path(head, apples, width, height, occupied, unsafe)
    if path:
        return path[0]

    fallback = safest_direction(head, width, height, occupied, unsafe, opponent_head)
    if fallback:
        return fallback

    for d, nxt in neighbors(head, width, height):
        if nxt not in occupied:
            return d

    return "UP"
