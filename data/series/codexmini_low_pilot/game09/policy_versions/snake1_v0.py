import random
from collections import deque

DIRECTIONS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def in_bounds(pos, width, height):
    x, y = pos
    return 0 <= x < width and 0 <= y < height


def neighbors(pos, width, height):
    for d, delta in DIRECTIONS.items():
        new_pos = add(pos, delta)
        if in_bounds(new_pos, width, height):
            yield d, new_pos


def bfs(start, targets, blocked, width, height):
    queue = deque([(start, [])])
    visited = {start}
    while queue:
        current, path = queue.popleft()
        if current in targets:
            return path
        for d, nxt in neighbors(current, width, height):
            if nxt in blocked or nxt in visited:
                continue
            visited.add(nxt)
            queue.append((nxt, path + [d]))
    return []


def reachable_space(start, blocked, width, height, limit=None):
    queue = deque([start])
    visited = {start}
    count = 0
    while queue:
        current = queue.popleft()
        count += 1
        if limit and count >= limit:
            break
        for _, nxt in neighbors(current, width, height):
            if nxt in blocked or nxt in visited:
                continue
            visited.add(nxt)
            queue.append(nxt)
    return count


def safe_next_heads(opponent_body, width, height):
    head = tuple(opponent_body[0])
    body = set(tuple(cell) for cell in opponent_body)
    next_heads = set()
    for _, nxt in neighbors(head, width, height):
        if nxt not in body:
            next_heads.add(nxt)
    return next_heads


def filter_safe_moves(head, blocked, width, height, opponent_next_heads):
    safe = []
    for d, nxt in neighbors(head, width, height):
        if nxt in blocked:
            continue
        if nxt in opponent_next_heads:
            continue
        safe.append((d, nxt))
    return safe


def move_direction_towards_space(head, move_option, blocked, width, height):
    _, nxt = move_option
    new_blocked = blocked | {nxt}
    space = reachable_space(nxt, new_blocked, width, height)
    return space


def move(state, ctx):
    width = state["width"]
    height = state["height"]
    head = tuple(state["you"]["body"][0])
    own_body = [tuple(cell) for cell in state["you"]["body"][1:]]
    opponent_body = [tuple(cell) for cell in state["opponent"]["body"]]

    blocked = set(own_body + opponent_body)
    apples = {tuple(apple) for apple in state["apples"]}

    opponent_next_heads = safe_next_heads(opponent_body, width, height)

    if apples:
        path = bfs(head, apples, blocked, width, height)
        if path:
            next_move = path[0]
            next_pos = add(head, DIRECTIONS[next_move])
            if next_pos not in opponent_next_heads:
                return next_move

    safe_moves = filter_safe_moves(head, blocked, width, height, opponent_next_heads)
    if safe_moves:
        best = max(safe_moves, key=lambda opt: move_direction_towards_space(head, opt, blocked, width, height))
        return best[0]

    for d, nxt in neighbors(head, width, height):
        if nxt not in blocked:
            return d

    return random.choice(list(DIRECTIONS.keys()))
