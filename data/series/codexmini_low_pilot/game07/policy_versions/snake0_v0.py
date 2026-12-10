import random
from collections import deque

DIRS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}
OPPOSITE = {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"}


def neighbors(pos):
    x, y = pos
    for dir_name, (dx, dy) in DIRS.items():
        yield dir_name, (x + dx, y + dy)


def bfs_shortest(start, targets, blocked, width, height):
    queue = deque([(start, [])])
    seen = {tuple(start)}
    while queue:
        pos, path = queue.popleft()
        if pos in targets:
            return path
        for dir_name, nxt in neighbors(pos):
            nx, ny = nxt
            if (
                0 <= nx < width
                and 0 <= ny < height
                and nxt not in blocked
                and tuple(nxt) not in seen
            ):
                seen.add(tuple(nxt))
                queue.append((nxt, path + [dir_name]))
    return None


def reachable_cells(start, blocked, width, height, depth_limit=200):
    queue = deque([start])
    seen = {start}
    while queue and len(seen) < depth_limit:
        pos = queue.popleft()
        for _, nxt in neighbors(pos):
            nx, ny = nxt
            if (
                0 <= nx < width
                and 0 <= ny < height
                and nxt not in blocked
                and nxt not in seen
            ):
                seen.add(nxt)
                queue.append(nxt)
    return len(seen)


def avoid_head_on(head, direction, opponent_head, opponent_moves):
    dx, dy = DIRS[direction]
    nxt = (head[0] + dx, head[1] + dy)
    return nxt != opponent_head or nxt not in opponent_moves


def move(state, ctx):
    you = state["you"]
    opponent = state["opponent"]
    width = state["width"]
    height = state["height"]
    apples = [tuple(a) for a in state["apples"]]
    head = tuple(you["body"][0])
    tail = tuple(you["body"][-1])
    blocked = set(tuple(p) for p in you["body"][1:] + opponent["body"])
    opponent_head = tuple(opponent["body"][0])
    opponent_blocks = set(tuple(p) for p in opponent["body"][1:])

    if not apples:
        return random.choice(list(DIRS.keys()))

    opponent_moves = set(
        nxt
        for _, nxt in neighbors(opponent_head)
        if 0 <= nxt[0] < width
        and 0 <= nxt[1] < height
        and nxt not in opponent_blocks
    )

    path = bfs_shortest(head, set(apples), blocked, width, height)

    def best_safe_direction():
        best = None
        best_score = -1
        for dir_name, (dx, dy) in DIRS.items():
            nxt = (head[0] + dx, head[1] + dy)
            if not (0 <= nxt[0] < width and 0 <= nxt[1] < height):
                continue
            if nxt in blocked:
                continue
            if not avoid_head_on(head, dir_name, opponent_head, opponent_moves):
                continue
            ate = nxt in apples
            new_blocked = set(blocked)
            if not ate and tail in new_blocked:
                new_blocked.discard(tail)
            score = reachable_cells(nxt, new_blocked, width, height)
            if score > best_score:
                best_score = score
                best = dir_name
        if best is not None:
            return best
        for dir_name in DIRS:
            if avoid_head_on(head, dir_name, opponent_head, opponent_moves):
                nxt = (head[0] + DIRS[dir_name][0], head[1] + DIRS[dir_name][1])
                if 0 <= nxt[0] < width and 0 <= nxt[1] < height and nxt not in blocked:
                    return dir_name
        return random.choice(list(DIRS.keys()))

    direction = None
    if path:
        direction = path[0]
        dx, dy = DIRS[direction]
        next_cell = (head[0] + dx, head[1] + dy)
        if next_cell in blocked or not avoid_head_on(head, direction, opponent_head, opponent_moves):
            direction = None

    if direction is None:
        direction = best_safe_direction()

    if len(state["move_history"]) > 0:
        prev = state["move_history"][-1]["you"]
        if OPPOSITE.get(prev) == direction:
            for dir_name, (dx, dy) in DIRS.items():
                if dir_name == prev or dir_name == OPPOSITE[prev]:
                    continue
                nxt = (head[0] + dx, head[1] + dy)
                if not (0 <= nxt[0] < width and 0 <= nxt[1] < height):
                    continue
                if nxt in blocked:
                    continue
                if avoid_head_on(head, dir_name, opponent_head, opponent_moves):
                    direction = dir_name
                    break

    return direction
