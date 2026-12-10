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


def inside(width, height, pos):
    x, y = pos
    return 0 <= x < width and 0 <= y < height


def bfs_path(start, goals, obstacles, width, height):
    queue = deque()
    queue.append((start, []))
    seen = {start}
    while queue:
        current, path = queue.popleft()
        if current in goals:
            return path
        for move_dir, delta in DIRECTIONS.items():
            nxt = add(current, delta)
            if (
                inside(width, height, nxt)
                and nxt not in obstacles
                and nxt not in seen
            ):
                seen.add(nxt)
                queue.append((nxt, path + [move_dir]))
    return None


def flood_fill(start, obstacles, width, height, limit=200):
    queue = deque([start])
    seen = {start}
    count = 0
    while queue and count < limit:
        current = queue.popleft()
        count += 1
        for delta in DIRECTIONS.values():
            nxt = add(current, delta)
            if (
                inside(width, height, nxt)
                and nxt not in obstacles
                and nxt not in seen
            ):
                seen.add(nxt)
                queue.append(nxt)
    return count


def move(state, ctx):
    width = state["width"]
    height = state["height"]
    you_body = [tuple(p) for p in state["you"]["body"]]
    you_head = you_body[0]
    opponent_body = [tuple(p) for p in state["opponent"]["body"]]
    apples = {tuple(a) for a in state["apples"]}

    if len(you_body) > 1:
        your_obstacles = set(you_body[:-1])
    else:
        your_obstacles = set()
    if len(opponent_body) > 1:
        opponent_obstacles = set(opponent_body[:-1])
    else:
        opponent_obstacles = set(opponent_body)

    # Avoid unsafe squares like opponent head adjacency when possible
    opponent_head = opponent_body[0]
    unsafe = {opponent_head}
    for delta in DIRECTIONS.values():
        nxt = add(opponent_head, delta)
        if inside(width, height, nxt):
            unsafe.add(nxt)

    obstacles = your_obstacles | opponent_obstacles

    path = bfs_path(you_head, apples, obstacles, width, height)
    if path:
        next_head = add(you_head, DIRECTIONS[path[0]])
        if next_head not in unsafe:
            return path[0]

    moves = []
    for move_dir, delta in DIRECTIONS.items():
        nxt = add(you_head, delta)
        if not inside(width, height, nxt):
            continue
        if nxt in obstacles:
            continue
        moves.append((move_dir, nxt))

    if not moves:
        return random.choice(list(DIRECTIONS.keys()))

    best_move = None
    best_score = -float("inf")
    for move_dir, nxt in moves:
        area = flood_fill(nxt, obstacles | {nxt}, width, height)
        dist_to_apple = min(
            (abs(nxt[0] - ax) + abs(nxt[1] - ay)) for ax, ay in apples
        ) if apples else width + height
        score = area - dist_to_apple * 0.2
        if nxt not in unsafe:
            score += 1.0
        if score > best_score:
            best_score = score
            best_move = move_dir

    if best_move:
        return best_move

    return moves[0][0]
