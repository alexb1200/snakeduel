import random
from collections import deque

DIRECTIONS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}


def adjacent(cell, direction):
    dx, dy = DIRECTIONS[direction]
    return (cell[0] + dx, cell[1] + dy)


def inside(cell, width, height):
    x, y = cell
    return 0 <= x < width and 0 <= y < height


def bfs_path(start, goals, width, height, blocked):
    queue = deque([(start, [])])
    seen = {start}
    goal_set = set(goals)
    while queue:
        current, path = queue.popleft()
        if current in goal_set:
            return path
        for direction in DIRECTIONS:
            nxt = adjacent(current, direction)
            if (
                inside(nxt, width, height)
                and nxt not in blocked
                and nxt not in seen
            ):
                seen.add(nxt)
                queue.append((nxt, path + [direction]))
    return None


def safe_moves(head, width, height, occupied):
    moves = []
    for direction in DIRECTIONS:
        nxt = adjacent(head, direction)
        if inside(nxt, width, height) and nxt not in occupied:
            moves.append(direction)
    return moves


def avoid_head_on(head, future_moves, opponent_head):
    # If tails can move, prefer moves that don't go adjacent to opponent head
    safe = []
    for move in future_moves:
        nxt = adjacent(head, move)
        if manhattan(opponent_head, nxt) > 0:
            safe.append(move)
    return safe if safe else future_moves


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def move(state, ctx):
    width = state["width"]
    height = state["height"]
    my_body = [tuple(cell) for cell in state["you"]["body"]]
    opp_body = [tuple(cell) for cell in state["opponent"]["body"]]
    head = my_body[0]
    apples = [tuple(cell) for cell in state["apples"]]

    occupied = set(opp_body + my_body[1:])
    moves = safe_moves(head, width, height, occupied)
    if not moves:
        # Risky move: go anywhere valid
        for direction in DIRECTIONS:
            nxt = adjacent(head, direction)
            if inside(nxt, width, height):
                return direction
        return "UP"

    # avoid immediate head-on heuristics
    opponent_head = tuple(state["opponent"]["body"][0])
    moves = avoid_head_on(head, moves, opponent_head)

    # chase closest apple
    if apples:
        path = bfs_path(head, apples, width, height, occupied)
        if path:
            return path[0]

    # follow own tail if possible
    tail_target = my_body[-1]
    path = bfs_path(head, [tail_target], width, height, occupied)
    if path:
        return path[0]

    # keep direction
    if state["move_history"]:
        last = state["move_history"][-1]["you"]
        if last in moves:
            return last

    return random.choice(moves)
