import random
from collections import deque

DIRECTIONS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}

OPPOSITE = {
    "UP": "DOWN",
    "DOWN": "UP",
    "LEFT": "RIGHT",
    "RIGHT": "LEFT",
}


def add(pos, delta):
    return pos[0] + delta[0], pos[1] + delta[1]


def in_bounds(pos, width, height):
    return 0 <= pos[0] < width and 0 <= pos[1] < height


def flood_fill_size(start, blocked, width, height):
    queue = deque([start])
    seen = {start}
    size = 0
    while queue:
        pos = queue.popleft()
        size += 1
        for delta in DIRECTIONS.values():
            nxt = add(pos, delta)
            if (
                in_bounds(nxt, width, height)
                and nxt not in seen
                and nxt not in blocked
            ):
                seen.add(nxt)
                queue.append(nxt)
    return size


def bfs_distance(start, targets, blocked, width, height):
    queue = deque([(start, 0)])
    seen = {start}
    targets = set(targets)
    while queue:
        pos, dist = queue.popleft()
        if pos in targets:
            return dist
        for delta in DIRECTIONS.values():
            nxt = add(pos, delta)
            if in_bounds(nxt, width, height) and nxt not in seen and nxt not in blocked:
                seen.add(nxt)
                queue.append((nxt, dist + 1))
    return None


def valid_moves(head, blocked, prev_move=None):
    moves = []
    for direction, delta in DIRECTIONS.items():
        if prev_move and direction == OPPOSITE.get(prev_move):
            continue
        nxt = add(head, delta)
        moves.append((direction, nxt))
    return moves


def move(state, ctx):
    width = state["width"]
    height = state["height"]
    you = state["you"]
    opponent = state["opponent"]
    apples = {tuple(a) for a in state["apples"]}

    you_body = [tuple(p) for p in you["body"]]
    you_head = you_body[0]
    you_tail = you_body[-1]
    opponent_body = [tuple(p) for p in opponent["body"]]
    opponent_head = opponent_body[0]
    opponent_tail = opponent_body[-1]

    blocked_base = set(you_body + opponent_body)

    history = state.get("move_history", [])
    prev_move = history[-1]["you"] if history else None

    tail_will_vacate = you["score"] == len(you_body) - 1
    occupied = set(you_body + opponent_body)
    if tail_will_vacate:
        occupied.discard(you_tail)

    candidate_moves = []
    for direction, nxt in valid_moves(you_head, occupied, prev_move):
        if not in_bounds(nxt, width, height):
            continue
        if nxt in occupied:
            continue
        blocked_after = set(blocked_base)
        blocked_after.add(nxt)
        if tail_will_vacate and nxt != you_tail:
            blocked_after.discard(you_tail)

        opponent_blocked = set(opponent_body)
        opp_tail_will_vacate = opponent["score"] == len(opponent_body) - 1
        if opp_tail_will_vacate:
            opponent_blocked.discard(opponent_tail)

        opponent_moves = []
        for opp_dir, opp_nxt in valid_moves(opponent_head, opponent_blocked):
            if (
                in_bounds(opp_nxt, width, height)
                and opp_nxt not in opponent_blocked
            ):
                opponent_moves.append(opp_nxt)

        hostile = False
        for opp_nxt in opponent_moves:
            if opp_nxt == nxt:
                hostile = True
                break

        area = flood_fill_size(nxt, blocked_after, width, height)
        dist = bfs_distance(nxt, apples, blocked_after, width, height)
        dist_score = -dist if dist is not None else -100

        opponent_area = 0
        if opponent_moves:
            opponent_area = max(
                flood_fill_size(pos, opponent_blocked.union({pos}), width, height)
                for pos in opponent_moves
            )
        area_diff = area - opponent_area

        score = (
            hostile,  # avoid hostile collisions
            -area_diff,
            -area,
            dist_score,
            random.random(),
        )
        candidate_moves.append((score, direction))

    if candidate_moves:
        candidate_moves.sort()
        for score, direction in candidate_moves:
            if not score[0]:
                return direction
        return candidate_moves[0][1]

    # fallback: any safe move without considering hostility
    for direction, nxt in valid_moves(you_head, occupied, prev_move):
        if in_bounds(nxt, width, height) and nxt not in occupied:
            return direction
    return random.choice(list(DIRECTIONS.keys()))
