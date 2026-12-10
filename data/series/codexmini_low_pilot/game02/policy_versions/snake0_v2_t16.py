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


def tail_will_vacate(snake):
    return snake["score"] == len(snake["body"]) - 1


def flood_fill(start, blocked, width, height):
    queue = deque([start])
    seen = {start}
    while queue:
        pos = queue.popleft()
        for delta in DIRECTIONS.values():
            nxt = add(pos, delta)
            if in_bounds(nxt, width, height) and nxt not in seen and nxt not in blocked:
                seen.add(nxt)
                queue.append(nxt)
    return len(seen)


def bfs_distance(start, targets, blocked, width, height):
    queue = deque([(start, 0)])
    seen = {start}
    targets_set = set(targets)
    while queue:
        pos, dist = queue.popleft()
        if pos in targets_set:
            return dist
        for delta in DIRECTIONS.values():
            nxt = add(pos, delta)
            if in_bounds(nxt, width, height) and nxt not in seen and nxt not in blocked:
                seen.add(nxt)
                queue.append((nxt, dist + 1))
    return None


def valid_moves(head, prev_move=None):
    for direction, delta in DIRECTIONS.items():
        if prev_move and direction == OPPOSITE.get(prev_move):
            continue
        yield direction, add(head, delta)


def move(state, ctx):
    width = state["width"]
    height = state["height"]
    you = state["you"]
    opponent = state["opponent"]
    apples = [tuple(a) for a in state["apples"]]

    you_body = [tuple(p) for p in you["body"]]
    opponent_body = [tuple(p) for p in opponent["body"]]

    you_head = you_body[0]
    opponent_head = opponent_body[0]

    you_tail = you_body[-1]
    opponent_tail = opponent_body[-1]

    history = state.get("move_history", [])
    prev_move = history[-1]["you"] if history else None

    you_tail_vacates = tail_will_vacate(you)
    opponent_tail_vacates = tail_will_vacate(opponent)

    base_blocked = set(you_body + opponent_body)
    reachable_blocked = set(base_blocked)
    if you_tail_vacates:
        reachable_blocked.discard(you_tail)

    # Precompute opponent possible moves
    opponent_blocked = set(opponent_body)
    if opponent_tail_vacates:
        opponent_blocked.discard(opponent_tail)

    opponent_moves = []
    for direction, nxt in valid_moves(opponent_head):
        if in_bounds(nxt, width, height) and nxt not in opponent_blocked:
            opponent_moves.append(nxt)

    in_danger_moves = set(opponent_moves)

    candidate_moves = []
    for direction, nxt in valid_moves(you_head, prev_move):
        if not in_bounds(nxt, width, height):
            continue

        occupied = set(base_blocked)
        if you_tail_vacates and nxt != you_tail:
            occupied.discard(you_tail)

        if nxt in occupied:
            continue

        blocked_after = set(occupied)
        blocked_after.add(nxt)

        if you_tail_vacates and nxt != you_tail:
            blocked_after.discard(you_tail)

        reachable_apples = [apple for apple in apples if apple != nxt]
        distance = bfs_distance(nxt, reachable_apples, blocked_after, width, height)
        if distance is None and apples:
            distance_score = 100
        else:
            distance_score = distance if distance is not None else 0

        area = flood_fill(nxt, blocked_after, width, height)

        opponent_area = 0
        if opponent_moves:
            opponent_area = max(
                flood_fill(pos, opponent_blocked.union({pos}), width, height)
                for pos in opponent_moves
            )

        hostile = nxt in in_danger_moves
        behind = you["score"] < opponent["score"]

        hostility_penalty = 5 if hostile and behind else (1 if hostile else 0)

        apple_priority = len(apples) - distance_score if distance_score else len(apples)

        score = (
            hostility_penalty,
            distance_score,
            -(area - opponent_area),
            -area,
            -apple_priority,
            random.random(),
        )
        candidate_moves.append((score, direction))

    if candidate_moves:
        candidate_moves.sort()
        for score, direction in candidate_moves:
            if score[0] == 0:
                return direction
        return candidate_moves[0][1]

    for direction, nxt in valid_moves(you_head, prev_move):
        if in_bounds(nxt, width, height) and nxt not in occupied:
            return direction
    return random.choice(list(DIRECTIONS.keys()))
