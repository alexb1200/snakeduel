import heapq
from collections import deque

DIRECTIONS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}
REVERSE = {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"}


def add(pos, delta):
    return pos[0] + delta[0], pos[1] + delta[1]


def in_bounds(pos, width, height):
    return 0 <= pos[0] < width and 0 <= pos[1] < height


def neighbors(pos):
    for delta in DIRECTIONS.values():
        yield add(pos, delta)


def flood_fill_size(start, blocked, width, height, limit=None):
    queue = deque([start])
    seen = {start}
    while queue:
        pos = queue.popleft()
        if limit is not None and len(seen) >= limit:
            break
        for nxt in neighbors(pos):
            if (
                in_bounds(nxt, width, height)
                and nxt not in seen
                and nxt not in blocked
            ):
                seen.add(nxt)
                queue.append(nxt)
    return len(seen)


def bfs_distance(start, targets, blocked, width, height, max_steps=None):
    queue = deque([(start, 0)])
    seen = {start}
    target_set = set(targets)
    while queue:
        pos, dist = queue.popleft()
        if pos in target_set:
            return dist
        if max_steps is not None and dist >= max_steps:
            continue
        for nxt in neighbors(pos):
            if (
                in_bounds(nxt, width, height)
                and nxt not in seen
                and nxt not in blocked
            ):
                seen.add(nxt)
                queue.append((nxt, dist + 1))
    return None


def reachable_apples(start, apples, blocked, width, height, max_depth=30):
    q = deque([(start, 0)])
    seen = {start}
    distances = {}
    while q:
        pos, dist = q.popleft()
        if pos in apples and pos not in distances:
            distances[pos] = dist
            if len(distances) == len(apples):
                break
        if dist >= max_depth:
            continue
        for nxt in neighbors(pos):
            if (
                in_bounds(nxt, width, height)
                and nxt not in seen
                and nxt not in blocked
            ):
                seen.add(nxt)
                q.append((nxt, dist + 1))
    return distances


def evaluate_move(
    direction,
    you_head,
    you_tail,
    opponent_head,
    apples,
    blocked,
    width,
    height,
    prev_move,
):
    delta = DIRECTIONS[direction]
    next_head = add(you_head, delta)

    if not in_bounds(next_head, width, height):
        return None

    blocked_next = set(blocked)
    eats = next_head in apples

    if not eats and you_tail in blocked_next:
        blocked_next.remove(you_tail)

    if next_head in blocked_next:
        return None

    blocked_next.add(next_head)

    area = flood_fill_size(next_head, blocked_next, width, height)
    small_space_penalty = 0
    if area <= 12:
        small_space_penalty = (12 - area) * 7
    elif area <= 18:
        small_space_penalty = (18 - area) * 2

    apple_distances = reachable_apples(
        next_head, set(apples), blocked_next, width, height
    )
    apple_bonus = 0
    if apple_distances:
        best = min(apple_distances.values())
        apple_bonus += 120 / (best + 1)
        apple_bonus += sum(max(0, 25 - d * 4) for d in sorted(apple_distances.values())[:3])
    else:
        apple_bonus -= 5

    opponent_distance = bfs_distance(
        next_head,
        [opponent_head],
        blocked_next,
        width,
        height,
        max_steps=12,
    )
    opponent_penalty = 0
    opponent_reward = 0
    if opponent_distance is not None:
        if opponent_distance == 0:
            opponent_penalty += 300
        elif opponent_distance <= 2:
            opponent_penalty += 150
        elif opponent_distance <= 5:
            opponent_penalty += 60
        else:
            opponent_reward += max(0, 40 - (opponent_distance - 5) * 8)

    move_continuity = 0
    if prev_move:
        if direction == prev_move:
            move_continuity += 3
        elif direction == REVERSE[prev_move]:
            move_continuity -= 6
        else:
            move_continuity += 1

    score = (
        apple_bonus * 1.4
        + area * 1.3
        - small_space_penalty
        - opponent_penalty
        + opponent_reward
        + move_continuity
    )

    tie_breaker = (-area, apple_distances.get(next_head, float("inf")))
    return {"direction": direction, "score": score, "tie": tie_breaker}


def move(state, ctx):
    width = state["width"]
    height = state["height"]
    you = state["you"]
    opponent = state["opponent"]
    apples = [tuple(a) for a in state["apples"]]
    you_body = [tuple(p) for p in you["body"]]
    opponent_body = [tuple(p) for p in opponent["body"]]
    you_head = you_body[0]
    you_tail = you_body[-1]
    opponent_head = opponent_body[0]
    history = state.get("move_history", [])
    prev_move = history[-1]["you"] if history else None

    blocked = set(you_body + opponent_body)

    candidates = []
    for direction in DIRECTIONS:
        if prev_move and REVERSE.get(prev_move) == direction:
            continue
        assessment = evaluate_move(
            direction,
            you_head,
            you_tail,
            opponent_head,
            apples,
            blocked,
            width,
            height,
            prev_move,
        )
        if assessment:
            candidates.append(assessment)

    if not candidates:
        for direction in DIRECTIONS:
            nxt = add(you_head, DIRECTIONS[direction])
            if in_bounds(nxt, width, height) and nxt not in blocked:
                return direction
        return "UP"

    candidates.sort(key=lambda mv: (mv["score"],) + mv["tie"], reverse=True)
    return candidates[0]["direction"]
