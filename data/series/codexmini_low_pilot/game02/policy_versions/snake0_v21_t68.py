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


def reachable_distances(start, apples, blocked, width, height, max_depth=40):
    queue = deque([(start, 0)])
    seen = {start}
    distances = {}
    while queue:
        pos, dist = queue.popleft()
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
                queue.append((nxt, dist + 1))
    return distances


def simulate_step(head, body, apples, direction, width, height):
    delta = DIRECTIONS[direction]
    next_head = add(head, delta)
    if not in_bounds(next_head, width, height):
        return None
    eats = next_head in apples
    new_body = [next_head] + body[:-1] if not eats else [next_head] + body
    if eats:
        new_apples = set(apples)
        new_apples.remove(next_head)
    else:
        new_apples = set(apples)
    occupied = set(new_body)
    return {
        "head": next_head,
        "body": new_body,
        "apples": new_apples,
        "eats": eats,
        "occupied": occupied,
    }


def evaluate_state(head, apples, blocked, width, height):
    area = flood_fill_size(head, blocked, width, height)
    apple_distances = reachable_distances(head, apples, blocked, width, height, max_depth=30)
    apple_bonus = 0
    if apple_distances:
        best = min(apple_distances.values())
        apple_bonus += 100 / (best + 1)
        apple_bonus += sum(max(0, 30 - d * 3) for d in sorted(apple_distances.values())[:2])
    else:
        apple_bonus -= 10
        best = float("inf")
    return {"area": area, "apple_bonus": apple_bonus, "best_apple": best}


def evaluate_sequence(
    initial_direction,
    head,
    body,
    apples,
    opponent_head,
    width,
    height,
    prev_move,
):
    first = simulate_step(head, body, apples, initial_direction, width, height)
    if not first:
        return None
    blocked = set(first["body"])
    snake_score = 0
    base_eval = evaluate_state(
        first["head"],
        first["apples"],
        blocked,
        width,
        height,
    )
    snake_score += base_eval["area"] * 1.2
    snake_score += base_eval["apple_bonus"]
    if first["eats"]:
        snake_score += 40
    opponent_distance = abs(first["head"][0] - opponent_head[0]) + abs(
        first["head"][1] - opponent_head[1]
    )
    if opponent_distance <= 2:
        snake_score -= 60
    elif opponent_distance <= 5:
        snake_score -= 20
    else:
        snake_score += min(15, (opponent_distance - 5) * 2)

    continuity = 0
    if prev_move:
        if initial_direction == prev_move:
            continuity += 3
        elif initial_direction == REVERSE.get(prev_move):
            continuity -= 6
        else:
            continuity += 1
    snake_score += continuity

    # Second-step lookahead (greedy)
    best_second = -float("inf")
    second_tie = float("inf")
    for direction in DIRECTIONS:
        if direction == REVERSE.get(initial_direction):
            continue
        second = simulate_step(
            first["head"],
            first["body"],
            first["apples"],
            direction,
            width,
            height,
        )
        if not second:
            continue
        next_blocked = set(second["body"])
        second_eval = evaluate_state(
            second["head"],
            second["apples"],
            next_blocked,
            width,
            height,
        )
        second_score = second_eval["area"] * 0.8 + second_eval["apple_bonus"] * 0.9
        if second["eats"]:
            second_score += 25
        dist = abs(second["head"][0] - opponent_head[0]) + abs(
            second["head"][1] - opponent_head[1]
        )
        second_score -= max(0, 30 - dist * 3)
        second_score += 1.5  # bias to keep options open
        tie = second_eval["best_apple"]
        total = second_score
        if total > best_second or (total == best_second and tie < second_tie):
            best_second = total
            second_tie = tie

    if best_second > -float("inf"):
        snake_score += best_second * 0.65
    else:
        # prefer moves with more space if no second move possible
        snake_score += base_eval["area"] * 0.3

    tie_breaker = (-base_eval["area"], base_eval["best_apple"])
    return {
        "direction": initial_direction,
        "score": snake_score,
        "tie": tie_breaker,
    }


def move(state, ctx):
    width = state["width"]
    height = state["height"]
    you = state["you"]
    opponent = state["opponent"]
    apples = {tuple(a) for a in state["apples"]}
    you_body = [tuple(p) for p in you["body"]]
    opponent_body = [tuple(p) for p in opponent["body"]]
    you_head = you_body[0]
    you_tail = you_body[-1]
    opponent_head = opponent_body[0]
    history = state.get("move_history", [])
    prev_move = history[-1]["you"] if history else None

    blocked = set(you_body + opponent_body)
    if len(you_body) > 1:
        blocked.discard(you_tail)

    candidates = []
    for direction in DIRECTIONS:
        if prev_move and direction == REVERSE.get(prev_move):
            continue
        next_pos = add(you_head, DIRECTIONS[direction])
        if not in_bounds(next_pos, width, height):
            continue
        if next_pos in blocked:
            continue
        assessment = evaluate_sequence(
            direction,
            you_head,
            you_body,
            apples,
            opponent_head,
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
