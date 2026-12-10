import math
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


def flood_fill(start, blocked, width, height, limit=None):
    queue = deque([start])
    seen = {start}
    while queue:
        pos = queue.popleft()
        if limit is not None and len(seen) >= limit:
            return len(seen)
        for nxt in neighbors(pos):
            if (
                in_bounds(nxt, width, height)
                and nxt not in seen
                and nxt not in blocked
            ):
                seen.add(nxt)
                queue.append(nxt)
    return len(seen)


def bfs(start, targets, blocked, width, height, max_steps=None):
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


def reachable_apples(start, apples, blocked, width, height):
    q = deque([start])
    seen = {start}
    dist = {start: 0}
    found = {}
    while q:
        pos = q.popleft()
        if pos in apples:
            found[pos] = dist[pos]
            if len(found) == len(apples):
                break
        for nxt in neighbors(pos):
            if (
                in_bounds(nxt, width, height)
                and nxt not in seen
                and nxt not in blocked
            ):
                seen.add(nxt)
                dist[nxt] = dist[pos] + 1
                q.append(nxt)
    return found


def evaluate_direction(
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

    my_area = flood_fill(next_head, blocked_next, width, height, limit=width * height)
    opp_area = flood_fill(opponent_head, blocked_next, width, height, limit=width * height)
    area_advantage = my_area - opp_area

    apples_map = reachable_apples(
        next_head, set(apples), blocked_next, width, height
    )
    apple_scores = sorted(apples_map.values())
    apple_score = 0
    chase_bonus = 0
    if apple_scores:
        apple_score = 140 / (apple_scores[0] + 2)
        chase_bonus = sum(max(0, 48 - d * 4) for d in apple_scores[:3])
    else:
        apple_score = 10
        chase_bonus = -5

    opp_dist = bfs(
        next_head,
        [opponent_head],
        blocked_next,
        width,
        height,
        max_steps=10,
    )
    threat = 0
    opponent_distance_score = 0
    if opp_dist is not None:
        if opp_dist == 0:
            threat += 500
        elif opp_dist <= 2:
            threat += 180
        elif opp_dist <= 4:
            threat += 90
        else:
            threat += max(0, 40 - (opp_dist - 4) * 8)

        # Encourage controlled aggression when we can reach opponent quickly but aren't under immediate threat.
        if opp_dist <= 5:
            opponent_distance_score = max(0, 40 - opp_dist * 5)

    safety_score = my_area * 0.6
    if my_area < 12:
        safety_score -= 50
    if flood_fill(next_head, blocked_next, width, height, limit=20) < 8:
        safety_score -= 30

    move_bonus = 0
    if prev_move:
        if direction == prev_move:
            move_bonus += 2
        elif direction == REVERSE[prev_move]:
            move_bonus -= 5
        else:
            move_bonus += 1

    score = (
        apple_score * 1.65
        + chase_bonus * 0.6
        + safety_score * 0.35
        + area_advantage * 1.2
        - threat
        + opponent_distance_score
        + move_bonus
    )

    tie_breaker = (
        apple_scores[0] if apple_scores else float("inf"),
        my_area,
    )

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
    prev_move = state.get("move_history", [])
    prev_move = prev_move[-1]["you"] if prev_move else None

    blocked = set(you_body + opponent_body)

    candidates = []
    for direction in DIRECTIONS:
        if prev_move and REVERSE.get(prev_move) == direction:
            continue
        assessment = evaluate_direction(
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
