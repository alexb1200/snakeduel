import json
import os
from collections import deque

DIRECTIONS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}
REVERSE = {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"}
MEMORY_FILE = ".snake_memory.json"


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def add(pos, delta):
    return (pos[0] + delta[0], pos[1] + delta[1])


def in_bounds(pos, width, height):
    return 0 <= pos[0] < width and 0 <= pos[1] < height


def load_memory():
    if not os.path.exists(MEMORY_FILE):
        return {}
    try:
        with open(MEMORY_FILE, "r") as f:
            data = json.load(f)
            return data
    except Exception:
        return {}


def save_memory(data):
    try:
        with open(MEMORY_FILE, "w") as f:
            json.dump(data, f)
    except Exception:
        pass


def flood_fill_size(start, blocked, width, height, limit=None):
    queue = deque([start])
    seen = {start}
    while queue:
        pos = queue.popleft()
        if limit is not None and len(seen) >= limit:
            break
        for delta in DIRECTIONS.values():
            nxt = add(pos, delta)
            if (
                in_bounds(nxt, width, height)
                and nxt not in seen
                and nxt not in blocked
            ):
                seen.add(nxt)
                queue.append(nxt)
    return len(seen)


def shortest_apple_distance(start, apples, blocked, width, height, max_depth=100):
    queue = deque([(start, 0)])
    seen = {start}
    apple_set = {tuple(a) for a in apples}
    while queue:
        pos, dist = queue.popleft()
        if pos in apple_set:
            return dist
        if dist >= max_depth:
            continue
        for delta in DIRECTIONS.values():
            nxt = add(pos, delta)
            if (
                in_bounds(nxt, width, height)
                and nxt not in seen
                and nxt not in blocked
            ):
                seen.add(nxt)
                queue.append((nxt, dist + 1))
    return None


def evaluate_move(
    direction,
    you_head,
    you_body,
    opponent_body,
    opponent_head,
    apples,
    width,
    height,
    prev_move,
    memory,
    you_score,
    opponent_score,
):
    delta = DIRECTIONS[direction]
    next_head = add(you_head, delta)

    if not in_bounds(next_head, width, height):
        return None

    blocked = set(you_body + opponent_body)
    if len(you_body) > 1 and next_head != you_body[-1]:
        blocked.discard(you_body[-1])

    if next_head in blocked:
        return None

    newly_blocked = set(blocked)
    newly_blocked.add(next_head)

    area = flood_fill_size(next_head, newly_blocked, width, height, limit=400)

    apple_dist = shortest_apple_distance(
        next_head, apples, newly_blocked, width, height
    )

    # Score components
    score = area * 0.5

    if apple_dist is not None:
        score += 120 / (apple_dist + 1)
        score += max(0, 20 - apple_dist * 2)
    else:
        score -= 5

    # Consider opponent contest over apples
    opponent_distances = []
    for apple in apples:
        opponent_dist = manhattan(opponent_head, apple)
        our_dist = manhattan(next_head, apple)
        if our_dist < opponent_dist:
            score += 8
        elif our_dist == opponent_dist:
            score += 4
        elif opponent_dist + 2 <= our_dist:
            score -= 4
        opponent_distances.append(opponent_dist)

    if apple_dist is not None and opponent_distances:
        min_opponent = min(opponent_distances)
        if apple_dist < min_opponent:
            score += 15
        elif apple_dist == min_opponent:
            score += 6
        elif apple_dist > min_opponent and apple_dist - min_opponent <= 1:
            score += 1
        else:
            score -= 2

    # Avoid being too close to opponent head when losing
    head_separation = manhattan(next_head, opponent_head)
    if head_separation <= 1 and you_score <= opponent_score:
        score -= 18
    elif head_separation <= 1:
        score -= 8

    # Encourage forward continuity
    if prev_move:
        if direction == prev_move:
            score += 5
        elif direction == REVERSE.get(prev_move):
            score -= 10
        else:
            score += 1

    tie_breaker = (
        apple_dist if apple_dist is not None else float("inf"),
        -area,
        head_separation,
    )

    # Penalize repeated traps from memory
    prev_area = memory.get("area")
    prev_head = tuple(memory.get("head", (-1, -1)))
    if prev_area is not None and next_head == prev_head:
        if area < prev_area - 4:
            score -= 30
    if prev_area is not None:
        if area < max(prev_area - 5, 0):
            score -= 10

    return {"direction": direction, "score": score, "tie": tie_breaker, "area": area}


def move(state, ctx):
    width = state["width"]
    height = state["height"]
    you = state["you"]
    opponent = state["opponent"]
    you_body = [tuple(p) for p in you["body"]]
    you_head = you_body[0]
    opponent_body = [tuple(p) for p in opponent["body"]]
    opponent_head = opponent_body[0]
    apples = [tuple(a) for a in state["apples"]]
    history = state.get("move_history", [])
    prev_move = history[-1]["you"] if history else None
    memory = load_memory()

    valid = []
    for direction in DIRECTIONS:
        if prev_move and direction == REVERSE.get(prev_move):
            continue
        assessment = evaluate_move(
            direction,
            you_head,
            you_body,
            opponent_body,
            opponent_head,
            apples,
            width,
            height,
            prev_move,
            memory,
            you["score"],
            opponent["score"],
        )
        if assessment:
            valid.append(assessment)

    if not valid:
        for direction in DIRECTIONS:
            nxt = add(you_head, DIRECTIONS[direction])
            if in_bounds(nxt, width, height):
                return direction
        return "UP"

    valid.sort(
        key=lambda ent: (ent["score"], -ent["tie"][0], ent["tie"][1], -ent["tie"][2]),
        reverse=True,
    )
    choice = valid[0]
    memory_to_save = {"head": choice and choice["direction"] and add(you_head, DIRECTIONS[choice["direction"]]), "area": choice.get("area")}
    save_memory(memory_to_save)
    return choice["direction"]
