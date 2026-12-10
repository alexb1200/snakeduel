import math
from collections import deque

DIRECTIONS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}


def neighbors(pos, width, height):
    x, y = pos
    for move, (dx, dy) in DIRECTIONS.items():
        nx, ny = x + dx, y + dy
        if 0 <= nx < width and 0 <= ny < height:
            yield move, (nx, ny)


def flood_area(start, obstacles, width, height, limit=None):
    queue = deque([start])
    seen = {tuple(start)}
    area = 0
    while queue:
        current = queue.popleft()
        if limit is not None and area >= limit:
            break
        area += 1
        for _, nxt in neighbors(current, width, height):
            t_nxt = tuple(nxt)
            if t_nxt in seen or t_nxt in obstacles:
                continue
            seen.add(t_nxt)
            queue.append(nxt)
    return area


def distance_to_nearest_apple(head, apples):
    if not apples:
        return None
    return min(abs(head[0] - ax) + abs(head[1] - ay) for ax, ay in apples)


def is_adjacent(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1


def evaluate_move(
    move_name,
    move_pos,
    head,
    own_body,
    opponent_head,
    opponent_body,
    apples,
    width,
    height,
    will_grow,
):
    apples_set = set(apples)
    new_body = [move_pos] + own_body[:]
    if not will_grow and new_body:
        new_body.pop()

    obstacles = set(opponent_body + new_body)
    # include opponent head to discourage head-on collisions
    obstacles.add(opponent_head)

    area = flood_area(move_pos, obstacles, width, height, limit=300)

    dist = distance_to_nearest_apple(move_pos, apples)
    apple_score = 0
    if dist is None:
        apple_score -= 1.5
    else:
        apple_score += 8 / (dist + 1)
        if dist <= 2:
            apple_score += 2

    if move_pos in apples_set:
        apple_score += 3  # immediate apple reward

    safe_score = 0
    if move_pos == opponent_head:
        safe_score -= 5
    elif is_adjacent(move_pos, opponent_head):
        safe_score -= 1.5

    bordering = sum(1 for _, nxt in neighbors(move_pos, width, height) if nxt not in obstacles)
    border_bonus = bordering * 0.4

    center_x = width / 2 - 0.5
    center_y = height / 2 - 0.5
    center_dist = math.hypot(move_pos[0] - center_x, move_pos[1] - center_y)
    center_score = max(0, 5 - center_dist) * 0.2

    total = (
        apple_score * 1.5
        + area * 0.35
        + border_bonus
        + center_score
        + safe_score
    )
    return total


def move(state, ctx):
    you = state["you"]
    opponent = state["opponent"]
    width = state["width"]
    height = state["height"]
    apples = [tuple(a) for a in state["apples"]]
    head = tuple(you["body"][0])
    own_body = [tuple(p) for p in you["body"]]
    opp_body = [tuple(p) for p in opponent["body"]]
    opp_head = tuple(opp_body[0])

    will_grow = head in apples
    occupied = set(own_body + opp_body)
    if not will_grow and own_body:
        occupied.discard(own_body[-1])

    valid_moves = []
    for move_name, nxt in neighbors(head, width, height):
        if nxt in occupied:
            continue
        valid_moves.append((move_name, nxt))

    if not valid_moves:
        # no safe move; pick any direction to avoid errors
        return "UP"

    best_score = -math.inf
    best_moves = []
    for move_name, nxt in valid_moves:
        score = evaluate_move(
            move_name,
            nxt,
            head,
            own_body,
            opp_head,
            opp_body,
            apples,
            width,
            height,
            will_grow=(nxt in apples),
        )
        if score > best_score:
            best_score = score
            best_moves = [move_name]
        elif score == best_score:
            best_moves.append(move_name)

    return best_moves[0] if len(best_moves) == 1 else best_moves[0]
