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


def bfs_distance(start, targets, obstacles, width, height, max_depth=200):
    if not targets:
        return None
    target_set = {tuple(t) for t in targets}
    queue = deque([(start, 0)])
    seen = {tuple(start)}
    while queue:
        current, dist = queue.popleft()
        if tuple(current) in target_set:
            return dist
        if dist >= max_depth:
            continue
        for _, nxt in neighbors(current, width, height):
            t_nxt = tuple(nxt)
            if t_nxt in seen or t_nxt in obstacles:
                continue
            seen.add(t_nxt)
            queue.append((nxt, dist + 1))
    return None


def is_adjacent(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1


def evaluate_move(
    move_name,
    move_pos,
    head,
    own_body,
    opponent_body,
    opponent_head,
    apples,
    width,
    height,
):
    obstacles = set(opponent_body + own_body)
    if own_body:
        obstacles.discard(own_body[-1])
    obstacles.discard(move_pos)  # ensure move tile counted for area

    area = flood_area(move_pos, obstacles, width, height, limit=400)

    dist = bfs_distance(move_pos, apples, obstacles | {opponent_head}, width, height, max_depth=200)
    apple_score = 0
    apples_set = {tuple(a) for a in apples}
    if move_pos in apples_set:
        apple_score += 16
        dist = 0
    elif dist is not None:
        apple_score += 10 / (dist + 1)
        if dist <= 2:
            apple_score += 4
    else:
        apple_score -= 1.5

    # discourage clashing with opponent head / adjacency
    safe_score = 0
    if move_pos == opponent_head:
        safe_score -= 6
    elif is_adjacent(move_pos, opponent_head):
        safe_score -= 2.5

    # encourage open space / avoid dead ends
    dead_end_penalty = 0
    if area < len(own_body) * 1.5:
        dead_end_penalty = -4

    bordering = sum(1 for _, nxt in neighbors(move_pos, width, height) if tuple(nxt) not in obstacles)
    border_bonus = bordering * 0.3

    center_x = width / 2 - 0.5
    center_y = height / 2 - 0.5
    center_dist = math.hypot(move_pos[0] - center_x, move_pos[1] - center_y)
    center_score = max(0, 5 - center_dist) * 0.25

    total = (
        apple_score
        + area * 0.25
        + border_bonus
        + center_score
        + safe_score
        + dead_end_penalty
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

    occupied = set(own_body + opp_body)
    if own_body:
        occupied.discard(own_body[-1])

    valid_moves = []
    for move_name, nxt in neighbors(head, width, height):
        if nxt in occupied:
            continue
        valid_moves.append((move_name, nxt))

    if not valid_moves:
        return "UP"

    best_score = -math.inf
    best_moves = []
    for move_name, nxt in valid_moves:
        score = evaluate_move(
            move_name,
            nxt,
            head,
            own_body,
            opp_body,
            opp_head,
            apples,
            width,
            height,
        )
        if score > best_score:
            best_score = score
            best_moves = [move_name]
        elif score == best_score:
            best_moves.append(move_name)

    return best_moves[0] if best_moves else "UP"
