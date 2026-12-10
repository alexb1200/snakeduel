import random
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


def flood_area(start, obstacles, width, height, limit=400):
    queue = deque([start])
    seen = {tuple(start)}
    count = 0
    while queue and count < limit:
        current = queue.popleft()
        count += 1
        for _, nxt in neighbors(current, width, height):
            t_nxt = tuple(nxt)
            if t_nxt in seen or t_nxt in obstacles:
                continue
            seen.add(t_nxt)
            queue.append(nxt)
    return count


def bfs_shortest(start, targets, obstacles, width, height, limit=400):
    queue = deque([(start, 0)])
    seen = {tuple(start)}
    target_set = {tuple(t) for t in targets}
    while queue:
        current, dist = queue.popleft()
        if tuple(current) in target_set:
            return dist
        if dist >= limit:
            continue
        for _, nxt in neighbors(current, width, height):
            t_nxt = tuple(nxt)
            if t_nxt in seen or t_nxt in obstacles:
                continue
            seen.add(t_nxt)
            queue.append((nxt, dist + 1))
    return None


def avoid_opponent_head(move_pos, opp_head, opp_neighbors):
    if move_pos == opp_head:
        return -5.0
    if move_pos in opp_neighbors:
        return -2.0
    return 0.0


def move(state, ctx):
    you = state["you"]
    opponent = state["opponent"]
    width = state["width"]
    height = state["height"]
    apples = [tuple(a) for a in state["apples"]]
    apple_set = set(apples)
    head = tuple(you["body"][0])
    own_body = [tuple(p) for p in you["body"]]
    opp_body = [tuple(p) for p in opponent["body"]]
    opp_head = tuple(opp_body[0])

    will_grow = head in apple_set
    occupied = set(own_body + opp_body)
    if not will_grow and own_body:
        occupied.discard(own_body[-1])

    opp_neighbors = {opp_head}
    for _, nxt in neighbors(opp_head, width, height):
        opp_neighbors.add(nxt)

    valid_moves = []
    for move_name, nxt in neighbors(head, width, height):
        if nxt in occupied:
            continue
        valid_moves.append((move_name, nxt))

    if not valid_moves:
        return random.choice(list(DIRECTIONS.keys()))

    base_obstacles = set(occupied)
    base_obstacles.add(head)

    attacks = 0
    if you["score"] < opponent["score"]:
        attacks = 1

    scored_moves = []
    max_score = -float("inf")
    score_gap = opponent["score"] - you["score"]

    for move_name, nxt in valid_moves:
        obstacles = set(base_obstacles)
        obstacles.add(nxt)

        area = flood_area(nxt, obstacles, width, height, limit=400)
        dist = bfs_shortest(nxt, apple_set, obstacles, width, height, limit=width * height)
        if dist is None:
            apple_score = -1.0
        else:
            apple_score = max(0, 12 - dist)
            if dist <= 2:
                apple_score += 3.0

        tail_space = flood_area(nxt, obstacles, width, height, limit=200)

        opponent_penalty = avoid_opponent_head(nxt, opp_head, opp_neighbors)

        # Encourage chasing apples when behind; be safer otherwise
        focus_bonus = 0.0
        if attacks and dist is not None:
            focus_bonus += (10.0 / (dist + 1))
        elif not attacks:
            focus_bonus += tail_space * 0.03

        safety = area * 0.15
        tail_metric = tail_space * 0.05

        total = (
            area * 0.5
            + apple_score * 1.2
            + tail_metric
            + focus_bonus
            + safety
            + opponent_penalty
        )

        # discourage moves that lead to opponent head collision
        if move_name in opposable_moves(head, opp_head):
            total -= 1.5 * max(0, 3 - score_gap)

        if total > max_score:
            max_score = total
            scored_moves = [(move_name, nxt)]
        elif total == max_score:
            scored_moves.append((move_name, nxt))

    if scored_moves:
        return random.choice(scored_moves)[0]

    return random.choice(valid_moves)[0]


def opposable_moves(head, opp_head):
    hx, hy = head
    ox, oy = opp_head
    moves = set()
    if hx == ox:
        if hy < oy:
            moves.add("UP")
        elif hy > oy:
            moves.add("DOWN")
    if hy == oy:
        if hx < ox:
            moves.add("RIGHT")
        elif hx > ox:
            moves.add("LEFT")
    return moves
