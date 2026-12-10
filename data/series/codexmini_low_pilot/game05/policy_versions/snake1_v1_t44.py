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


def bfs(start, targets, obstacles, width, height):
    queue = deque([(start, [])])
    seen = {tuple(start)}
    target_set = {tuple(t) for t in targets}
    while queue:
        current, path = queue.popleft()
        if tuple(current) in target_set:
            return path
        for _, nxt in neighbors(current, width, height):
            if tuple(nxt) in seen or tuple(nxt) in obstacles:
                continue
            seen.add(tuple(nxt))
            queue.append((nxt, path + [_]))
    return []


def flood_area(start, obstacles, width, height, limit=1000):
    queue = deque([start])
    seen = {tuple(start)}
    count = 0
    while queue and count < limit:
        current = queue.popleft()
        count += 1
        for _, nxt in neighbors(current, width, height):
            if tuple(nxt) in seen or tuple(nxt) in obstacles:
                continue
            seen.add(tuple(nxt))
            queue.append(nxt)
    return count


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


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
        for move_name, _ in neighbors(head, width, height):
            return move_name
        return "UP"

    score_gap = opponent["score"] - you["score"]
    safe_factor = max(0.35, 1.0 - min(score_gap, 4) * 0.18)

    best_moves = []
    best_score = -float("inf")

    # Precompute obstacles for future evaluation
    base_obstacles = set(occupied)
    if head not in base_obstacles:
        base_obstacles.add(head)

    risky_apples = {
        apple
        for apple in apples
        if any(manhattan(apple, opp_head) <= 2 for opp_head in [opp_head])
    }

    for move_name, nxt in valid_moves:
        penalty = 0.0
        if nxt in opp_neighbors:
            penalty -= 4.0 * safe_factor

        future_obstacles = set(base_obstacles)
        future_obstacles.add(nxt)

        area = flood_area(nxt, future_obstacles, width, height, limit=400)

        apple_reward = 0.0
        if apples:
            path = bfs(nxt, apple_set, future_obstacles, width, height)
            if path:
                # prefer quick access to apples
                apple_reward += max(0, 8 - len(path))
                landing_pos = nxt
                for step in path:
                    dx, dy = DIRECTIONS[step]
                    landing_pos = (landing_pos[0] + dx, landing_pos[1] + dy)
                if tuple(landing_pos) in risky_apples and score_gap >= 1:
                    apple_reward += 3.0
        else:
            apple_reward = 0.0

        total_score = area + apple_reward + penalty

        if total_score > best_score:
            best_score = total_score
            best_moves = [(move_name, nxt)]
        elif total_score == best_score:
            best_moves.append((move_name, nxt))

    if best_moves:
        return random.choice(best_moves)[0]

    return random.choice(valid_moves)[0]
