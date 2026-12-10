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


def bfs_with_path(start, targets, obstacles, width, height):
    queue = deque([(start, [])])
    seen = {tuple(start)}
    target_set = {tuple(t) for t in targets}
    while queue:
        current, path = queue.popleft()
        if tuple(current) in target_set:
            return path
        for move, nxt in neighbors(current, width, height):
            if tuple(nxt) in seen or tuple(nxt) in obstacles:
                continue
            seen.add(tuple(nxt))
            queue.append((nxt, path + [move]))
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

    base_obstacles = set(occupied)
    if head not in base_obstacles:
        base_obstacles.add(head)

    score_gap = opponent["score"] - you["score"]
    safe_factor = max(0.35, 1.0 - min(score_gap, 4) * 0.18)

    best_moves = []
    best_score = -float("inf")

    for move_name, nxt in valid_moves:
        penalty = 0.0
        if nxt in opp_neighbors:
            penalty -= 4.0 * safe_factor

        future_obstacles = set(base_obstacles)
        future_obstacles.add(nxt)

        area = flood_area(nxt, future_obstacles, width, height, limit=400)

        apple_reward = 0.0
        shortest_path = bfs_with_path(nxt, apple_set, future_obstacles, width, height)
        if shortest_path:
            path_length = len(shortest_path)
            apple_reward += max(0, 12 - path_length)  # prefer closer apples
            # penalize chasing too long paths unless area is large
            if path_length > 5 and area < 25:
                apple_reward -= (path_length - 4) * 0.4
            if tuple(nxt) in apple_set:
                apple_reward += 2.0
        else:
            # if no apple reachable, value area to survive
            apple_reward -= 1.0

        total_score = area + apple_reward + penalty

        if total_score > best_score:
            best_score = total_score
            best_moves = [(move_name, nxt)]
        elif total_score == best_score:
            best_moves.append((move_name, nxt))

    if best_moves:
        return random.choice(best_moves)[0]

    return random.choice(valid_moves)[0]
