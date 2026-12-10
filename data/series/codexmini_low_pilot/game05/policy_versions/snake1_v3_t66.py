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


def bfs_with_dist(start, targets, obstacles, width, height, limit=200):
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
            if tuple(nxt) in seen or tuple(nxt) in obstacles:
                continue
            seen.add(tuple(nxt))
            queue.append((nxt, dist + 1))
    return None


def flood_area(start, obstacles, width, height, limit=400):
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


def limited_search(head, occupied, apples, width, height, depth=6):
    best_apple = None
    best_score = -float("inf")
    best_paths = []

    def dfs(pos, path, visited, depth_left):
        nonlocal best_apple, best_score, best_paths
        if not depth_left:
            return

        for move_name, nxt in neighbors(pos, width, height):
            t_nxt = tuple(nxt)
            if t_nxt in visited or t_nxt in occupied:
                continue
            new_path = path + [move_name]
            score = 0
            if t_nxt in apples:
                score = 10 + (depth_left * 0.5)
            # encourage reaching new space
            score += len(new_path) * 0.1
            if score > best_score:
                best_score = score
                best_apple = new_path[0]
                best_paths = [new_path[0]]
            elif score == best_score:
                best_paths.append(new_path[0])
            visited.add(t_nxt)
            dfs(nxt, new_path, visited, depth_left - 1)
            visited.remove(t_nxt)

    dfs(head, [], {tuple(head)}, depth)
    return best_paths[0] if best_paths else None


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
        dist = bfs_with_dist(nxt, apple_set, future_obstacles, width, height, limit=width * height)
        if dist is not None:
            apple_reward += max(0, 12 - dist)
            if dist <= 3:
                apple_reward += 2.0
        else:
            apple_reward -= 1.0

        future_tails_space = flood_area(nxt, future_obstacles, width, height, limit=200)
        apple_target_dir = limited_search(nxt, future_obstacles, apple_set, width, height, depth=6)
        tie_break = 0.0
        if apple_target_dir == move_name:
            tie_break += 1.5  # prefer moves that lead to reachable apples
        tie_break += future_tails_space * 0.05

        total_score = area + apple_reward + penalty + tie_break

        if total_score > best_score:
            best_score = total_score
            best_moves = [(move_name, nxt)]
        elif total_score == best_score:
            best_moves.append((move_name, nxt))

    if best_moves:
        return random.choice(best_moves)[0]

    return random.choice(valid_moves)[0]
