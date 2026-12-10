import random
from collections import deque

DIRECTIONS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}


def neighbors(pos, width, height):
    for move, (dx, dy) in DIRECTIONS.items():
        x, y = pos[0] + dx, pos[1] + dy
        if 0 <= x < width and 0 <= y < height:
            yield move, (x, y)


def bfs(start, targets, obstacles, width, height):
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

    will_grow = head in apple_set
    occupied = set(own_body + opp_body)
    if not will_grow and len(own_body) > 0:
        occupied.discard(own_body[-1])

    opp_head = tuple(opp_body[0])
    opp_neighbors = {opp_head}
    for _, nxt in neighbors(opp_head, width, height):
        opp_neighbors.add(nxt)

    valid_moves = []
    for move_name, nxt in neighbors(head, width, height):
        if nxt in occupied:
            continue
        valid_moves.append((move_name, nxt))

    if not valid_moves:
        # stuck; return any legal move that stays on board
        for move_name, nxt in neighbors(head, width, height):
            return move_name
        return "UP"

    path = bfs(head, apple_set, occupied, width, height) if apples else []
    if path:
        target_move = path[0]
        for move_name, nxt in valid_moves:
            if move_name == target_move:
                if nxt not in opp_neighbors or len(valid_moves) == 1:
                    return move_name

    best_moves = []
    best_score = -float("inf")
    for move_name, nxt in valid_moves:
        penalty = 0
        if nxt in opp_neighbors:
            penalty -= 3
        future_obstacles = set(occupied)
        future_obstacles.add(head)
        area = flood_area(nxt, future_obstacles, width, height)
        score = area + penalty
        if score > best_score:
            best_score = score
            best_moves = [(move_name, nxt)]
        elif score == best_score:
            best_moves.append((move_name, nxt))

    if best_moves:
        return random.choice(best_moves)[0]

    return random.choice(valid_moves)[0]
