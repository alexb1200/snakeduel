import collections
import random


def move(state: dict, ctx) -> str:
    width = state["width"]
    height = state["height"]
    head = tuple(state["you"]["body"][0])
    my_body = [tuple(xy) for xy in state["you"]["body"]]
    opp_body = [tuple(xy) for xy in state["opponent"]["body"]]
    apples = [tuple(apple) for apple in state["apples"]]
    max_turns = state["max_turns"]

    def neighbors(pos):
        x, y = pos
        for dx, dy, direction in [(-1, 0, "LEFT"), (1, 0, "RIGHT"), (0, -1, "DOWN"), (0, 1, "UP")]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height:
                yield (nx, ny), direction

    neck = None
    if len(my_body) >= 2:
        neck = my_body[1]
    tail_is_safe = tuple(my_body[-1])

    occupied = set(my_body[:-1] + opp_body[:-1])
    occupied_disallow_neck = occupied.copy()
    if neck:
        occupied_disallow_neck.add(neck)

    def flood_fill(start, blocked):
        queue = collections.deque([start])
        seen = {start}
        count = 0
        while queue:
            pos = queue.popleft()
            count += 1
            if count >= len(state["you"]["body"]) + 3:
                return count
            for nbr, _ in neighbors(pos):
                if nbr in seen or nbr in blocked:
                    continue
                seen.add(nbr)
                queue.append(nbr)
        return count

    valid_moves = []
    for nbr, direction in neighbors(head):
        if nbr == neck:
            continue
        if nbr in occupied_disallow_neck:
            continue
        blocked = occupied.copy()
        blocked.add(nbr)
        space = flood_fill(nbr, blocked)
        valid_moves.append((direction, nbr, space))
    if not valid_moves:
        # try any non-neck move even if blocked (last resort)
        for nbr, direction in neighbors(head):
            if nbr == neck:
                continue
            valid_moves.append((direction, nbr, 0))
        if not valid_moves:
            return "UP"
    valid_moves.sort(key=lambda item: -item[2])

    def bfs_target(start, blocked):
        queue = collections.deque([(start, [])])
        visited = {start}
        while queue:
            current, path = queue.popleft()
            if current in apples:
                return path
            for nbr, direction in neighbors(current):
                if nbr in visited or nbr in blocked:
                    continue
                visited.add(nbr)
                queue.append((nbr, path + [direction]))
        return None

    best_move = None
    best_score = -1
    for direction, nbr, space in valid_moves:
        blocked = occupied.copy()
        blocked.add(nbr)
        path = bfs_target(nbr, blocked)
        score = 0
        if path:
            score = 1000 - len(path) + space
        else:
            score = space
        if score > best_score:
            best_score = score
            best_move = direction

    if best_move:
        return best_move
    return valid_moves[0][0]
