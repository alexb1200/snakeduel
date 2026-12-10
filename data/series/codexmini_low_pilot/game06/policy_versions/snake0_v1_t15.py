import collections
import math
import random


def move(state: dict, ctx) -> str:
    width = state["width"]
    height = state["height"]
    head = tuple(state["you"]["body"][0])
    my_body = [tuple(xy) for xy in state["you"]["body"]]
    opp_body = [tuple(xy) for xy in state["opponent"]["body"]]
    apples = [tuple(apple) for apple in state["apples"]]
    neck = my_body[1] if len(my_body) >= 2 else None

    DIRECTIONS = {
        "UP": (0, 1),
        "DOWN": (0, -1),
        "LEFT": (-1, 0),
        "RIGHT": (1, 0),
    }

    def in_bounds(pos):
        x, y = pos
        return 0 <= x < width and 0 <= y < height

    def neighbors(pos):
        x, y = pos
        for direction, (dx, dy) in DIRECTIONS.items():
            nxt = (x + dx, y + dy)
            if in_bounds(nxt):
                yield nxt, direction

    occupied = set(my_body + opp_body)
    # allow tail to be revisited if not growing; treat tail cell as safe if we don't stay
    tail = my_body[-1]
    # block duplicates
    if neck:
        occupied_no_neck = occupied.copy()
        occupied_no_neck.add(neck)
    else:
        occupied_no_neck = occupied.copy()

    def flood_fill(start, blocked, limit=None):
        queue = collections.deque([start])
        seen = {start}
        count = 0
        while queue:
            pos = queue.popleft()
            count += 1
            if limit and count >= limit:
                return count
            for nbr, _ in neighbors(pos):
                if nbr in seen or nbr in blocked:
                    continue
                seen.add(nbr)
                queue.append(nbr)
        return count

    def bfs_distance(start, goals, blocked):
        queue = collections.deque([(start, 0)])
        seen = {start}
        while queue:
            current, dist = queue.popleft()
            if current in goals:
                return dist
            for nbr, _ in neighbors(current):
                if nbr in seen or nbr in blocked:
                    continue
                seen.add(nbr)
                queue.append((nbr, dist + 1))
        return None

    def opponent_head_reachables():
        head_pos = tuple(state["opponent"]["body"][0])
        blocked = set(opp_body)
        if len(state["opponent"]["body"]) >= 1:
            blocked.remove(opp_body[-1])
        reachables = set()
        for nbr, _ in neighbors(head_pos):
            if nbr not in blocked:
                reachables.add(nbr)
        return reachables

    opp_head_adjacent = opponent_head_reachables()

    move_scores = []
    for nxt, direction in neighbors(head):
        if nxt == neck:
            continue
        if nxt in occupied_no_neck:
            continue

        blocked = occupied.copy()
        blocked.add(nxt)
        blocked.discard(tail)  # tail frees up unless we grow
        space = flood_fill(nxt, blocked, limit=len(my_body) + 10)
        apple_dist = bfs_distance(nxt, set(apples), blocked)
        opp_distance = bfs_distance(nxt, {tuple(state["opponent"]["body"][0])}, blocked)
        score = 0

        if apple_dist is not None:
            score += max(40 - apple_dist, 0) + 200
        score += space * 3

        if nxt in opp_head_adjacent:
            score -= 80  # avoid head-on fights
        if opp_distance is not None and opp_distance < 3:
            score -= (3 - opp_distance) * 10

        move_scores.append((score, direction, nxt, space))

    if not move_scores:
        for nxt, direction in neighbors(head):
            if nxt == neck:
                continue
            move_scores.append((0, direction, nxt, 0))
        if not move_scores:
            return "UP"

    move_scores.sort(key=lambda x: (-x[0], -x[3]))
    return move_scores[0][1]
