import collections
import random

DIRS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}
OPPOSITE = {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"}


def neighbors(pos):
    x, y = pos
    for dir_name, (dx, dy) in DIRS.items():
        yield dir_name, (x + dx, y + dy)


def in_bounds(pos, width, height):
    x, y = pos
    return 0 <= x < width and 0 <= y < height


def bfs_shortest(start, targets, blocked, width, height):
    queue = collections.deque([(start, [])])
    seen = {start}
    target_set = set(targets)
    while queue:
        pos, path = queue.popleft()
        if pos in target_set:
            return path
        for dir_name, nxt in neighbors(pos):
            if (
                in_bounds(nxt, width, height)
                and nxt not in blocked
                and nxt not in seen
            ):
                seen.add(nxt)
                queue.append((nxt, path + [dir_name]))
    return None


def flood_fill(start, blocked, width, height, limit=None):
    queue = collections.deque([start])
    seen = {start}
    while queue:
        pos = queue.popleft()
        if limit is not None and len(seen) >= limit:
            break
        for _, nxt in neighbors(pos):
            if (
                in_bounds(nxt, width, height)
                and nxt not in blocked
                and nxt not in seen
            ):
                seen.add(nxt)
                queue.append(nxt)
    return len(seen)


def avoid_head_on(direction, head, opponent_head, opponent_body):
    dx, dy = DIRS[direction]
    nxt = (head[0] + dx, head[1] + dy)
    if nxt != opponent_head:
        return True
    # allow if we are longer than opponent (head-to-head advantage)
    return len(opponent_body) <= len(head)


def move(state, ctx):
    you = state["you"]
    opponent = state["opponent"]
    width = state["width"]
    height = state["height"]
    apples = [tuple(a) for a in state["apples"]]
    head = tuple(you["body"][0])
    tail = tuple(you["body"][-1])
    you_body = [tuple(p) for p in you["body"]]
    opp_body = [tuple(p) for p in opponent["body"]]
    blocked = set(you_body[1:] + opp_body)
    opponent_head = opp_body[0]
    opponent_body_set = set(opp_body)

    # next opponent head positions
    opponent_moves = {
        nxt
        for _, nxt in neighbors(opponent_head)
        if in_bounds(nxt, width, height) and nxt not in opponent_body_set
    }

    if not apples:
        # no apples, just survive
        directions = [
            d
            for d, (dx, dy) in DIRS.items()
            if in_bounds((head[0] + dx, head[1] + dy), width, height)
            and (head[0] + dx, head[1] + dy) not in blocked
            and avoid_head_on(d, head, opponent_head, opp_body)
        ]
        return directions[0] if directions else random.choice(list(DIRS.keys()))

    # allow to step into tail if it will move (when we don't eat apple)
    safe_blocked = set(blocked)
    if tail in safe_blocked:
        safe_blocked.discard(tail)

    path = bfs_shortest(head, apples, safe_blocked, width, height)

    def best_survival_direction():
        best = None
        best_area = -1
        for dir_name, (dx, dy) in DIRS.items():
            nxt = (head[0] + dx, head[1] + dy)
            if not in_bounds(nxt, width, height):
                continue
            if nxt in blocked:
                continue
            if not avoid_head_on(dir_name, head, opponent_head, opp_body):
                continue
            new_blocked = set(blocked)
            ate = nxt in apples
            if not ate and tail in new_blocked:
                new_blocked.discard(tail)
            area = flood_fill(nxt, new_blocked, width, height, limit=200)
            if area > best_area:
                best_area = area
                best = dir_name
        if best is not None:
            return best
        # fallback, pick legal avoiding basic collision
        for dir_name, (dx, dy) in DIRS.items():
            nxt = (head[0] + dx, head[1] + dy)
            if (
                in_bounds(nxt, width, height)
                and nxt not in blocked
                and avoid_head_on(dir_name, head, opponent_head, opp_body)
            ):
                return dir_name
        # last resort random
        return random.choice(list(DIRS.keys()))

    direction = None
    if path:
        direction = path[0]
        dx, dy = DIRS[direction]
        next_cell = (head[0] + dx, head[1] + dy)
        if next_cell in blocked or not avoid_head_on(direction, head, opponent_head, opp_body):
            direction = None

    if direction is None:
        direction = best_survival_direction()

    # avoid reversing into ourselves
    if state["move_history"]:
        prev = state["move_history"][-1]["you"]
        if OPPOSITE.get(prev) == direction:
            for dir_name, (dx, dy) in DIRS.items():
                if dir_name == prev or dir_name == OPPOSITE.get(prev):
                    continue
                nxt = (head[0] + dx, head[1] + dy)
                if (
                    in_bounds(nxt, width, height)
                    and nxt not in blocked
                    and avoid_head_on(dir_name, head, opponent_head, opp_body)
                ):
                    direction = dir_name
                    break

    return direction
