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


def direction_score(
    direction,
    head,
    blocked,
    apples,
    opponent_head,
    opponent_body,
    width,
    height,
    tail,
    tail_will_move,
):
    dx, dy = DIRS[direction]
    nxt = (head[0] + dx, head[1] + dy)
    if not in_bounds(nxt, width, height):
        return -1e6
    if nxt in blocked:
        return -1e6
    score = 0
    dist_to_apples = [abs(nxt[0] - ax) + abs(nxt[1] - ay) for ax, ay in apples]
    if dist_to_apples:
        score -= min(dist_to_apples)
    score += flood_fill(nxt, blocked - ({tail} if tail_will_move else set()), width, height, limit=200) * 0.1
    if nxt == opponent_head:
        if len(opponent_body) >= len(blocked) + 1:
            return -1e6
        score += 20
    if nxt in opponent_body:
        return -1e6
    return score


def avoid_reversal(direction, history):
    if not history:
        return direction
    prev = history[-1]["you"]
    if OPPOSITE.get(prev) == direction:
        return None
    return direction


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

    tail_will_move = head not in apples

    safe_blocked = set(blocked)
    if tail in safe_blocked and tail_will_move:
        safe_blocked.discard(tail)

    path = bfs_shortest(head, apples, safe_blocked, width, height) if apples else None

    candidate_directions = []
    for dir_name, (dx, dy) in DIRS.items():
        nxt = (head[0] + dx, head[1] + dy)
        if not in_bounds(nxt, width, height):
            continue
        if nxt in blocked:
            continue
        if nxt == opponent_head and len(opponent_body_set) >= len(you_body):
            continue
        candidate_directions.append(dir_name)

    direction = None
    if path:
        direction = avoid_reversal(path[0], state["move_history"])
        if direction and direction not in candidate_directions:
            direction = None

    if direction is None:
        best = None
        best_score = -1e9
        for dir_name in candidate_directions:
            dir_score = direction_score(
                dir_name,
                head,
                set(blocked),
                apples,
                opponent_head,
                opp_body,
                width,
                height,
                tail,
                tail_will_move,
            )
            if dir_score > best_score:
                best_score = dir_score
                best = dir_name
        direction = best

    if direction is None:
        direction = random.choice(candidate_directions) if candidate_directions else random.choice(list(DIRS.keys()))

    direction = avoid_reversal(direction, state["move_history"]) or direction

    return direction
