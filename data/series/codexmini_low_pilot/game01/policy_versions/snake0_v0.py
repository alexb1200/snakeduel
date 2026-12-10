from collections import deque

DIRS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}

OPPOSITE = {
    "UP": "DOWN",
    "DOWN": "UP",
    "LEFT": "RIGHT",
    "RIGHT": "LEFT",
}


def add(pos, move):
    dx, dy = DIRS[move]
    return pos[0] + dx, pos[1] + dy


def in_bounds(pos, width, height):
    x, y = pos
    return 0 <= x < width and 0 <= y < height


def build_blocked(state):
    blocked = set()
    you = state["you"]
    opponent = state["opponent"]

    for body in you["body"]:
        blocked.add(tuple(body))
    for body in opponent["body"]:
        blocked.add(tuple(body))

    return blocked


def tail_safe(state, nxt):
    tail = tuple(state["you"]["body"][-1])
    if nxt == tail:
        grows = list(nxt) in state["apples"]
        return not grows
    return True


def safe_moves(state, blocked):
    width = state["width"]
    height = state["height"]
    head = tuple(state["you"]["body"][0])
    safe = []
    head_tail = tuple(state["you"]["body"][-1])

    for move, (dx, dy) in DIRS.items():
        nxt = (head[0] + dx, head[1] + dy)
        if not in_bounds(nxt, width, height):
            continue
        grows = list(nxt) in state["apples"]
        is_tail = nxt == head_tail
        if nxt not in blocked or (is_tail and not grows):
            safe.append(move)
    return safe


def flood_fill_from(pos, blocked, width, height, limit):
    queue = deque([pos])
    visited = {pos}
    while queue and len(visited) <= limit:
        cur = queue.popleft()
        for move in DIRS:
            nxt = add(cur, move)
            if (
                in_bounds(nxt, width, height)
                and nxt not in blocked
                and nxt not in visited
            ):
                visited.add(nxt)
                queue.append(nxt)
    return len(visited)


def find_path_to_apple(state, blocked):
    width = state["width"]
    height = state["height"]
    start = tuple(state["you"]["body"][0])
    apples = {tuple(a) for a in state["apples"]}
    if not apples:
        return None
    queue = deque([(start, [])])
    visited = {start}
    tail = tuple(state["you"]["body"][-1])
    while queue:
        pos, path = queue.popleft()
        if pos in apples:
            return path
        for move in DIRS:
            nxt = add(pos, move)
            if not in_bounds(nxt, width, height):
                continue
            if nxt in visited:
                continue
            grows = nxt in apples
            is_tail = nxt == tail
            if nxt in blocked and not (is_tail and not grows):
                continue
            visited.add(nxt)
            queue.append((nxt, path + [move]))
    return None


def avoid_head_to_head(state, candidate_moves):
    head = tuple(state["you"]["body"][0])
    opp_head = tuple(state["opponent"]["body"][0])
    opp_len = len(state["opponent"]["body"])
    my_len = len(state["you"]["body"])

    dangerous = set()
    for move in DIRS:
        nxt = add(opp_head, move)
        dangerous.add(nxt)

    safe_moves = []
    for move in candidate_moves:
        nxt = add(head, move)
        if nxt == opp_head or (nxt in dangerous and my_len <= opp_len):
            continue
        safe_moves.append(move)

    return safe_moves or candidate_moves[:1]


def best_move(state):
    blocked = build_blocked(state)
    head = tuple(state["you"]["body"][0])
    safe = safe_moves(state, blocked)
    if not safe:
        for move in DIRS:
            nxt = add(head, move)
            if in_bounds(nxt, state["width"], state["height"]):
                return move
        return "UP"

    path = find_path_to_apple(state, blocked)
    if path:
        move = path[0]
        safe_filtered = avoid_head_to_head(state, [move])
        return safe_filtered[0]

    safe = avoid_head_to_head(state, safe)

    best = None
    best_score = -1
    for move in safe:
        nxt = add(head, move)
        new_blocked = set(blocked)
        tail = tuple(state["you"]["body"][-1])
        grows = list(nxt) in state["apples"]
        if not grows and tail in new_blocked:
            new_blocked.remove(tail)
        new_blocked.add(nxt)
        area = flood_fill_from(nxt, new_blocked, state["width"], state["height"], 200)
        if area > best_score:
            best_score = area
            best = move
    return best or safe[0]


def move(state, ctx):
    return best_move(state)
