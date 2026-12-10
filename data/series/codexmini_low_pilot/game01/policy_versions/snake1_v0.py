import collections

DIRS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}


def add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def in_bounds(pos, width, height):
    return 0 <= pos[0] < width and 0 <= pos[1] < height


def build_obstacles(state, include_tail=True):
    obstacles = set()
    you_body = state["you"]["body"]
    opponent_body = state["opponent"]["body"]

    for part in you_body[:-1] if include_tail else you_body:
        obstacles.add(tuple(part))
    for part in opponent_body[:-1] if include_tail else opponent_body:
        obstacles.add(tuple(part))

    # include opponent tail to stay cautious (it might still move)
    obstacles.add(tuple(opponent_body[-1]))
    return obstacles


def flood_fill_area(start, obstacles, width, height, max_area=200):
    queue = collections.deque([start])
    visited = {start}
    area = 0
    while queue and area < max_area:
        pos = queue.popleft()
        area += 1
        for delta in DIRS.values():
            nxt = add(pos, delta)
            if not in_bounds(nxt, width, height):
                continue
            if nxt in obstacles:
                continue
            if nxt in visited:
                continue
            visited.add(nxt)
            queue.append(nxt)
    return area


def opponent_next_positions(state):
    head = tuple(state["opponent"]["body"][0])
    body = state["opponent"]["body"]
    tail = tuple(body[-1])
    obstacles = build_obstacles(state, include_tail=False)
    possible = set()
    for delta in DIRS.values():
        nxt = add(head, delta)
        if not in_bounds(nxt, state["width"], state["height"]):
            continue
        if nxt in obstacles and nxt != tail:
            continue
        possible.add(nxt)
    return possible


def move(state, ctx):
    width = state["width"]
    height = state["height"]
    head = tuple(state["you"]["body"][0])
    apples = {tuple(a) for a in state["apples"]}
    obstacles = build_obstacles(state)
    opponent_head = tuple(state["opponent"]["body"][0])
    opponent_moves = opponent_next_positions(state)

    candidate_moves = []
    tail = tuple(state["you"]["body"][-1])

    for move_dir, delta in DIRS.items():
        nxt = add(head, delta)
        if not in_bounds(nxt, width, height):
            continue
        will_eat = nxt in apples
        blocked_by_self = nxt in obstacles and nxt != tail
        if blocked_by_self and not will_eat:
            continue

        if nxt == opponent_head:
            # Avoid head-to-head when we aren't larger
            if len(state["you"]["body"]) <= len(state["opponent"]["body"]):
                continue

        if nxt in opponent_moves and nxt != opponent_head:
            # Avoid predictable collision
            continue

        future_obstacles = set(obstacles)
        if not will_eat:
            future_obstacles.discard(tail)
        area = flood_fill_area(nxt, future_obstacles, width, height)

        dist_to_apple = min(
            (abs(nxt[0] - a[0]) + abs(nxt[1] - a[1])) for a in apples
        ) if apples else width + height

        dist_opponent = abs(nxt[0] - opponent_head[0]) + abs(nxt[1] - opponent_head[1])

        candidate_moves.append(
            {
                "move": move_dir,
                "will_eat": will_eat,
                "area": area,
                "dist_apple": dist_to_apple,
                "dist_opponent": dist_opponent,
            }
        )

    if not candidate_moves:
        if state["move_history"]:
            return state["move_history"][-1]["you"]
        return "UP"

    candidate_moves.sort(
        key=lambda m: (
            0 if m["will_eat"] else 1,
            m["dist_apple"],
            -m["area"],
            -m["dist_opponent"],
        )
    )
    return candidate_moves[0]["move"]
