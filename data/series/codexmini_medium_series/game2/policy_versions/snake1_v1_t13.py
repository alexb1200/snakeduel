from collections import deque

DIRECTIONS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}


def add(pos, delta):
    return pos[0] + delta[0], pos[1] + delta[1]


def valid_cell(pos, width, height):
    return 0 <= pos[0] < width and 0 <= pos[1] < height


def neighbors(pos, width, height):
    for delta in DIRECTIONS.values():
        nxt = add(pos, delta)
        if valid_cell(nxt, width, height):
            yield nxt


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def build_occupied(state):
    occupied = set()
    for agent in ("you", "opponent"):
        body = state.get(agent, {}).get("body") or []
        for segment in body:
            occupied.add(tuple(segment))
    return occupied


def safe_moves(state, width, height, apples):
    my_body = state["you"]["body"]
    if not my_body:
        return []
    head = tuple(my_body[0])
    tail = tuple(my_body[-1]) if my_body else None
    occupied = build_occupied(state)
    safe = []

    second = tuple(my_body[1]) if len(my_body) > 1 else None

    for move_dir, delta in DIRECTIONS.items():
        nxt = add(head, delta)
        if not valid_cell(nxt, width, height):
            continue
        if second and nxt == second:
            continue
        if nxt in occupied:
            if tail and nxt == tail and nxt not in apples:
                # the tail will vacate this turn
                pass
            else:
                continue
        safe.append((move_dir, nxt))
    return safe


def bfs_to_targets(start, targets, width, height, occupied, max_depth=500):
    if not targets:
        return None
    queue = deque([(start, [])])
    visited = {start}

    while queue:
        current, path = queue.popleft()
        if current in targets:
            return path
        if len(path) >= max_depth:
            continue
        for move_dir, delta in DIRECTIONS.items():
            nxt = add(current, delta)
            if not valid_cell(nxt, width, height):
                continue
            if nxt in visited or nxt in occupied:
                continue
            visited.add(nxt)
            queue.append((nxt, path + [move_dir]))
    return None


def flood_fill_area(start, occupied, width, height, limit=None):
    if limit is None:
        limit = width * height
    queue = deque([start])
    seen = {start}
    area = 0
    while queue and area < limit:
        current = queue.popleft()
        area += 1
        for neighbor in neighbors(current, width, height):
            if neighbor in occupied or neighbor in seen:
                continue
            seen.add(neighbor)
            queue.append(neighbor)
    return area


def area_after_move(nxt, occupied, tail, grows, width, height):
    future_occupied = set(occupied)
    if tail and not grows:
        future_occupied.discard(tail)
    future_occupied.add(nxt)
    return flood_fill_area(nxt, future_occupied, width, height, limit=(width * height) // 2)


def head_on_threat(pos, opponent_head, my_len, opponent_len):
    if not opponent_head:
        return False
    dist = manhattan(pos, opponent_head)
    if dist == 0:
        return True
    if dist == 1 and my_len <= opponent_len:
        return True
    return False


def evaluate_move(move_pos, state, occupied, width, height, apples, opponent_head, my_tail, my_len, opponent_len):
    grows = move_pos in apples
    future_occupied = set(occupied)
    if my_tail and not grows:
        future_occupied.discard(my_tail)
    future_occupied.add(move_pos)

    apple_path = bfs_to_targets(move_pos, apples, width, height, future_occupied, max_depth=width * height)
    if grows:
        apple_score = 400
    elif apple_path:
        apple_score = max(0, 200 - len(apple_path) * 18)
    else:
        apple_score = -30

    area = flood_fill_area(move_pos, future_occupied, width, height, limit=(width * height) // 2)
    area_score = area * 3

    center = ((width - 1) / 2, (height - 1) / 2)
    center_dist = abs(move_pos[0] - center[0]) + abs(move_pos[1] - center[1])
    center_score = -center_dist * 0.6

    score = apple_score + area_score + center_score

    if head_on_threat(move_pos, opponent_head, my_len, opponent_len):
        score -= 260
    elif opponent_head:
        dist_head = manhattan(move_pos, opponent_head)
        if dist_head == 1:
            if my_len <= opponent_len:
                score -= 140
            else:
                score -= 35
        elif dist_head == 2 and my_len + 1 <= opponent_len:
            score -= 18

    if my_len > opponent_len + 2 and my_tail:
        tail_dist = manhattan(move_pos, my_tail)
        score += max(0, 12 - tail_dist * 2)

    return score


def move(state: dict, ctx) -> str:
    width = state["width"]
    height = state["height"]
    apples = {tuple(a) for a in state["apples"]}
    my_body = state["you"]["body"]
    if not my_body:
        return "UP"
    head = tuple(my_body[0])
    tail = tuple(my_body[-1]) if my_body else None
    occupied = build_occupied(state)

    opponent_body = state["opponent"].get("body") or []
    opponent_head = tuple(opponent_body[0]) if opponent_body else None
    opponent_len = len(opponent_body)

    safe = safe_moves(state, width, height, apples)

    if not safe:
        last_move = state["move_history"][-1]["you"] if state["move_history"] else None
        return last_move or "UP"

    occupied_for_path = set(occupied)
    if tail:
        occupied_for_path.discard(tail)
    path_to_apple = bfs_to_targets(head, apples, width, height, occupied_for_path, max_depth=width * height)
    safe_dirs = {direction: pos for direction, pos in safe}
    if path_to_apple:
        preferred = path_to_apple[0]
        nxt_pos = add(head, DIRECTIONS[preferred])
        if preferred in safe_dirs:
            if not head_on_threat(nxt_pos, opponent_head, len(my_body), opponent_len):
                return preferred

    best_direction = None
    best_score = -float("inf")
    for move_dir, nxt in safe:
        score = evaluate_move(
            nxt,
            state,
            occupied,
            width,
            height,
            apples,
            opponent_head,
            tail,
            len(my_body),
            opponent_len,
        )
        if score > best_score:
            best_score = score
            best_direction = move_dir

    if best_direction:
        return best_direction

    return safe[0][0]
