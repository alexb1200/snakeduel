import random
from collections import deque

DIRECTIONS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}


def in_bounds(pos, width, height):
    x, y = pos
    return 0 <= x < width and 0 <= y < height


def neighbors(pos, width, height):
    for move, (dx, dy) in DIRECTIONS.items():
        nxt = (pos[0] + dx, pos[1] + dy)
        if in_bounds(nxt, width, height):
            yield move, nxt


def build_occupied(state, ignore_my_tail=False):
    occupied = set()
    you = state.get("you") or {}
    your_body = you.get("body", [])
    you_len = len(your_body)
    if you and you.get("alive"):
        for idx, segment in enumerate(your_body):
            if ignore_my_tail and idx == you_len - 1 and you_len > 1:
                continue
            occupied.add(tuple(segment))
    opponent = state.get("opponent") or {}
    if opponent and opponent.get("alive"):
        for segment in opponent.get("body", []):
            occupied.add(tuple(segment))
    return occupied


def bfs_path(start, goals, width, height, occupied):
    if not goals:
        return None
    queue = deque([(start, [])])
    seen = {start}
    while queue:
        current, path = queue.popleft()
        if current in goals:
            return path
        for move, nxt in neighbors(current, width, height):
            if nxt in seen or nxt in occupied:
                continue
            seen.add(nxt)
            queue.append((nxt, path + [move]))
    return None


def flood_area(start, width, height, occupied, limit=None):
    queue = deque([start])
    visited = {start}
    while queue:
        current = queue.popleft()
        if limit and len(visited) >= limit:
            break
        for _, nxt in neighbors(current, width, height):
            if nxt in visited or nxt in occupied:
                continue
            visited.add(nxt)
            queue.append(nxt)
    return len(visited)


def manhattan(a, b):
    if not a or not b:
        return None
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def move(state, ctx):
    width = state["width"]
    height = state["height"]
    head = tuple(state["you"]["body"][0])
    body_len = len(state["you"]["body"])
    tail = tuple(state["you"]["body"][-1]) if body_len else None
    apples = {tuple(a) for a in state["apples"]}
    opponent = state.get("opponent") or {}
    opp_head = tuple(opponent["body"][0]) if opponent.get("alive") and opponent.get("body") else None

    occupied_full = build_occupied(state, ignore_my_tail=False)
    occupied_safe = build_occupied(state, ignore_my_tail=True)

    candidates = []
    for move_name, next_pos in neighbors(head, width, height):
        if next_pos in occupied_safe:
            continue

        grow = next_pos in apples
        occ_after = set(occupied_full)
        if tail and not grow and body_len > 1:
            occ_after.discard(tail)
        occ_after.add(next_pos)

        path = bfs_path(next_pos, apples, width, height, occ_after)
        apple_dist = len(path) if path else float("inf")
        area = flood_area(next_pos, width, height, occ_after)
        score = 0.0

        if path:
            score += 50 - apple_dist  # push towards nearby apples
        else:
            score -= 15  # no reachable apple, deprioritize

        score += area * 0.6
        if area < body_len * 1.5:
            score -= 12  # avoid cramped positions

        if grow:
            score += 12  # reward immediate apple
        if opp_head:
            dist_to_opp = manhattan(next_pos, opp_head)
            if dist_to_opp == 0:
                score -= 80
            elif dist_to_opp == 1:
                score -= 8
            else:
                score += max(0, 3 - dist_to_opp * 0.2)

        candidates.append((score, area, move_name))

    if candidates:
        best_score = max(candidates, key=lambda c: c[0])[0]
        best_moves = [move_name for score, _, move_name in candidates if score == best_score]
        return random.choice(best_moves)

    for move_name, next_pos in neighbors(head, width, height):
        if next_pos not in occupied_full:
            return move_name

    return random.choice(list(DIRECTIONS.keys()))
