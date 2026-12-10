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


def build_occupied(state, ignore_tail=False):
    occupied = set()
    for snake_key in ("you", "opponent"):
        snake = state.get(snake_key)
        if not snake or not snake.get("alive"):
            continue
        body = snake["body"]
        limit = len(body)
        if ignore_tail and len(body) > 1:
            limit -= 1
        for idx in range(limit):
            occupied.add(tuple(body[idx]))
    return occupied


def find_path(start, goals, width, height, occupied):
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


def flood_fill_size(start, width, height, occupied, limit=None):
    queue = deque([start])
    visited = {start}
    while queue:
        current = queue.popleft()
        if limit and len(visited) >= limit:
            break
        for _, nxt in neighbors(current, width, height):
            if nxt in occupied or nxt in visited:
                continue
            visited.add(nxt)
            queue.append(nxt)
    return len(visited)


def simulate_move_occupation(occupied, tail, next_pos, grow):
    result = set(occupied)
    result.add(next_pos)
    if not grow and tail is not None:
        result.discard(tail)
    return result


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def move(state, ctx):
    head = tuple(state["you"]["body"][0])
    width = state["width"]
    height = state["height"]
    apples = {tuple(ap) for ap in state["apples"]}
    occupied_full = build_occupied(state, ignore_tail=False)
    occupied_lax = build_occupied(state, ignore_tail=True)
    tail = tuple(state["you"]["body"][-1]) if state["you"]["body"] else None
    opponent = state.get("opponent", {})
    opp_head = (
        tuple(opponent["body"][0])
        if opponent and opponent.get("alive") and opponent.get("body")
        else None
    )
    min_room_needed = len(state["you"]["body"])
    best_apple_path = find_path(head, apples, width, height, occupied_lax) if apples else None
    path_first_move = best_apple_path[0] if best_apple_path else None

    candidates = []
    for move_name, next_pos in neighbors(head, width, height):
        if next_pos in occupied_lax:
            continue
        grow = next_pos in apples
        occ_after = simulate_move_occupation(occupied_full, tail, next_pos, grow)
        area_after = flood_fill_size(next_pos, width, height, occ_after, limit=width * height)
        occ_for_search = set(occ_after)
        occ_for_search.discard(next_pos)
        future_path = find_path(next_pos, apples, width, height, occ_for_search) if apples else None
        dist_to_apple = len(future_path) if future_path else (width * height)
        score = area_after - 2 * dist_to_apple
        if next_pos in apples:
            score += 8
        if area_after < min_room_needed:
            score -= 5
        if path_first_move and move_name == path_first_move:
            score += 4
        if opp_head:
            if manhattan(next_pos, opp_head) == 0:
                # Avoid moving directly into opponent head (should already be occupied full)
                score -= 10
            elif manhattan(next_pos, opp_head) == 1:
                score -= 3
        candidates.append((score, area_after, -dist_to_apple, move_name))

    if not candidates:
        for move_name, next_pos in neighbors(head, width, height):
            if next_pos not in occupied_full:
                return move_name
        return "UP"

    best = max(candidates)
    return best[3]
