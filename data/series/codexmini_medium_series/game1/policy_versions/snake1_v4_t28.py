import random
from collections import deque
from typing import Iterable, List, Dict, Optional, Set, Tuple

DIRECTIONS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}


def in_bounds(pos: Tuple[int, int], width: int, height: int) -> bool:
    x, y = pos
    return 0 <= x < width and 0 <= y < height


def neighbors(pos: Tuple[int, int], width: int, height: int) -> Iterable[Tuple[str, Tuple[int, int]]]:
    for move, (dx, dy) in DIRECTIONS.items():
        nxt = (pos[0] + dx, pos[1] + dy)
        if in_bounds(nxt, width, height):
            yield move, nxt


def build_occupied(state: dict, ignore_my_tail: bool = False) -> Set[Tuple[int, int]]:
    occupied: Set[Tuple[int, int]] = set()
    you = state.get("you") or {}
    your_body = you.get("body", [])
    if you and you.get("alive"):
        for idx, segment in enumerate(your_body):
            if ignore_my_tail and idx == len(your_body) - 1 and len(your_body) > 1:
                continue
            occupied.add(tuple(segment))
    opponent = state.get("opponent") or {}
    if opponent and opponent.get("alive"):
        for segment in opponent.get("body", []):
            occupied.add(tuple(segment))
    return occupied


def bfs_path(start: Tuple[int, int], goals: Set[Tuple[int, int]], width: int, height: int,
             occupied: Set[Tuple[int, int]]) -> Optional[List[str]]:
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


def bfs_distances(start: Tuple[int, int], goals: Set[Tuple[int, int]], width: int, height: int,
                  occupied: Set[Tuple[int, int]]) -> Dict[Tuple[int, int], int]:
    distances: Dict[Tuple[int, int], int] = {}
    if not goals:
        return distances
    queue = deque([(start, 0)])
    visited = {start}
    while queue and len(distances) < len(goals):
        current, dist = queue.popleft()
        if current in goals and current not in distances:
            distances[current] = dist
        for _, nxt in neighbors(current, width, height):
            if nxt in visited or nxt in occupied:
                continue
            visited.add(nxt)
            queue.append((nxt, dist + 1))
    return distances


def flood_area(start: Tuple[int, int], width: int, height: int, occupied: Set[Tuple[int, int]],
               limit: Optional[int] = None) -> int:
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


def manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def move(state: dict, ctx) -> str:
    width = state["width"]
    height = state["height"]

    you = state["you"]
    your_body = [tuple(seg) for seg in you.get("body", [])]
    if not your_body:
        return random.choice(list(DIRECTIONS.keys()))
    head = your_body[0]
    tail = your_body[-1] if len(your_body) > 1 else None
    body_len = len(your_body)

    opponent = state.get("opponent") or {}
    opp_head = tuple(opponent["body"][0]) if opponent.get("alive") and opponent.get("body") else None
    opp_len = len(opponent.get("body", [])) if opponent.get("alive") else 0

    apples = {tuple(apple) for apple in state["apples"]}

    occupied_full = build_occupied(state, ignore_my_tail=False)
    occupied_safe = build_occupied(state, ignore_my_tail=True)

    area_before = flood_area(head, width, height, occupied_safe, limit=width * height)

    opponent_distances: Dict[Tuple[int, int], int] = {}
    if opp_head:
        opponent_distances = bfs_distances(opp_head, apples, width, height, occupied_full)

    candidates: List[Tuple[float, str]] = []

    for move_name, nxt in neighbors(head, width, height):
        if nxt in occupied_safe:
            continue

        grow = nxt in apples

        simulated_occupied = set(occupied_full)
        if tail and not grow and len(your_body) > 1:
            simulated_occupied.discard(tail)
        simulated_occupied.add(nxt)

        area_after = flood_area(nxt, width, height, simulated_occupied, limit=width * height)
        area_delta = area_after - area_before

        path = bfs_path(nxt, apples, width, height, simulated_occupied)
        our_distances = bfs_distances(nxt, apples, width, height, simulated_occupied)

        score = 0.0

        if path:
            score += max(0, 24 - len(path))
            score += 7
        else:
            score -= 14

        score += area_after * 0.5
        if area_delta < 0:
            score += area_delta * 1.4  # penalize shrink
        else:
            score += min(4, area_delta)

        for apple in apples:
            our_dist = our_distances.get(apple)
            if our_dist is None:
                continue
            score += max(0, 5 - our_dist)
            opp_dist = opponent_distances.get(apple)
            if opp_dist is None:
                score += 2
            else:
                if our_dist < opp_dist:
                    score += 3
                elif our_dist == opp_dist:
                    score -= 3
                else:
                    score -= 1 + (our_dist - opp_dist) * 0.6

        if grow:
            score += 12 + min(6, body_len * 0.3)

        if opp_head:
            dist_to_opp = manhattan(nxt, opp_head)
            if dist_to_opp == 0:
                score -= 999
            elif dist_to_opp == 1:
                adj_penalty = 30 if opp_len >= body_len else 16
                score -= adj_penalty
            else:
                score += max(0, 3 - 0.4 * dist_to_opp)

        candidates.append((score, move_name))

    if candidates:
        best_score = max(score for score, _ in candidates)
        best_moves = [move_name for score, move_name in candidates if score == best_score]
        return random.choice(best_moves)

    safe_moves = []
    for move_name, nxt in neighbors(head, width, height):
        if nxt not in occupied_full:
            safe_moves.append(move_name)
    if safe_moves:
        return random.choice(safe_moves)

    return random.choice(list(DIRECTIONS.keys()))
