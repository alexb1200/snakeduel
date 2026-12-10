import random
from collections import deque
from typing import Dict, Iterable, List, Optional, Set, Tuple

DIRECTIONS: Dict[str, Tuple[int, int]] = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}


def in_bounds(pos: Tuple[int, int], width: int, height: int) -> bool:
    x, y = pos
    return 0 <= x < width and 0 <= y < height


def neighbors(
    pos: Tuple[int, int], width: int, height: int
) -> Iterable[Tuple[str, Tuple[int, int]]]:
    for move, (dx, dy) in DIRECTIONS.items():
        nxt = (pos[0] + dx, pos[1] + dy)
        if in_bounds(nxt, width, height):
            yield move, nxt


def build_occupied(state: dict, ignore_my_tail: bool = False) -> Set[Tuple[int, int]]:
    occupied: Set[Tuple[int, int]] = set()
    you = state.get("you", {})
    your_body = you.get("body", [])
    if you.get("alive"):
        for idx, segment in enumerate(your_body):
            if ignore_my_tail and idx == len(your_body) - 1 and len(your_body) > 1:
                continue
            occupied.add(tuple(segment))
    opponent = state.get("opponent", {})
    if opponent.get("alive"):
        for segment in opponent.get("body", []):
            occupied.add(tuple(segment))
    return occupied


def bfs_distances(
    start: Tuple[int, int],
    goals: Set[Tuple[int, int]],
    width: int,
    height: int,
    occupied: Set[Tuple[int, int]],
    limit: Optional[int] = None,
) -> Dict[Tuple[int, int], int]:
    distances: Dict[Tuple[int, int], int] = {}
    if not goals:
        return distances
    queue = deque([(start, 0)])
    visited = {start}
    while queue and (limit is None or len(distances) < limit):
        current, dist = queue.popleft()
        if current in goals and current not in distances:
            distances[current] = dist
            if len(distances) >= len(goals):
                break
        for _, nxt in neighbors(current, width, height):
            if nxt in visited or nxt in occupied:
                continue
            visited.add(nxt)
            queue.append((nxt, dist + 1))
    return distances


def flood_area(
    start: Tuple[int, int],
    width: int,
    height: int,
    occupied: Set[Tuple[int, int]],
    limit: Optional[int] = None,
) -> int:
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
    opponent = state.get("opponent") or {}
    your_body = [tuple(seg) for seg in you.get("body", [])]
    if not your_body:
        return random.choice(list(DIRECTIONS.keys()))
    head = your_body[0]
    tail = your_body[-1] if len(your_body) > 1 else None
    body_len = len(your_body)

    opp_alive = opponent.get("alive", False)
    opp_body = [tuple(seg) for seg in opponent.get("body", [])] if opp_alive else []
    opp_head = opp_body[0] if opp_body else None
    opp_len = len(opp_body)

    apples = {tuple(apple) for apple in state["apples"]}

    occupied_full = build_occupied(state, ignore_my_tail=False)
    occupied_safe = build_occupied(state, ignore_my_tail=True)

    area_before = flood_area(head, width, height, occupied_safe, limit=None)

    opponent_distances: Dict[Tuple[int, int], int] = {}
    if opp_head:
        opponent_distances = bfs_distances(
            opp_head, apples, width, height, occupied_full
        )

    candidates: List[Tuple[float, str]] = []

    for move_name, nxt in neighbors(head, width, height):
        if nxt in occupied_safe:
            continue

        grow = nxt in apples

        simulated_occupied = set(occupied_full)
        if tail and not grow and len(your_body) > 1:
            simulated_occupied.discard(tail)
        simulated_occupied.add(nxt)

        # Evaluate area size to avoid self-trapping
        area_after = flood_area(nxt, width, height, simulated_occupied, limit=width * height)
        area_delta = area_after - area_before

        distances = bfs_distances(nxt, apples, width, height, simulated_occupied)
        nearest_dist = min(distances.values()) if distances else None

        score = 0.0

        if nearest_dist is not None:
            closeness = (width + height) - nearest_dist
            score += closeness * 1.1
            score += (5 / (1 + nearest_dist)) * 5
        else:
            score -= 18  # no reachable apple

        # Reward getting closer to multiple apples
        apple_claim_score = 0.0
        for apple, dist in distances.items():
            apple_claim_score += max(0.0, 4.0 - dist)
            opp_dist = opponent_distances.get(apple)
            if opp_dist is not None:
                if dist < opp_dist:
                    apple_claim_score += 1.2
                elif dist > opp_dist:
                    apple_claim_score -= 0.8 * (dist - opp_dist)
        score += apple_claim_score

        # Encourage open space
        score += area_after * 0.4
        if area_after < max(10, body_len * 2):
            score -= 15  # avoid narrowing ourselves
        elif area_after - area_before < -4:
            score -= 6  # penalize sharp shrink

        if grow:
            score += 16 + min(5, body_len * 0.4)

        if opp_head:
            head_dist = manhattan(nxt, opp_head)
            if head_dist == 0:
                score -= 999
            elif head_dist == 1:
                score -= 28 if opp_len >= body_len else 18
            else:
                score += max(0, 2 - head_dist * 0.2)

        candidates.append((score, move_name))

    if candidates:
        best_score = max(score for score, _ in candidates)
        best_moves = [move_name for score, move_name in candidates if score == best_score]
        return random.choice(best_moves)

    # No safe move yet? fallback to any non-lethal move (without tail ignore)
    fallback_moves = []
    for move_name, nxt in neighbors(head, width, height):
        if nxt not in occupied_full:
            fallback_moves.append(move_name)
    if fallback_moves:
        return random.choice(fallback_moves)

    return random.choice(list(DIRECTIONS.keys()))
