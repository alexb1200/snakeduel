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
    your_body = [tuple(seg) for seg in you.get("body", [])]
    if you.get("alive"):
        for idx, segment in enumerate(your_body):
            if ignore_my_tail and idx == len(your_body) - 1 and len(your_body) > 1:
                continue
            occupied.add(segment)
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


def evaluate_candidate(
    move_name: str,
    nxt: Tuple[int, int],
    state: dict,
    occupied_full: Set[Tuple[int, int]],
    occupied_safe: Set[Tuple[int, int]],
    area_before: int,
    apples_set: Set[Tuple[int, int]],
    opponent_next_positions: Set[Tuple[int, int]],
    opp_head: Optional[Tuple[int, int]],
) -> Optional[float]:
    you = state.get("you", {})
    your_body = [tuple(seg) for seg in you.get("body", [])]
    tail = your_body[-1] if len(your_body) > 1 else None
    opponent = state.get("opponent", {})
    opp_body = [tuple(seg) for seg in opponent.get("body", [])] if opponent.get("alive") else []
    opp_alive = opponent.get("alive", False)

    grow = nxt in apples_set

    simulated_occupied = set(occupied_full)
    if tail and not grow and len(your_body) > 1:
        simulated_occupied.discard(tail)
    simulated_occupied.add(nxt)

    area_after = flood_area(nxt, state["width"], state["height"], simulated_occupied)

    distances = bfs_distances(
        nxt,
        apples_set,
        state["width"],
        state["height"],
        simulated_occupied,
        limit=len(apples_set),
    )
    nearest_dist = min(distances.values()) if distances else None

    if nearest_dist is None and not grow:
        return None  # no safe path; deprioritize

    score = 0.0
    if nearest_dist is not None:
        score += max(0.0, 12 - nearest_dist * 1.5)
        score += max(0.0, 5 - nearest_dist) * 2
    else:
        score -= 12

    if grow:
        score += 10 + min(6, len(your_body) * 0.4)

    score += area_after * 0.42
    if area_after < max(12, len(your_body) * 1.5):
        score -= 21
    elif area_after - area_before < -4:
        score -= 9

    if opp_head:
        head_dist = abs(nxt[0] - opp_head[0]) + abs(nxt[1] - opp_head[1])
        if head_dist == 0:
            return None
        if head_dist == 1:
            if len(opp_body) >= len(your_body):
                score -= 28
            else:
                score -= 16
        score -= max(0, 3 - head_dist) * 1.5

    if nxt in opponent_next_positions:
        score -= 25

    if nxt in occupied_safe:
        score -= 18

    return score


def move(state: dict, ctx) -> str:
    you = state.get("you", {})
    your_body = [tuple(seg) for seg in you.get("body", [])]
    if not your_body or not you.get("alive"):
        return random.choice(list(DIRECTIONS.keys()))

    head = your_body[0]
    tail = your_body[-1] if len(your_body) > 1 else None

    opponent = state.get("opponent", {})
    opp_alive = opponent.get("alive", False)
    opp_body = [tuple(seg) for seg in opponent.get("body", [])] if opp_alive else []
    opp_head = opp_body[0] if opp_body else None

    apples_set = {tuple(apple) for apple in state["apples"]}

    occupied_full = build_occupied(state, ignore_my_tail=False)
    occupied_safe = build_occupied(state, ignore_my_tail=True)

    opponent_next_positions: Set[Tuple[int, int]] = set()
    if opp_head and opp_alive:
        opp_tail = opp_body[-1] if len(opp_body) > 1 else None
        opp_safe = set(
            seg for seg in opp_body if not (opp_tail and seg == opp_tail and len(opp_body) > 1)
        )
        for _, nxt in neighbors(opp_head, state["width"], state["height"]):
            if nxt not in opp_safe:
                opponent_next_positions.add(nxt)

    area_before = flood_area(head, state["width"], state["height"], occupied_safe)

    candidates: List[Tuple[float, str]] = []
    for move_name, nxt in neighbors(head, state["width"], state["height"]):
        if nxt in occupied_safe:
            continue
        if opp_head and nxt == opp_head:
            continue

        score = evaluate_candidate(
            move_name,
            nxt,
            state,
            occupied_full,
            occupied_safe,
            area_before,
            apples_set,
            opponent_next_positions,
            opp_head,
        )
        if score is None:
            continue
        candidates.append((score, move_name))

    if candidates:
        best_score = max(score for score, _ in candidates)
        best_moves = [move_name for score, move_name in candidates if score == best_score]
        return random.choice(best_moves)

    fallback_moves: List[str] = []
    for move_name, nxt in neighbors(head, state["width"], state["height"]):
        if nxt not in occupied_full:
            fallback_moves.append(move_name)
    if fallback_moves:
        return random.choice(fallback_moves)

    return random.choice(list(DIRECTIONS.keys()))
