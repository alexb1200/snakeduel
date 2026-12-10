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


def build_occupied(
    state: dict,
    ignore_my_tail: bool = False,
    ignore_opponent_tail: bool = False,
) -> Set[Tuple[int, int]]:
    occupied: Set[Tuple[int, int]] = set()
    you = state.get("you", {})
    if you.get("alive"):
        your_body = [tuple(seg) for seg in you.get("body", [])]
        for idx, segment in enumerate(your_body):
            if ignore_my_tail and idx == len(your_body) - 1 and len(your_body) > 1:
                continue
            occupied.add(segment)
    opponent = state.get("opponent", {})
    if opponent.get("alive"):
        opp_body = [tuple(seg) for seg in opponent.get("body", [])]
        for idx, segment in enumerate(opp_body):
            if ignore_opponent_tail and idx == len(opp_body) - 1 and len(opp_body) > 1:
                continue
            occupied.add(segment)
    return occupied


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


def bfs_nearest_distance(
    start: Tuple[int, int],
    goals: Set[Tuple[int, int]],
    width: int,
    height: int,
    occupied: Set[Tuple[int, int]],
) -> Optional[int]:
    if not goals:
        return None
    queue = deque([(start, 0)])
    visited = {start}
    while queue:
        current, dist = queue.popleft()
        if current in goals:
            return dist
        for _, nxt in neighbors(current, width, height):
            if nxt in visited or nxt in occupied:
                continue
            visited.add(nxt)
            queue.append((nxt, dist + 1))
    return None


def move(state: dict, ctx) -> str:
    you = state.get("you", {})
    if not you.get("alive"):
        return random.choice(list(DIRECTIONS.keys()))
    your_body = [tuple(seg) for seg in you.get("body", [])]
    if not your_body:
        return random.choice(list(DIRECTIONS.keys()))
    head = your_body[0]
    tail = your_body[-1] if len(your_body) > 1 else None
    you_len = len(your_body)

    opponent = state.get("opponent", {})
    opp_alive = opponent.get("alive", False)
    opp_body = [tuple(seg) for seg in opponent.get("body", [])] if opp_alive else []
    opp_head = opp_body[0] if opp_body else None
    opp_len = len(opp_body)

    apples_set = {tuple(apple) for apple in state.get("apples", [])}

    occupied_full = build_occupied(state, ignore_my_tail=False, ignore_opponent_tail=False)
    occupied_safe = build_occupied(state, ignore_my_tail=True, ignore_opponent_tail=True)

    opponent_next: Set[Tuple[int, int]] = set()
    if opp_head and opp_alive:
        opp_occupied_safe = set(
            seg
            for idx, seg in enumerate(opp_body)
            if not (idx == len(opp_body) - 1 and len(opp_body) > 1)
        )
        for _, nxt in neighbors(opp_head, state["width"], state["height"]):
            if nxt not in opp_occupied_safe:
                opponent_next.add(nxt)

    area_before = flood_area(head, state["width"], state["height"], occupied_safe)

    candidates: List[Tuple[float, str]] = []
    for move_name, nxt in neighbors(head, state["width"], state["height"]):
        if nxt in occupied_safe:
            continue
        if opp_head and nxt == opp_head:
            continue

        grow = nxt in apples_set
        if nxt in opponent_next and opp_len >= you_len:
            continue

        simulated_occupied = set(occupied_full)
        if tail and not grow:
            simulated_occupied.discard(tail)
        simulated_occupied.add(nxt)

        area_after = flood_area(nxt, state["width"], state["height"], simulated_occupied)
        dist_to_apple = bfs_nearest_distance(
            nxt,
            apples_set,
            state["width"],
            state["height"],
            simulated_occupied,
        )

        if dist_to_apple is None and not grow:
            # no reachable apple or danger of aimless roaming
            continue

        score = 0.0
        if grow:
            score += 38 + min(12, you_len * 0.6)
        if dist_to_apple is not None:
            score += max(0.0, 18 - dist_to_apple * 1.6)
        score += area_after * 1.45

        if area_after < max(6, you_len // 2 + 3):
            score -= 24
        elif area_before - area_after > 3:
            score -= 12

        if nxt in opponent_next:
            score -= 18
        if opp_head:
            head_dist = abs(nxt[0] - opp_head[0]) + abs(nxt[1] - opp_head[1])
            if head_dist == 1:
                score -= 10 if opp_len >= you_len else 5
            else:
                score -= max(0, 2 - head_dist) * 2.1

        candidates.append((score, move_name))

    if candidates:
        best_score = max(score for score, _ in candidates)
        best_moves = [move_name for score, move_name in candidates if score == best_score]
        return random.choice(best_moves)

    fallback: List[str] = []
    for move_name, nxt in neighbors(head, state["width"], state["height"]):
        if nxt not in occupied_full:
            fallback.append(move_name)
    if fallback:
        return random.choice(fallback)

    return random.choice(list(DIRECTIONS.keys()))
