import random
from collections import deque
from typing import Iterable, Tuple, Set, Optional, Dict, List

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


def flood_area(start: Tuple[int, int], width: int, height: int, occupied: Set[Tuple[int, int]], limit: Optional[int] = None) -> int:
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
    head = your_body[0]
    tail = your_body[-1] if your_body else None
    body_len = len(your_body)

    opponent = state.get("opponent") or {}
    opp_head = tuple(opponent["body"][0]) if opponent.get("alive") and opponent.get("body") else None
    opp_len = len(opponent.get("body", [])) if opponent.get("alive") else 0

    apples = {tuple(apple) for apple in state["apples"]}
    occupied_full = build_occupied(state, ignore_my_tail=False)
    occupied_safe = build_occupied(state, ignore_my_tail=True)

    candidates: List[Tuple[float, str]] = []

    for move_name, nxt in neighbors(head, width, height):
        if nxt in occupied_safe:
            continue

        grow = nxt in apples

        simulated_occupied = set(occupied_full)
        if tail and not grow and body_len > 1:
            simulated_occupied.discard(tail)
        simulated_occupied.add(nxt)

        path = bfs_path(nxt, apples, width, height, simulated_occupied)
        area = flood_area(nxt, width, height, simulated_occupied, limit=width * height // 2)

        score = 0.0

        if path:
            score += max(0, 40 - len(path))  # prefer short apple paths
            score += 15  # having a reachable apple is good
        else:
            score -= 18  # no apple path is bad

        score += area * 0.6
        if area < body_len * 1.5:
            score -= 11  # avoid getting boxed in

        if grow:
            score += 18 + max(0, body_len * 0.4)

        if opp_head:
            dist_to_opp = manhattan(nxt, opp_head)
            if dist_to_opp == 0:
                score -= 80
            elif dist_to_opp == 1:
                score -= 15 if opp_len >= body_len else 1
            else:
                score += max(0, 5 - dist_to_opp * 0.5)

            # Do not step into a shared neighbor if opponent likely can reach it
            for _, opp_next in neighbors(opp_head, width, height):
                if opp_next == nxt:
                    score -= 8 if opp_len >= body_len else 3

        candidates.append((score, move_name))

    if candidates:
        best_score = max(score for score, _ in candidates)
        best_moves = [move_name for score, move_name in candidates if score == best_score]
        return random.choice(best_moves)

    for move_name, nxt in neighbors(head, width, height):
        if nxt not in occupied_full:
            return move_name

    return random.choice(list(DIRECTIONS.keys()))
