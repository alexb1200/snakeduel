import random
from collections import deque
from typing import Iterable, List, Optional, Set, Tuple

DIRECTIONS = {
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


def add(pos: Tuple[int, int], delta: Tuple[int, int]) -> Tuple[int, int]:
    return pos[0] + delta[0], pos[1] + delta[1]


def valid_cell(pos: Tuple[int, int], width: int, height: int) -> bool:
    return 0 <= pos[0] < width and 0 <= pos[1] < height


def build_occupied(state: dict) -> Set[Tuple[int, int]]:
    occupied = set()
    for agent in ("you", "opponent"):
        body = state.get(agent, {}).get("body") or []
        for segment in body:
            occupied.add(tuple(segment))
    return occupied


def safe_moves(state: dict, width: int, height: int, apples: Set[Tuple[int, int]]) -> List[Tuple[str, Tuple[int, int]]]:
    my_body = state["you"]["body"] or []
    if not my_body:
        return []
    head = tuple(my_body[0])
    tail = tuple(my_body[-1]) if my_body else None
    occupied = build_occupied(state)
    safe = []

    last_move = state["move_history"][-1]["you"] if state["move_history"] else None
    forbidden = OPPOSITE.get(last_move)

    second = tuple(my_body[1]) if len(my_body) > 1 else None

    for move_dir, delta in DIRECTIONS.items():
        if move_dir == forbidden and second:
            continue
        nxt = add(head, delta)
        if not valid_cell(nxt, width, height):
            continue
        if second and nxt == second:
            continue
        if nxt in occupied:
            if tail and nxt == tail and nxt not in apples:
                pass
            else:
                continue
        safe.append((move_dir, nxt))
    return safe


def bfs(start: Tuple[int, int], targets: Set[Tuple[int, int]], width: int, height: int, occupied: Set[Tuple[int, int]], max_depth: Optional[int] = None) -> Optional[List[str]]:
    if not targets:
        return None
    queue = deque([(start, [])])
    visited = {start}
    limit = max_depth if max_depth is not None else width * height

    while queue:
        current, path = queue.popleft()
        if current in targets:
            return path
        if len(path) >= limit:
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


def flood_area(start: Tuple[int, int], occupied: Set[Tuple[int, int]], width: int, height: int, limit: Optional[int] = None) -> int:
    if limit is None:
        limit = width * height
    queue = deque([start])
    seen = {start}
    area = 0
    while queue and area < limit:
        current = queue.popleft()
        area += 1
        for delta in DIRECTIONS.values():
            nxt = add(current, delta)
            if not valid_cell(nxt, width, height):
                continue
            if nxt in occupied or nxt in seen:
                continue
            seen.add(nxt)
            queue.append(nxt)
    return area


def manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def head_on_threat(pos: Tuple[int, int], opponent_head: Optional[Tuple[int, int]], my_len: int, opponent_len: int) -> bool:
    if not opponent_head:
        return False
    dist = manhattan(pos, opponent_head)
    if dist == 0:
        return True
    if dist == 1 and my_len <= opponent_len:
        return True
    return False


def evaluate_move(
    move_pos: Tuple[int, int],
    move_dir: str,
    state: dict,
    occupied: Set[Tuple[int, int]],
    width: int,
    height: int,
    apples: Set[Tuple[int, int]],
    opponent_head: Optional[Tuple[int, int]],
    tail: Optional[Tuple[int, int]],
    my_len: int,
    opponent_len: int,
) -> float:
    grows = move_pos in apples
    future_occupied = set(occupied)
    if tail and not grows:
        future_occupied.discard(tail)
    future_occupied.add(move_pos)

    remaining_apples = {apple for apple in apples if apple != move_pos}

    apple_path = bfs(move_pos, remaining_apples, width, height, future_occupied)
    apple_dist = len(apple_path) if apple_path else None

    area = flood_area(move_pos, future_occupied, width, height)

    score = area * 3.0

    if grows:
        score += 200
    elif apple_dist is not None:
        score += max(0, 100 - apple_dist * 12)

    if apple_path:
        score += max(0, 80 - len(apple_path) * 8)

    if tail and not grows:
        tail_path = bfs(move_pos, {tail}, width, height, future_occupied)
        if tail_path:
            score += 45

    center = ((width - 1) / 2, (height - 1) / 2)
    center_dist = abs(move_pos[0] - center[0]) + abs(move_pos[1] - center[1])
    score += max(0, 30 - center_dist * 3)

    if move_pos[0] in (0, width - 1):
        score -= 10
    if move_pos[1] in (0, height - 1):
        score -= 10

    if head_on_threat(move_pos, opponent_head, my_len, opponent_len):
        score -= 280
    elif opponent_head:
        dist_head = manhattan(move_pos, opponent_head)
        if dist_head == 1:
            if my_len <= opponent_len:
                score -= 180
            else:
                score -= 70
        elif dist_head == 2 and my_len + 1 <= opponent_len:
            score -= 40

    return score


def move(state: dict, ctx) -> str:
    width = state["width"]
    height = state["height"]
    apples = {tuple(a) for a in state["apples"]}
    my_body = state["you"]["body"] or []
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

    best_move = None
    best_score = -float("inf")
    random.shuffle(safe)
    for move_dir, nxt in safe:
        score = evaluate_move(
            nxt,
            move_dir,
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
            best_move = move_dir

    if best_move:
        return best_move
    return safe[0][0]
