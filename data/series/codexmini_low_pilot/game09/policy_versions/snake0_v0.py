from collections import deque
from typing import Dict, List, Tuple, Set

MOVE_DELTAS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}


def add(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
    return a[0] + b[0], a[1] + b[1]


def in_bounds(cell: Tuple[int, int], width: int, height: int) -> bool:
    x, y = cell
    return 0 <= x < width and 0 <= y < height


def neighbors(cell: Tuple[int, int], width: int, height: int) -> List[Tuple[str, Tuple[int, int]]]:
    return [
        (move_name, add(cell, delta))
        for move_name, delta in MOVE_DELTAS.items()
        if in_bounds(add(cell, delta), width, height)
    ]


def flood_fill_area(start: Tuple[int, int], blocked: Set[Tuple[int, int]], width: int, height: int, limit: int = 400) -> int:
    queue = deque([start])
    visited = {start}
    area = 0
    while queue and area < limit:
        cell = queue.popleft()
        area += 1
        for _, nxt in neighbors(cell, width, height):
            if nxt in visited or nxt in blocked:
                continue
            visited.add(nxt)
            queue.append(nxt)
    return area


def move(state: Dict, ctx) -> str:
    width = state["width"]
    height = state["height"]
    you = state["you"]
    opponent = state["opponent"]
    apples = {tuple(apple) for apple in state["apples"]}
    head = tuple(you["body"][0])

    own_body = set(tuple(cell) for cell in you["body"][1:])
    opponent_body = set(tuple(cell) for cell in opponent["body"])
    blocked = own_body | opponent_body

    valid_moves = [
        (move_name, next_cell)
        for move_name, next_cell in neighbors(head, width, height)
        if next_cell not in blocked
    ]

    # Try to find shortest path to apple using BFS
    if valid_moves and apples:
        queue = deque()
        visited = {head}
        for move_name, next_cell in valid_moves:
            queue.append((next_cell, move_name, 1))
            visited.add(next_cell)

        while queue:
            cell, first_move, depth = queue.popleft()
            if cell in apples:
                return first_move
            for move_name, next_cell in neighbors(cell, width, height):
                if next_cell in visited or next_cell in blocked:
                    continue
                visited.add(next_cell)
                queue.append((next_cell, first_move, depth + 1))

    # No apple path: choose move that maximizes open space and keeps distance from opponent head
    opponent_head = tuple(opponent["body"][0])
    best_move = None
    best_score = (-1, -1)  # (area, distance)

    for move_name, next_cell in neighbors(head, width, height):
        if next_cell in blocked:
            continue
        area = flood_fill_area(next_cell, blocked | {next_cell}, width, height)
        dist = abs(next_cell[0] - opponent_head[0]) + abs(next_cell[1] - opponent_head[1])
        score = (area, dist)
        if score > best_score:
            best_score = score
            best_move = move_name

    if best_move:
        return best_move

    # Final fallback: if no safe move, allow moving into tail (hoping tail vacates) or pick any legal move
    vacated_tail = tuple(you["body"][-1])
    for move_name, next_cell in neighbors(head, width, height):
        if next_cell == vacated_tail:
            return move_name
    if valid_moves:
        return valid_moves[0][0]
    # As last resort, return UP
    return "UP"
