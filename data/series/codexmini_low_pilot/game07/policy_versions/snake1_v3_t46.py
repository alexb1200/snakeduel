import random
from collections import deque


def move(state, ctx):
    width = state["width"]
    height = state["height"]
    apples = {tuple(a) for a in state["apples"]}
    you = state["you"]
    opponent = state["opponent"]
    head = tuple(you["body"][0])
    opp_head = tuple(opponent["body"][0])
    moves = {
        "UP": (0, 1),
        "DOWN": (0, -1),
        "LEFT": (-1, 0),
        "RIGHT": (1, 0),
    }

    def in_bounds(pos):
        x, y = pos
        return 0 <= x < width and 0 <= y < height

    # We assume tails vacate unless growth occurs; conservatively treat both bodies minus their last cells as blocked.
    def blocked_cells():
        blocked = set()
        if you["body"]:
            blocked |= set(tuple(p) for p in you["body"][:-1])
        if opponent["body"]:
            blocked |= set(tuple(p) for p in opponent["body"][:-1])
        return blocked

    occupied = blocked_cells()

    def neighbors(pos):
        for move_dir, (dx, dy) in moves.items():
            nxt = (pos[0] + dx, pos[1] + dy)
            if not in_bounds(nxt):
                continue
            yield move_dir, nxt

    def manhattan(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def head_on_risk(pos):
        if pos == opp_head:
            return True
        if manhattan(pos, opp_head) == 1 and opponent["alive"]:
            return len(opponent["body"]) >= len(you["body"])
        return False

    def flood_size(start, blocked):
        visited = {start}
        queue = deque([start])
        count = 0
        while queue:
            cur = queue.popleft()
            count += 1
            for _, nxt in neighbors(cur):
                if nxt in blocked or nxt in visited:
                    continue
                visited.add(nxt)
                queue.append(nxt)
        return count

    def find_path_to_targets(targets):
        visited = {head}
        queue = deque([(head, [])])
        best = None
        while queue:
            pos, path = queue.popleft()
            if pos in targets:
                return path
            for move_dir, nxt in neighbors(pos):
                if nxt in occupied and nxt not in targets:
                    continue
                if nxt in visited:
                    continue
                visited.add(nxt)
                queue.append((nxt, path + [move_dir]))
        return best

    target_path = find_path_to_targets(apples)

    def evaluate_move(direction, next_head):
        if next_head in occupied:
            return -float("inf")
        if not in_bounds(next_head):
            return -float("inf")
        score = 0
        if next_head in apples:
            score += 40
        score += flood_size(next_head, occupied | {next_head}) / 4.0
        score -= 2 * manhattan(next_head, opp_head)
        if head_on_risk(next_head):
            score -= 30
        return score

    if target_path:
        next_dir = target_path[0]
        next_head = (head[0] + moves[next_dir][0], head[1] + moves[next_dir][1])
        if not head_on_risk(next_head):
            return next_dir

    move_scores = []
    for move_dir, (dx, dy) in moves.items():
        nxt = (head[0] + dx, head[1] + dy)
        move_scores.append((evaluate_move(move_dir, nxt), move_dir))

    move_scores.sort(reverse=True)
    for score, direction in move_scores:
        if score > -float("inf"):
            return direction

    safe_moves = []
    for move_dir, (dx, dy) in moves.items():
        nxt = (head[0] + dx, head[1] + dy)
        if in_bounds(nxt) and nxt not in occupied:
            safe_moves.append(move_dir)
    if safe_moves:
        return random.choice(safe_moves)

    return random.choice(list(moves.keys()))
