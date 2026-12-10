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

    def blocked_cells(exclude_tail=False):
        blocked = set()
        if you["body"]:
            blocked |= set(tuple(p) for p in you["body"][:-1] or [])
            if exclude_tail and len(you["body"]) > 0:
                blocked.add(tuple(you["body"][0]))
        if opponent["body"]:
            blocked |= set(tuple(p) for p in opponent["body"][:-1])
        return blocked

    occupied = blocked_cells(False)

    def neighbors(pos):
        for move_dir, (dx, dy) in moves.items():
            nxt = (pos[0] + dx, pos[1] + dy)
            if not in_bounds(nxt):
                continue
            yield move_dir, nxt

    def distance(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    # anticipate dangerous cells if opponent can reach
    dangerous = set()
    for _, nxt in neighbors(opp_head):
        dangerous.add(nxt)
    if opponent["body"]:
        dangerous.add(opp_head)

    # don't move into contested cell if opponent can get there as fast as we can
    def conservative_path(targets):
        visited = {head}
        queue = deque([(head, [], 0)])
        best = None
        while queue:
            pos, path, depth = queue.popleft()
            if pos in targets:
                if best is None or len(path) < len(best[0]) or (
                    path and depth < len(best[0])
                ):
                    best = (path, pos)
                continue
            for move_dir, nxt in neighbors(pos):
                if nxt in occupied and nxt not in targets:
                    continue
                if nxt in visited:
                    continue
                visited.add(nxt)
                queue.append((nxt, path + [move_dir], depth + 1))
        return best[0] if best else None

    target_path = conservative_path(apples)

    def flood_fill(start, blocked):
        visited = {start}
        queue = deque([start])
        count = 0
        while queue:
            pos = queue.popleft()
            count += 1
            for _, nxt in neighbors(pos):
                if nxt in blocked or nxt in visited:
                    continue
                visited.add(nxt)
                queue.append(nxt)
        return count

    def head_on_risk(next_head):
        if distance(next_head, opp_head) == 0:
            return True
        if distance(next_head, opp_head) == 1:
            return opponent["alive"] and len(opponent["body"]) >= len(you["body"])
        return False

    def evaluate_move(move_dir, next_head):
        if next_head in occupied:
            return -999
        if not in_bounds(next_head):
            return -999
        score = 0
        if next_head in apples:
            score += 10
        score -= head_on_risk(next_head) * 5
        score += flood_fill(next_head, occupied | {next_head}) / 10.0
        score -= distance(next_head, opp_head) * 0.1
        return score

    if target_path:
        next_dir = target_path[0]
        next_head = (head[0] + moves[next_dir][0], head[1] + moves[next_dir][1])
        if not head_on_risk(next_head):
            return next_dir

    move_scores = []
    for move_dir, (dx, dy) in moves.items():
        nxt = (head[0] + dx, head[1] + dy)
        sc = evaluate_move(move_dir, nxt)
        move_scores.append((sc, move_dir))

    move_scores.sort(reverse=True)
    for sc, move_dir in move_scores:
        if sc > -500:
            return move_dir

    # fallback safe random
    safe_moves = []
    for move_dir, (dx, dy) in moves.items():
        nxt = (head[0] + dx, head[1] + dy)
        if in_bounds(nxt) and nxt not in occupied:
            safe_moves.append(move_dir)
    if safe_moves:
        return random.choice(safe_moves)

    return random.choice(list(moves.keys()))
