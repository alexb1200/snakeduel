import random
from collections import deque

def move(state, ctx):
    width = state["width"]
    height = state["height"]
    own = state["you"]
    opponent = state["opponent"]
    apples = {tuple(a) for a in state["apples"]}
    head = tuple(own["body"][0])

    moves = {
        "UP": (0, 1),
        "DOWN": (0, -1),
        "LEFT": (-1, 0),
        "RIGHT": (1, 0),
    }

    def in_bounds(pos):
        x, y = pos
        return 0 <= x < width and 0 <= y < height

    blocked = set()
    if own["body"]:
        blocked |= set(tuple(p) for p in own["body"][:-1])
    if opponent["body"]:
        blocked |= set(tuple(p) for p in opponent["body"][:-1])

    opp_head = tuple(opponent["body"][0])
    dangerous_cells = set()
    for dx, dy in moves.values():
        dangerous_cells.add((opp_head[0] + dx, opp_head[1] + dy))

    def bfs(targets, avoid_cells=None):
        if avoid_cells is None:
            avoid_cells = set()
        visited = {head}
        queue = deque([(head, [])])
        while queue:
            pos, path = queue.popleft()
            if pos in targets:
                return path
            for move_dir, (dx, dy) in moves.items():
                nxt = (pos[0] + dx, pos[1] + dy)
                if not in_bounds(nxt):
                    continue
                if nxt in blocked:
                    continue
                if nxt in avoid_cells and len(path) == 0:
                    continue
                if nxt in visited:
                    continue
                visited.add(nxt)
                queue.append((nxt, path + [move_dir]))
        return None

    target_path = bfs(apples, dangerous_cells)
    if not target_path:
        target_path = bfs(apples)

    if target_path:
        next_pos = (head[0] + moves[target_path[0]][0], head[1] + moves[target_path[0]][1])
        if next_pos in dangerous_cells:
            safe_alternatives = []
            for move_dir, (dx, dy) in moves.items():
                nxt = (head[0] + dx, head[1] + dy)
                if in_bounds(nxt) and nxt not in blocked and nxt not in dangerous_cells:
                    safe_alternatives.append(move_dir)
            if safe_alternatives:
                return random.choice(safe_alternatives)
        return target_path[0]

    def flood_fill(start):
        visited = {start}
        queue = deque([start])
        count = 0
        while queue and count < 200:
            pos = queue.popleft()
            count += 1
            for dx, dy in moves.values():
                nxt = (pos[0] + dx, pos[1] + dy)
                if not in_bounds(nxt):
                    continue
                if nxt in blocked or nxt in visited:
                    continue
                visited.add(nxt)
                queue.append(nxt)
        return count

    best_moves = []
    best_score = -1
    for move_dir, (dx, dy) in moves.items():
        nxt = (head[0] + dx, head[1] + dy)
        if not in_bounds(nxt):
            continue
        if nxt in blocked:
            continue
        if nxt in dangerous_cells:
            continue
        space = flood_fill(nxt)
        if space > best_score:
            best_score = space
            best_moves = [move_dir]
        elif space == best_score:
            best_moves.append(move_dir)

    if best_moves:
        return random.choice(best_moves)

    fallback = []
    for move_dir, (dx, dy) in moves.items():
        nxt = (head[0] + dx, head[1] + dy)
        if in_bounds(nxt) and nxt not in blocked:
            fallback.append(move_dir)
    if fallback:
        return random.choice(fallback)

    return random.choice(list(moves.keys()))
