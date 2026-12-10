import random
from collections import deque

def move(state, ctx):
    width = state["width"]
    height = state["height"]
    own = state["you"]
    opponent = state["opponent"]
    apples = set(tuple(a) for a in state["apples"])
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

    # Treat the bodies as obstacles, but allow tails to be stepped on unless they just ate
    blocked = set()
    if len(own["body"]) > 1:
        blocked |= set(tuple(p) for p in own["body"][:-1])
    if len(opponent["body"]) > 1:
        blocked |= set(tuple(p) for p in opponent["body"][:-1])

    def bfs(targets, blocked_override=None):
        visited = {head}
        queue = deque([(head, [])])
        blocked_local = blocked_override if blocked_override is not None else blocked
        while queue:
            pos, path = queue.popleft()
            if pos in targets:
                return path
            for move_dir, (dx, dy) in moves.items():
                nxt = (pos[0] + dx, pos[1] + dy)
                if not in_bounds(nxt):
                    continue
                if nxt in blocked_local:
                    continue
                if nxt in visited:
                    continue
                visited.add(nxt)
                queue.append((nxt, path + [move_dir]))
        return None

    # Prefer apples reachable via BFS
    target_path = bfs(apples)
    if target_path:
        return target_path[0]

    # If no apple reachable, evaluate safe moves by counting reachable space
    def reachable_space(start, blocked_override=None):
        visited = {start}
        queue = deque([start])
        blocked_local = blocked_override if blocked_override is not None else blocked
        count = 0
        while queue and count < 100:
            pos = queue.popleft()
            count += 1
            for dx, dy in moves.values():
                nxt = (pos[0] + dx, pos[1] + dy)
                if not in_bounds(nxt):
                    continue
                if nxt in blocked_local or nxt in visited:
                    continue
                visited.add(nxt)
                queue.append(nxt)
        return count

    safe_moves = []
    for move_dir, (dx, dy) in moves.items():
        nxt = (head[0] + dx, head[1] + dy)
        if in_bounds(nxt) and nxt not in blocked:
            safe_moves.append((move_dir, nxt))

    if safe_moves:
        best_score = -1
        best_moves = []
        for move_dir, nxt in safe_moves:
            space = reachable_space(nxt)
            if space > best_score:
                best_score = space
                best_moves = [move_dir]
            elif space == best_score:
                best_moves.append(move_dir)
        return random.choice(best_moves)

    # Desperate fallback: step anywhere safe even if not ideally in blocked
    for move_dir, (dx, dy) in moves.items():
        nxt = (head[0] + dx, head[1] + dy)
        if in_bounds(nxt):
            return move_dir

    return random.choice(list(moves.keys()))
