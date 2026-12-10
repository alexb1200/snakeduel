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

    def neighbors(pos):
        for move_dir, (dx, dy) in moves.items():
            nxt = (pos[0] + dx, pos[1] + dy)
            if in_bounds(nxt):
                yield move_dir, nxt

    # Estimate cells that will be occupied (conservatively ignore tail freeing)
    def blocked_cells():
        blocked = set()
        if you["body"]:
            blocked |= set(tuple(p) for p in you["body"][:-1])
        if opponent["body"]:
            blocked |= set(tuple(p) for p in opponent["body"][:-1])
        return blocked

    occupied = blocked_cells()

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

    def bfs_distance_to_targets(start, targets, blocked):
        if not targets:
            return None
        queue = deque([(start, 0)])
        visited = {start}
        while queue:
            pos, dist = queue.popleft()
            if pos in targets:
                return dist
            for _, nxt in neighbors(pos):
                if nxt in blocked or nxt in visited:
                    continue
                visited.add(nxt)
                queue.append((nxt, dist + 1))
        return None

    # Opponent potential next positions (for head-on safety)
    def opponent_next_positions():
        possible = {opp_head}
        for _, nxt in neighbors(opp_head):
            possible.add(nxt)
        return possible

    opp_next = opponent_next_positions()

    def evaluate_direction(move_dir):
        dx, dy = moves[move_dir]
        nxt_head = (head[0] + dx, head[1] + dy)
        if not in_bounds(nxt_head):
            return -float("inf"), None
        if nxt_head in occupied:
            return -float("inf"), None
        if nxt_head in opp_next:
            # avoid risking head-on collision next turn
            penalty = -40
        else:
            penalty = 0

        new_blocked = occupied | {nxt_head}
        # If we expect to eat apple this turn, tail doesn't move; keep tail blocked
        if nxt_head not in apples and you["body"]:
            new_blocked.discard(tuple(you["body"][-1]))  # tail vacates

        dist = bfs_distance_to_targets(nxt_head, apples, new_blocked)
        dist_score = 0
        if dist is not None and dist > 0:
            dist_score = 50 / dist
        elif dist == 0:
            dist_score = 70

        flood = flood_size(nxt_head, new_blocked) / 2.0

        danger = 0
        if opponent["alive"]:
            manh = abs(nxt_head[0] - opp_head[0]) + abs(nxt_head[1] - opp_head[1])
            danger = -5 * max(0, 4 - manh)

        apple_gain = 0
        if nxt_head in apples:
            apple_gain = 120

        return apple_gain + dist_score + flood + danger + penalty, nxt_head

    scored_moves = []
    for dir_name in moves:
        score, nxt = evaluate_direction(dir_name)
        scored_moves.append((score, dir_name))

    scored_moves.sort(reverse=True)
    best_score, best_move = scored_moves[0]
    if best_score == -float("inf"):
        safe_dirs = []
        for move_dir, (dx, dy) in moves.items():
            nxt = (head[0] + dx, head[1] + dy)
            if in_bounds(nxt) and nxt not in occupied:
                safe_dirs.append(move_dir)
        if safe_dirs:
            return random.choice(safe_dirs)
        return random.choice(list(moves.keys()))
    return best_move
