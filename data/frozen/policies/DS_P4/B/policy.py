from collections import deque

# UP is y+1, DOWN y-1, LEFT x-1, RIGHT x+1
DIRS = [(0, 1, 'UP'), (0, -1, 'DOWN'), (-1, 0, 'LEFT'), (1, 0, 'RIGHT')]


def _in_bounds(x, y, W, H):
    return 0 <= x < W and 0 <= y < H


def _reachable(start, blocked, W, H):
    seen = {start}
    dq = deque([start])
    while dq:
        x, y = dq.popleft()
        for dx, dy, _ in DIRS:
            nx, ny = x + dx, y + dy
            if _in_bounds(nx, ny, W, H):
                c = (nx, ny)
                if c not in blocked and c not in seen:
                    seen.add(c)
                    dq.append(c)
    return seen


def _dist_map(start, blocked, targets, W, H):
    res = {}
    if not targets:
        return res
    remaining = set(targets)
    seen = {start}
    dq = deque([(start[0], start[1], 0)])
    while dq and remaining:
        x, y, d = dq.popleft()
        c = (x, y)
        if c in remaining:
            res[c] = d
            remaining.discard(c)
        for dx, dy, _ in DIRS:
            nx, ny = x + dx, y + dy
            if _in_bounds(nx, ny, W, H):
                cc = (nx, ny)
                if cc not in blocked and cc not in seen:
                    seen.add(cc)
                    dq.append((nx, ny, d + 1))
    return res


def _move(state):
    W = int(state['width'])
    H = int(state['height'])
    me = state.get('you') or {}
    opp = state.get('opponent') or {}

    mybody = [(int(p[0]), int(p[1])) for p in me.get('body', [])]
    obody = [(int(p[0]), int(p[1])) for p in opp.get('body', [])]
    apples = set((int(a[0]), int(a[1])) for a in state.get('apples', []))

    if not mybody:
        return 'UP'

    my_head = mybody[0]
    my_tail = mybody[-1]
    my_set = set(mybody)
    op_set = set(obody)
    op_head = obody[0] if obody else None
    op_tail = obody[-1] if obody else None

    my_score = int(me.get('score', 0))
    op_score = int(opp.get('score', 0))
    turn = int(state.get('turn', 0))
    max_turns = int(state.get('max_turns', 100))

    # If no apple is adjacent to the opponent's head, its tail is guaranteed
    # to vacate on its next move (it cannot eat without an adjacent apple).
    opp_can_eat_next = False
    if op_head:
        for dx, dy, _ in DIRS:
            if (op_head[0] + dx, op_head[1] + dy) in apples:
                opp_can_eat_next = True
                break
    op_tail_guaranteed_free = (op_tail is not None and not opp_can_eat_next)

    # Cells the opponent could move to next turn from its current head.
    opp_next = set()
    if op_head:
        for dx, dy, _ in DIRS:
            nx, ny = op_head[0] + dx, op_head[1] + dy
            if not _in_bounds(nx, ny, W, H):
                continue
            c = (nx, ny)
            # Opponent cannot enter its own body (unless its tail vacates).
            if c in op_set and not (c == op_tail and op_tail_guaranteed_free):
                continue
            # Opponent entering our body is suicidal for it, not a threat.
            # But our tail may vacate, so allow that as a possible collision.
            if c in my_set and c != my_tail:
                continue
            opp_next.add(c)

    # Distance from the opponent's current head to apples, roughly.
    op_adist = {}
    if op_head and apples:
        blocked_op = set(mybody) | set(obody)
        if op_tail_guaranteed_free:
            blocked_op.discard(op_tail)
        op_adist = _dist_map(op_head, blocked_op, apples, W, H)

    best_name = None
    best_val = -1e18

    for dx, dy, name in DIRS:
        nx, ny = my_head[0] + dx, my_head[1] + dy
        if not _in_bounds(nx, ny, W, H):
            continue

        cell = (nx, ny)
        eat = cell in apples

        # Our own tail may be entered only when it vacates.
        enter_own_tail = (cell == my_tail and len(mybody) > 1 and not eat)
        if cell in my_set and not enter_own_tail:
            continue

        # Never intentionally move into the opponent's body except its tail
        # when we are certain that the tail vacates.
        enter_op_tail = False
        if cell in op_set:
            if cell == op_tail and op_tail_guaranteed_free:
                enter_op_tail = True
            else:
                continue

        if eat:
            new_body = [cell] + mybody
        else:
            new_body = [cell] + mybody[:-1]
        new_tail = new_body[-1]

        # Occupancy after our move.
        occ = set(new_body) | op_set
        if op_tail_guaranteed_free and op_tail not in new_body:
            occ.discard(op_tail)
        if enter_op_tail and op_tail in occ and op_tail not in new_body:
            occ.discard(op_tail)

        # Space available after the move.
        space_set = _reachable(cell, occ, W, H)
        space = len(space_set)

        # Can we still reach our own new tail?  This indicates a survivable cycle.
        occ_no_tail = set(occ)
        occ_no_tail.discard(new_tail)
        tail_reach = new_tail in _reachable(cell, occ_no_tail, W, H)

        # Distances to apples.
        adists = _dist_map(cell, occ, apples, W, H)
        if adists:
            d1 = min(adists.values())
            nearest = min(adists, key=adists.get)
        else:
            d1 = 30
            nearest = None

        v = 0.0

        # Apple pursuit.
        v -= d1 * 9.0
        if eat:
            v += 55.0

        # Compete for the nearest apple.
        if nearest is not None and not eat:
            do = op_adist.get(nearest, 30)
            if d1 < do:
                v += 7.0
            elif d1 > do:
                v -= 4.0

        # Space / trap avoidance.
        v += min(space, 60) * 2.5
        need = len(new_body)
        if space < need:
            v -= 5000.0
        elif space < need + 3:
            v -= (need + 3 - space) * 250.0
        elif space < need + 6:
            v -= 30.0

        if tail_reach:
            v += 14.0
        else:
            v -= 35.0

        # Avoid cells the opponent could simultaneously enter (head-on death).
        if cell in opp_next:
            # When significantly ahead, avoiding a draw is even more important.
            if my_score > op_score + 1:
                v -= 2500.0
            else:
                v -= 1200.0

        # Mild caution around a larger opponent's head.
        if op_head:
            md = abs(nx - op_head[0]) + abs(ny - op_head[1])
            if md == 1 and len(new_body) <= len(obody):
                v -= 30.0
            elif md == 2 and len(new_body) < len(obody):
                v -= 12.0

        # Entering the opponent's tail is still slightly risky.
        if enter_op_tail:
            v -= 8.0

        # If we are ahead late in the game, prefer safety and stalling.
        if turn > max_turns * 0.6 and my_score > op_score:
            v += min(space, 60) * 1.0
            v -= d1 * 2.0

        # Continue forward slightly more often to reduce oscillation.
        mh = state.get('move_history') or []
        if mh and mh[-1].get('you') == name:
            v += 1.0

        if v > best_val:
            best_val = v
            best_name = name

    if best_name is not None:
        return best_name

    # Emergency fallback: choose any geometrically legal move.
    for dx, dy, name in DIRS:
        nx, ny = my_head[0] + dx, my_head[1] + dy
        if _in_bounds(nx, ny, W, H):
            c = (nx, ny)
            if c not in my_set or (c == my_tail and len(mybody) > 1):
                return name
    return 'UP'


def move(state: dict, ctx) -> str:
    try:
        mv = _move(state)
        if mv in ('UP', 'DOWN', 'LEFT', 'RIGHT'):
            return mv
    except Exception:
        pass

    try:
        W = int(state['width'])
        H = int(state['height'])
        hx, hy = state['you']['body'][0]
        for dx, dy, name in DIRS:
            nx, ny = hx + dx, hy + dy
            if 0 <= nx < W and 0 <= ny < H:
                return name
    except Exception:
        pass
    return 'UP'
