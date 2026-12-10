import time
from collections import deque

DIRS = [("UP", (0, 1)), ("DOWN", (0, -1)), ("LEFT", (-1, 0)), ("RIGHT", (1, 0))]
WIN = 1_000_000


class SearchTimeout(Exception):
    pass


def _inb(c, W, H):
    return 0 <= c[0] < W and 0 <= c[1] < H


def _flood_area(start, blocked, W, H):
    if start in blocked or not _inb(start, W, H):
        return 0
    seen = {start}
    stack = [start]
    cnt = 1
    while stack:
        x, y = stack.pop()
        for _, (dx, dy) in DIRS:
            nb = (x + dx, y + dy)
            if _inb(nb, W, H) and nb not in seen and nb not in blocked:
                seen.add(nb)
                stack.append(nb)
                cnt += 1
    return cnt


def _bfs_dist(start, blocked, targets, W, H):
    if not targets:
        return 0
    if start in targets:
        return 0
    q = deque([(start, 0)])
    seen = {start}
    while q:
        (x, y), d = q.popleft()
        for _, (dx, dy) in DIRS:
            nb = (x + dx, y + dy)
            if not _inb(nb, W, H) or nb in seen or nb in blocked:
                continue
            if nb in targets:
                return d + 1
            seen.add(nb)
            q.append((nb, d + 1))
    return 50


def _gen_moves(body, other, apples, W, H):
    if not body:
        return []
    head = body[0]
    tail = body[-1]
    my_set = set(body)
    other_perm = set(other[:-1]) if other else set()
    moves = []
    for name, (dx, dy) in DIRS:
        dest = (head[0] + dx, head[1] + dy)
        if not _inb(dest, W, H):
            continue
        eat = dest in apples
        if dest in my_set:
            if dest == tail and not eat:
                pass
            else:
                continue
        if dest in other_perm:
            continue
        moves.append((name, dest, eat))
    return moves


def _apply_joint(mybody, obody, om, pm, apples, my_score, opp_score):
    my_dest, my_eat = om[1], om[2]
    opp_dest, opp_eat = pm[1], pm[2]

    my_new = [my_dest] + (list(mybody) if my_eat else list(mybody[:-1]))
    opp_new = [opp_dest] + (list(obody) if opp_eat else list(obody[:-1]))

    my_dead = False
    opp_dead = False

    if my_dest in my_new[1:]:
        my_dead = True
    if opp_dest in opp_new[1:]:
        opp_dead = True

    if my_dest in opp_new:
        my_dead = True
    if opp_dest in my_new:
        opp_dead = True

    if my_dest == opp_dest:
        my_dead = True
        opp_dead = True

    new_apples = set(apples)
    if my_eat:
        new_apples.discard(my_dest)
    if opp_eat:
        new_apples.discard(opp_dest)

    ms = my_score + (1 if my_eat else 0)
    os = opp_score + (1 if opp_eat else 0)

    return (
        my_new if not my_dead else None,
        opp_new if not opp_dead else None,
        new_apples,
        ms,
        os,
        my_dead,
        opp_dead,
    )


def _terminal_value(ms, os, my_dead, opp_dead, turn, max_turns, target):
    if my_dead or opp_dead:
        if my_dead and opp_dead:
            if ms > os:
                return WIN + (ms - os) * 10
            if ms < os:
                return -WIN + (ms - os) * 10
            return 0
        if my_dead:
            return -WIN
        return WIN

    if ms >= target:
        return WIN + (ms - os) * 10
    if os >= target:
        return -WIN + (ms - os) * 10
    if turn >= max_turns:
        if ms > os:
            return WIN
        if ms < os:
            return -WIN
        return 0
    return None


def _evaluate(ms, os, mybody, obody, apples, W, H):
    if not mybody:
        return -WIN
    if not obody:
        return WIN

    my_head = mybody[0]
    opp_head = obody[0]

    my_block = set(mybody[1:]) | set(obody)
    opp_block = set(obody[1:]) | set(mybody)

    area_my = _flood_area(my_head, my_block, W, H)
    area_opp = _flood_area(opp_head, opp_block, W, H)

    d_my = _bfs_dist(my_head, my_block, apples, W, H)
    d_opp = _bfs_dist(opp_head, opp_block, apples, W, H)

    diff = ms - os
    len_diff = len(mybody) - len(obody)

    val = diff * 1000.0 + len_diff * 15.0
    val += (area_my - area_opp) * 3.0
    val += (d_opp - d_my) * 25.0

    mob_my = len(_gen_moves(mybody, obody, apples, W, H))
    mob_opp = len(_gen_moves(obody, mybody, apples, W, H))
    val += (mob_my - mob_opp) * 9.0

    if d_my >= 50:
        val -= 150.0
    if d_opp >= 50:
        val += 80.0

    need = len(mybody) + 2
    if area_my < need:
        val -= (need - area_my) * 60.0

    opp_need = len(obody) + 2
    if area_opp < opp_need:
        val += (opp_need - area_opp) * 40.0

    hd = abs(my_head[0] - opp_head[0]) + abs(my_head[1] - opp_head[1])

    if diff > 0:
        # Ahead: proximity threatens mutual death (a win) and gains space.
        if hd <= 1:
            val += 180.0
        elif hd == 2:
            val += 50.0
    else:
        # Not ahead: strongly avoid adjacency / being forced into collision.
        if hd <= 1:
            val -= 240.0
            if len(mybody) < len(obody):
                val -= 100.0
        elif hd == 2:
            if len(mybody) <= len(obody):
                val -= 60.0

    return val


def _order_our(moves, opp_head, apples):
    def key(m):
        dest = m[1]
        eat = 1 if m[2] else 0
        d = abs(dest[0] - opp_head[0]) + abs(dest[1] - opp_head[1]) if opp_head else 0
        ad = min(abs(dest[0] - a[0]) + abs(dest[1] - a[1]) for a in apples) if apples else 0
        return (eat, d, -ad)

    moves.sort(key=key, reverse=True)


def _order_opp(moves, my_head):
    def key(m):
        dest = m[1]
        eat = 1 if m[2] else 0
        d = abs(dest[0] - my_head[0]) + abs(dest[1] - my_head[1])
        return (eat, -d)

    moves.sort(key=key, reverse=True)


def _max_node(mybody, obody, apples, ms, os, depth, alpha, beta,
              turn, W, H, max_turns, target, deadline):
    if time.perf_counter() > deadline:
        raise SearchTimeout

    if depth <= 0:
        return _evaluate(ms, os, mybody, obody, apples, W, H)

    our_moves = _gen_moves(mybody, obody, apples, W, H)
    if not our_moves:
        return -WIN

    opp_moves = _gen_moves(obody, mybody, apples, W, H) if obody else []

    _order_our(our_moves, obody[0] if obody else None, apples)
    if opp_moves:
        _order_opp(opp_moves, mybody[0])

    best = -float("inf")

    for om in our_moves:
        if time.perf_counter() > deadline:
            raise SearchTimeout

        if not opp_moves:
            my_dest, my_eat = om[1], om[2]
            new_apples = set(apples)
            if my_eat:
                new_apples.discard(my_dest)
            ms2 = ms + (1 if my_eat else 0)
            worst = _terminal_value(ms2, os, False, True, turn + 1, max_turns, target)
        else:
            worst = float("inf")
            for pm in opp_moves:
                my_new, opp_new, new_apples, ms2, os2, my_dead, opp_dead = _apply_joint(
                    mybody, obody, om, pm, apples, ms, os
                )

                if my_dead or opp_dead:
                    val = _terminal_value(ms2, os2, my_dead, opp_dead,
                                          turn + 1, max_turns, target)
                elif turn + 1 >= max_turns or ms2 >= target or os2 >= target:
                    val = _terminal_value(ms2, os2, False, False,
                                          turn + 1, max_turns, target)
                else:
                    val = _max_node(
                        my_new, opp_new, new_apples, ms2, os2,
                        depth - 1, alpha, beta,
                        turn + 1, W, H, max_turns, target, deadline
                    )

                if val < worst:
                    worst = val
                if worst <= alpha:
                    break

        if worst > best:
            best = worst
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break

    return best


def _root_search(mybody, obody, apples, ms, os, depth, turn,
                 W, H, max_turns, target, deadline):
    our_moves = _gen_moves(mybody, obody, apples, W, H)
    if not our_moves:
        return None, -WIN

    opp_moves = _gen_moves(obody, mybody, apples, W, H) if obody else []
    _order_our(our_moves, obody[0] if obody else None, apples)
    if opp_moves:
        _order_opp(opp_moves, mybody[0])

    best_move = our_moves[0][0]
    best_val = -float("inf")
    alpha = -float("inf")
    beta = float("inf")
    best_tie = None

    for om in our_moves:
        if time.perf_counter() > deadline:
            raise SearchTimeout

        if not opp_moves:
            my_dest, my_eat = om[1], om[2]
            new_apples = set(apples)
            if my_eat:
                new_apples.discard(my_dest)
            ms2 = ms + (1 if my_eat else 0)
            worst = _terminal_value(ms2, os, False, True, turn + 1, max_turns, target)
        else:
            worst = float("inf")
            for pm in opp_moves:
                my_new, opp_new, new_apples, ms2, os2, my_dead, opp_dead = _apply_joint(
                    mybody, obody, om, pm, apples, ms, os
                )

                if my_dead or opp_dead:
                    val = _terminal_value(ms2, os2, my_dead, opp_dead,
                                          turn + 1, max_turns, target)
                elif turn + 1 >= max_turns or ms2 >= target or os2 >= target:
                    val = _terminal_value(ms2, os2, False, False,
                                          turn + 1, max_turns, target)
                else:
                    val = _max_node(
                        my_new, opp_new, new_apples, ms2, os2,
                        depth - 1, alpha, beta,
                        turn + 1, W, H, max_turns, target, deadline
                    )

                if val < worst:
                    worst = val
                if worst <= alpha:
                    break

        if worst >= best_val:
            my_new = [om[1]] + (list(mybody) if om[2] else list(mybody[:-1]))
            blocked = set(my_new[1:]) | set(obody)
            area = _flood_area(om[1], blocked, W, H)
            d = _bfs_dist(om[1], blocked, set(apples), W, H) if apples else 0
            tie = (1 if om[2] else 0, area, -d)
            if worst > best_val or best_tie is None or tie > best_tie:
                best_val = worst
                best_move = om[0]
                best_tie = tie
        if best_val > alpha:
            alpha = best_val

    return best_move, best_val


def _safe_fallback(state):
    W = state.get("width", 10)
    H = state.get("height", 10)
    me = state.get("you", {})
    opp = state.get("opponent", {})
    body = [tuple(p) for p in me.get("body", [])]
    obody = [tuple(p) for p in opp.get("body", [])]
    apples = set(tuple(a) for a in state.get("apples", []))
    if not body:
        return "UP"

    moves = _gen_moves(body, obody, apples, W, H)
    if not moves:
        head = body[0]
        for name, (dx, dy) in DIRS:
            dest = (head[0] + dx, head[1] + dy)
            if _inb(dest, W, H):
                return name
        return "UP"

    ms = me.get("score", 0)
    os = opp.get("score", 0)

    best = None
    best_score = -float("inf")
    for name, dest, eat in moves:
        my_new = [dest] + (list(body) if eat else list(body[:-1]))
        blocked = set(my_new[1:]) | set(obody)
        area = _flood_area(dest, blocked, W, H)
        if eat:
            area += 8
        if obody:
            oh = obody[0]
            d = abs(dest[0] - oh[0]) + abs(dest[1] - oh[1])
            if ms > os:
                if d <= 1:
                    area += 20
            else:
                if d <= 1:
                    area -= 30
                elif d == 2:
                    area -= 10
        if area > best_score:
            best_score = area
            best = name
    return best or "UP"


def _is_legal(state, name):
    W = state.get("width", 10)
    H = state.get("height", 10)
    me = state.get("you", {})
    opp = state.get("opponent", {})
    body = [tuple(p) for p in me.get("body", [])]
    obody = [tuple(p) for p in opp.get("body", [])]
    apples = set(tuple(a) for a in state.get("apples", []))
    if not body:
        return False
    d = dict(DIRS)
    if name not in d:
        return False
    dx, dy = d[name]
    head = body[0]
    dest = (head[0] + dx, head[1] + dy)
    if not _inb(dest, W, H):
        return False
    eat = dest in apples
    my_set = set(body)
    if dest in my_set:
        if not (dest == body[-1] and not eat):
            return False
    opp_perm = set(obody[:-1]) if obody else set()
    if dest in opp_perm:
        return False
    return True


def move(state: dict, ctx) -> str:
    try:
        mv = _choose_move(state)
        if _is_legal(state, mv):
            return mv
    except Exception:
        pass
    try:
        fb = _safe_fallback(state)
        if _is_legal(state, fb):
            return fb
    except Exception:
        pass
    # last resort: any legal direction
    body = [tuple(p) for p in state.get("you", {}).get("body", [])]
    for name, _ in DIRS:
        try:
            if _is_legal(state, name):
                return name
        except Exception:
            continue
    return "UP"


def _choose_move(state):
    W = state.get("width", 10)
    H = state.get("height", 10)
    me = state.get("you", {})
    opp = state.get("opponent", {})

    mybody = [tuple(p) for p in me.get("body", [])]
    obody = [tuple(p) for p in opp.get("body", [])]
    if not mybody:
        return "UP"

    apples = set(tuple(a) for a in state.get("apples", []))
    ms = me.get("score", 0)
    os = opp.get("score", 0)
    turn = state.get("turn", 0)
    max_turns = state.get("max_turns", 100)
    target = state.get("apple_target", 50)

    deadline = time.perf_counter() + 1.68

    best_move = None
    MAX_DEPTH = 7

    for depth in range(1, MAX_DEPTH + 1):
        try:
            mv, _ = _root_search(
                mybody, obody, apples, ms, os, depth, turn,
                W, H, max_turns, target, deadline
            )
            if mv is not None:
                best_move = mv
        except SearchTimeout:
            break

        if time.perf_counter() > deadline:
            break

    if best_move is None:
        best_move = _safe_fallback(state)

    return best_move
