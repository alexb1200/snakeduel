import time

DX = {"UP": (0, 1), "DOWN": (0, -1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
DIRS = list(DX.items())

EVAL_CACHE = {}
URGENCY = 0.0


class Timeout(Exception):
    pass


def move(state, ctx):
    try:
        return _move(state)
    except Exception:
        try:
            hx, hy = state["you"]["body"][0]
            W, H = state["width"], state["height"]
            body = set(tuple(p) for p in state["you"]["body"])
            tail = tuple(state["you"]["body"][-1])
            for d, (dx, dy) in DIRS:
                nx, ny = hx + dx, hy + dy
                if 0 <= nx < W and 0 <= ny < H:
                    if (nx, ny) in body and (nx, ny) != tail:
                        continue
                    return d
            for d, (dx, dy) in DIRS:
                nx, ny = hx + dx, hy + dy
                if 0 <= nx < W and 0 <= ny < H:
                    return d
        except Exception:
            pass
        return "UP"


def _in_bounds(p, W, H):
    return 0 <= p[0] < W and 0 <= p[1] < H


def _bfs(start, blocked, W, H):
    N = W * H
    sx, sy = start
    start_idx = sy * W + sx
    dist = [-1] * N
    if not (0 <= start_idx < N):
        return 0, dist
    dist[start_idx] = 0
    q = [start_idx]
    qi = 0
    blocked_arr = [False] * N
    for (bx, by) in blocked:
        if 0 <= bx < W and 0 <= by < H:
            blocked_arr[by * W + bx] = True
    while qi < len(q):
        idx = q[qi]
        qi += 1
        d = dist[idx] + 1
        x = idx % W
        y = idx // W
        if y + 1 < H:
            n = idx + W
            if dist[n] == -1 and not blocked_arr[n]:
                dist[n] = d
                q.append(n)
        if y - 1 >= 0:
            n = idx - W
            if dist[n] == -1 and not blocked_arr[n]:
                dist[n] = d
                q.append(n)
        if x + 1 < W:
            n = idx + 1
            if dist[n] == -1 and not blocked_arr[n]:
                dist[n] = d
                q.append(n)
        if x - 1 >= 0:
            n = idx - 1
            if dist[n] == -1 and not blocked_arr[n]:
                dist[n] = d
                q.append(n)
    area = 0
    for v in dist:
        if v != -1:
            area += 1
    return area, dist


def _gen_moves(body, opp_body, apples, W, H):
    if not body:
        return []
    head = body[0]
    tail = body[-1]
    own = set(body)
    opp = set(opp_body) if opp_body else set()
    opp_tail = opp_body[-1] if opp_body else None

    res = []
    for d, (dx, dy) in DIRS:
        nh = (head[0] + dx, head[1] + dy)
        if not _in_bounds(nh, W, H):
            continue
        if nh in own:
            if nh != tail:
                continue
        if nh in opp:
            if opp_tail is None or nh != opp_tail:
                continue
        res.append((d, nh))
    return res


def _apply_joint(bodyA, bodyB, moveA, moveB, apples, sa, sb, W, H):
    headA = bodyA[0]
    headB = bodyB[0]

    newA = None
    if moveA is not None:
        dx, dy = DX[moveA]
        newA = (headA[0] + dx, headA[1] + dy)

    newB = None
    if moveB is not None:
        dx, dy = DX[moveB]
        newB = (headB[0] + dx, headB[1] + dy)

    eatA = newA is not None and newA in apples
    eatB = newB is not None and newB in apples

    remA = set(bodyA) if eatA else set(bodyA[:-1])
    remB = set(bodyB) if eatB else set(bodyB[:-1])

    deadA = False
    deadB = False

    if newA is None or not _in_bounds(newA, W, H):
        deadA = True
    else:
        if newA in remA or newA in remB:
            deadA = True

    if newB is None or not _in_bounds(newB, W, H):
        deadB = True
    else:
        if newB in remB or newB in remA:
            deadB = True

    if newA is not None and newB is not None and newA == newB:
        deadA = True
        deadB = True

    nsA = sa + (1 if (eatA and not deadA) else 0)
    nsB = sb + (1 if (eatB and not deadB) else 0)

    if deadA or deadB:
        return deadA, deadB, bodyA, bodyB, apples, nsA, nsB

    new_bodyA = [newA] + (bodyA if eatA else bodyA[:-1])
    new_bodyB = [newB] + (bodyB if eatB else bodyB[:-1])

    new_apples = apples
    if eatA or eatB:
        new_apples = set(apples)
        if eatA:
            new_apples.discard(newA)
        if eatB:
            new_apples.discard(newB)

    return False, False, new_bodyA, new_bodyB, new_apples, nsA, nsB


def _evaluate(bodyA, bodyB, apples, sa, sb, W, H):
    if not bodyA and not bodyB:
        return (sa - sb) * 10000.0
    if not bodyA:
        return -1e9
    if not bodyB:
        return 1e9

    headA = bodyA[0]
    headB = bodyB[0]
    u = URGENCY

    val = (sa - sb) * 1000.0
    val += (len(bodyA) - len(bodyB)) * 28.0 * (1.0 - 0.5 * u)

    blockedA = set(bodyA[1:]) | set(bodyB)
    blockedB = set(bodyB[1:]) | set(bodyA)
    areaA, distA = _bfs(headA, blockedA, W, H)
    areaB, distB = _bfs(headB, blockedB, W, H)

    val += (areaA * 6.0 - areaB * 5.0) * (1.0 - 0.8 * u)

    if areaA <= len(bodyA) + 1:
        val -= (len(bodyA) + 2 - areaA) * 90.0 * (1.0 - 0.7 * u)
    if areaB <= len(bodyB) + 1:
        val += (len(bodyB) + 2 - areaB) * 25.0 * (1.0 - 0.7 * u)

    apple_prox = 130.0 + 400.0 * u
    for a in apples:
        idx = a[1] * W + a[0]
        da = distA[idx]
        db = distB[idx]
        if da == -1:
            da = None
        if db == -1:
            db = None

        if da is not None and (db is None or da < db):
            val += apple_prox / (da + 1.0)
            if db is not None:
                val += 45.0 / (da + 1.0)
        elif db is not None and (da is None or db < da):
            val -= (100.0 + 300.0 * u) / (db + 1.0)
        elif da is not None and db is not None:
            val -= 18.0 * (1.0 - 0.5 * u)

    md = abs(headA[0] - headB[0]) + abs(headA[1] - headB[1])
    if md <= 3:
        danger = (4 - md)
        base = 110.0 if len(bodyB) >= len(bodyA) else 55.0
        val -= danger * base * (1.0 - 0.7 * u)

    val -= 0.4 * (abs(headA[0] - (W - 1) / 2.0) + abs(headA[1] - (H - 1) / 2.0)) * (1.0 - u)
    return val


def _eval_cached(bodyA, bodyB, apples, sa, sb, W, H):
    key = (tuple(bodyA), tuple(bodyB), frozenset(apples), sa, sb)
    cached = EVAL_CACHE.get(key)
    if cached is not None:
        return cached
    v = _evaluate(bodyA, bodyB, apples, sa, sb, W, H)
    EVAL_CACHE[key] = v
    return v


def _terminal_value(deadA, deadB, sa, sb):
    if deadA and deadB:
        return (sa - sb) * 10000.0
    if deadA:
        return -1e9
    if deadB:
        return 1e9
    return None


def _order_moves(moves, body, opp_body, apples, is_max, W, H):
    if not body:
        return moves
    head = body[0]
    opp_head = opp_body[0] if opp_body else None

    def key(item):
        d, nh = item
        eat = 1 if nh in apples else 0
        if apples:
            min_app = min(abs(nh[0] - a[0]) + abs(nh[1] - a[1]) for a in apples)
        else:
            min_app = 0
        if opp_head is not None:
            oppd = abs(nh[0] - opp_head[0]) + abs(nh[1] - opp_head[1])
        else:
            oppd = 0
        if is_max:
            return (-eat, min_app, oppd)
        else:
            return (-eat, oppd, min_app)

    moves.sort(key=key)
    return moves


def _search(bodyA, bodyB, apples, sa, sb, depth, alpha, beta, W, H, deadline):
    if time.monotonic() > deadline:
        raise Timeout()

    movesA = _gen_moves(bodyA, bodyB, apples, W, H)
    if not movesA:
        return -1e9
    movesA = _order_moves(movesA, bodyA, bodyB, apples, True, W, H)

    movesB = _gen_moves(bodyB, bodyA, apples, W, H)
    if not movesB:
        movesB = [(None, None)]
    else:
        movesB = _order_moves(movesB, bodyB, bodyA, apples, False, W, H)

    best = -1e18
    for dA, _ in movesA:
        worst = 1e18
        for dB, _ in movesB:
            if time.monotonic() > deadline:
                raise Timeout()
            deadA, deadB, nbA, nbB, napp, nsa, nsb = _apply_joint(
                bodyA, bodyB, dA, dB, apples, sa, sb, W, H
            )
            tv = _terminal_value(deadA, deadB, nsa, nsb)
            if tv is not None:
                v = tv
            elif depth <= 1:
                v = _eval_cached(nbA, nbB, napp, nsa, nsb, W, H)
            else:
                v = _search(nbA, nbB, napp, nsa, nsb, depth - 1, alpha, beta, W, H, deadline)
            if v < worst:
                worst = v
            if worst <= alpha:
                break
        if worst > best:
            best = worst
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
    return best


def _root_search(bodyA, bodyB, apples, sa, sb, depth, W, H, deadline, first_move=None):
    if time.monotonic() > deadline:
        raise Timeout()

    movesA = _gen_moves(bodyA, bodyB, apples, W, H)
    if not movesA:
        return None, None
    movesA = _order_moves(movesA, bodyA, bodyB, apples, True, W, H)

    if first_move is not None:
        for i, (d, nh) in enumerate(movesA):
            if d == first_move:
                movesA.insert(0, movesA.pop(i))
                break

    movesB = _gen_moves(bodyB, bodyA, apples, W, H)
    if not movesB:
        movesB = [(None, None)]
    else:
        movesB = _order_moves(movesB, bodyB, bodyA, apples, False, W, H)

    best_move = movesA[0][0]
    best_val = -1e18
    alpha = -1e18

    for dA, _ in movesA:
        worst = 1e18
        for dB, _ in movesB:
            if time.monotonic() > deadline:
                raise Timeout()
            deadA, deadB, nbA, nbB, napp, nsa, nsb = _apply_joint(
                bodyA, bodyB, dA, dB, apples, sa, sb, W, H
            )
            tv = _terminal_value(deadA, deadB, nsa, nsb)
            if tv is not None:
                v = tv
            elif depth <= 1:
                v = _eval_cached(nbA, nbB, napp, nsa, nsb, W, H)
            else:
                v = _search(nbA, nbB, napp, nsa, nsb, depth - 1, alpha, 1e18, W, H, deadline)
            if v < worst:
                worst = v
            if worst <= alpha:
                break
        if worst > best_val:
            best_val = worst
            best_move = dA
            if best_val > alpha:
                alpha = best_val
    return best_move, best_val


def _move(state):
    global URGENCY, EVAL_CACHE

    W = state["width"]
    H = state["height"]

    mybody = [tuple(p) for p in state["you"]["body"] if p is not None]
    if not mybody:
        return "UP"

    opp = state["opponent"]
    obody = []
    if opp.get("alive", True) and opp.get("body"):
        obody = [tuple(p) for p in opp["body"] if p is not None]

    apples = set()
    try:
        apples = set((int(x), int(y)) for x, y in state["apples"])
    except Exception:
        apples = set(map(tuple, state["apples"]))

    sa = int(state["you"].get("score", 0))
    sb = int(opp.get("score", 0))

    turn = int(state.get("turn", 0))
    max_turns = int(state.get("max_turns", 100))
    turns_left = max(0, max_turns - turn)
    if turns_left <= 15:
        URGENCY = (15.0 - turns_left) / 15.0
    else:
        URGENCY = 0.0

    EVAL_CACHE = {}

    legal = _gen_moves(mybody, obody, apples, W, H)
    if not legal:
        # no legal move by our model; try anything in-bounds non-fatal
        head = mybody[0]
        for d, (dx, dy) in DIRS:
            if _in_bounds((head[0] + dx, head[1] + dy), W, H):
                return d
        return "UP"
    if len(legal) == 1:
        return legal[0][0]

    start = time.monotonic()
    deadline = start + 1.50

    best_move = None
    first_move = legal[0][0]

    for depth in range(1, 6):
        if time.monotonic() > deadline:
            break
        try:
            m, _ = _root_search(
                mybody, obody, apples, sa, sb, depth, W, H, deadline, first_move
            )
            if m is not None:
                best_move = m
                first_move = m
        except Timeout:
            break
        except Exception:
            break

    if best_move is not None:
        return best_move

    return legal[0][0]
