import time

DIRS = (("UP", (0, 1)), ("DOWN", (0, -1)), ("LEFT", (-1, 0)), ("RIGHT", (1, 0)))
DX = {n: d for n, d in DIRS}

_ECACHE = {}
_TURN = 0
_MAXT = 100


class _TO(Exception):
    pass


def move(state, ctx):
    try:
        return _decide(state)
    except Exception:
        return _fallback(state)


def _inb(p, W, H):
    return 0 <= p[0] < W and 0 <= p[1] < H


def _gen(body, other, apples, W, H):
    if not body:
        return []
    hx, hy = body[0]
    own = set(body)
    oth = set(other) if other else set()
    mytail = body[-1]
    otail = other[-1] if other else None
    res = []
    for name, (dx, dy) in DIRS:
        nx, ny = hx + dx, hy + dy
        if nx < 0 or nx >= W or ny < 0 or ny >= H:
            continue
        p = (nx, ny)
        if p in own and p != mytail:
            continue
        if p in oth and p != otail:
            continue
        res.append(name)
    return res


def _flood(sx, sy, blocked, W, H):
    N = W * H
    dist = [-1] * N
    for (bx, by) in blocked:
        if 0 <= bx < W and 0 <= by < H:
            dist[by * W + bx] = -2
    if sx < 0 or sx >= W or sy < 0 or sy >= H:
        return 0, dist
    si = sy * W + sx
    if dist[si] == -2:
        return 0, dist
    dist[si] = 0
    q = [si]
    qi = 0
    while qi < len(q):
        idx = q[qi]
        qi += 1
        d = dist[idx] + 1
        x = idx % W
        y = idx // W
        if x + 1 < W:
            n = idx + 1
            if dist[n] == -1:
                dist[n] = d
                q.append(n)
        if x - 1 >= 0:
            n = idx - 1
            if dist[n] == -1:
                dist[n] = d
                q.append(n)
        if y + 1 < H:
            n = idx + W
            if dist[n] == -1:
                dist[n] = d
                q.append(n)
        if y - 1 >= 0:
            n = idx - W
            if dist[n] == -1:
                dist[n] = d
                q.append(n)
    area = 0
    for d in dist:
        if d >= 0:
            area += 1
    return area, dist


def _apply(A, B, ma, mb, apples, sa, sb, W, H):
    hA = A[0]
    dx, dy = DX[ma]
    nA = (hA[0] + dx, hA[1] + dy)

    nB = None
    if B and mb is not None:
        hB = B[0]
        dx, dy = DX[mb]
        nB = (hB[0] + dx, hB[1] + dy)

    eatA = nA in apples
    eatB = (nB is not None) and (nB in apples)

    remA = (set(A) if eatA else set(A[:-1])) if A else set()
    remB = (set(B) if eatB else set(B[:-1])) if B else set()

    deadA = (not _inb(nA, W, H)) or (nA in remA) or (nA in remB)
    deadB = False
    if nB is not None:
        deadB = (not _inb(nB, W, H)) or (nB in remB) or (nB in remA)
    if nA is not None and nB is not None and nA == nB:
        deadA = True
        deadB = True

    nsa = sa + (1 if eatA else 0)
    nsb = sb + (1 if eatB else 0)

    if deadA or deadB:
        return deadA, deadB, A, B, apples, nsa, nsb

    newA = [nA] + (A if eatA else A[:-1])
    newB = [nB] + (B if eatB else B[:-1])

    naps = apples
    if eatA or eatB:
        naps = set(apples)
        if eatA:
            naps.discard(nA)
        if eatB:
            naps.discard(nB)
        naps = frozenset(naps)

    return False, False, newA, newB, naps, nsa, nsb


def _term(da, db, sa, sb):
    if da and db:
        return (sa - sb) * 100000.0
    if da:
        return -1e9 + (sa - sb) * 100.0
    if db:
        return 1e9 + (sa - sb) * 100.0
    return 0.0


def _eval(A, B, apples, sa, sb, W, H):
    if not B:
        return 5e8 + (sa - sb) * 1000.0
    if not A:
        return -5e8

    key = (tuple(A), tuple(B), apples, sa, sb)
    hit = _ECACHE.get(key)
    if hit is not None:
        return hit

    rem = _MAXT - _TURN
    lead = sa - sb
    la, lb = len(A), len(B)
    headA = A[0]
    headB = B[0]

    blockedA = set(A[1:-1]) | (set(B[:-1]) if B else set())
    areaA, distA = _flood(headA[0], headA[1], blockedA, W, H)

    blockedB = set(B[1:-1]) | set(A[:-1])
    areaB, distB = _flood(headB[0], headB[1], blockedB, W, H)

    # apple lead weighted more as turns run out
    v = lead * 2200.0
    if rem < 25 and lead != 0:
        v += lead * (25 - rem) * 130.0

    v += (la - lb) * 35.0

    # space control
    v += (areaA - areaB) * 14.0

    needA = max(la + 5, 20)
    if areaA < needA:
        v -= (needA - areaA) * 240.0
    if areaA - la < 3:
        v -= 7000.0
    if areaA < la + 2:
        v -= 6000.0
    if areaA < 12:
        v -= (12 - areaA) * 400.0

    # trapping the opponent is a win
    if areaB < lb + 2:
        v += 3500.0 + (lb + 2 - areaB) * 600.0
    if areaB < 10:
        v += (10 - areaB) * 300.0

    reachable = 0
    minda = 99
    for ap in apples:
        ia = ap[1] * W + ap[0]
        da = distA[ia]
        db = distB[ia]
        if da < 0:
            da = 99
        if db < 0:
            db = 99
        if da < 99:
            reachable += 1
            if da < minda:
                minda = da
            v += 700.0 / (da + 1.0)
        if db < 99:
            v -= 200.0 / (db + 1.0)
        if da < 99 and db < 99:
            if da < db:
                v += (db - da) * 120.0
            elif db < da:
                v -= (da - db) * 45.0

    if reachable == 0:
        v -= 3500.0
    else:
        v += reachable * 140.0

    if minda < 99:
        v -= minda * 18.0

    # keep tail accessible for maneuvering
    if la >= 3:
        ta = A[-1]
        if distA[ta[1] * W + ta[0]] >= 0:
            v += 80.0

    md = abs(headA[0] - headB[0]) + abs(headA[1] - headB[1])
    if md == 1:
        if lead > 0 or la > lb:
            v -= 200.0
        else:
            v -= 600.0
    elif md == 2:
        v -= 40.0

    _ECACHE[key] = v
    return v


def _order(moves, body, other, apples):
    oh = other[0] if other else None
    hx, hy = body[0]
    ranked = []
    for name in moves:
        dx, dy = DX[name]
        p = (hx + dx, hy + dy)
        eat = 0 if p in apples else 1
        if apples:
            ad = min(abs(p[0] - a[0]) + abs(p[1] - a[1]) for a in apples)
        else:
            ad = 99
        od = 99
        if oh is not None:
            od = abs(p[0] - oh[0]) + abs(p[1] - oh[1])
        ranked.append(((eat, ad, od), name))
    ranked.sort()
    return [n for _, n in ranked]


def _joint(A, B, apples, sa, sb, depth, alpha, beta, W, H, deadline):
    if time.monotonic() > deadline:
        raise _TO()

    movesA = _gen(A, B, apples, W, H)
    if not movesA:
        return -1e9 + (sa - sb)
    movesA = _order(movesA, A, B, apples)

    if B:
        movesB = _gen(B, A, apples, W, H)
        if not movesB:
            return 1e9 + (sa - sb)
        movesB = _order(movesB, B, A, apples)
    else:
        movesB = [None]

    best = -1e18
    for dA in movesA:
        worst = 1e18
        for dB in movesB:
            if time.monotonic() > deadline:
                raise _TO()
            da, db, nA, nB, naps, nsa, nsb = _apply(
                A, B, dA, dB, apples, sa, sb, W, H
            )
            if da or db:
                v = _term(da, db, nsa, nsb)
            elif depth <= 1:
                v = _eval(nA, nB, naps, nsa, nsb, W, H)
            else:
                v = _joint(
                    nA, nB, naps, nsa, nsb,
                    depth - 1, alpha, beta, W, H, deadline
                )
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


def _root(A, B, apples, sa, sb, depth, W, H, deadline, prev_best=None):
    movesA = _gen(A, B, apples, W, H)
    if not movesA:
        return None
    movesA = _order(movesA, A, B, apples)
    if prev_best in movesA:
        movesA = [prev_best] + [m for m in movesA if m != prev_best]

    if B:
        movesB = _gen(B, A, apples, W, H)
        if not movesB:
            return movesA[0]
        movesB = _order(movesB, B, A, apples)
    else:
        movesB = [None]

    best_move = movesA[0]
    best_val = -1e18
    alpha = -1e18

    for dA in movesA:
        worst = 1e18
        for dB in movesB:
            if time.monotonic() > deadline:
                raise _TO()
            da, db, nA, nB, naps, nsa, nsb = _apply(
                A, B, dA, dB, apples, sa, sb, W, H
            )
            if da or db:
                v = _term(da, db, nsa, nsb)
            elif depth <= 1:
                v = _eval(nA, nB, naps, nsa, nsb, W, H)
            else:
                v = _joint(
                    nA, nB, naps, nsa, nsb,
                    depth - 1, alpha, 1e18, W, H, deadline
                )
            if v < worst:
                worst = v
                if worst <= alpha:
                    break
        if worst > best_val:
            best_val = worst
            best_move = dA
            if best_val > alpha:
                alpha = best_val

    return best_move


def _decide(state):
    global _TURN, _MAXT
    W = int(state.get("width", 10))
    H = int(state.get("height", 10))
    me = state["you"]
    opp = state["opponent"]

    A = [(int(p[0]), int(p[1])) for p in (me.get("body") or [])]
    if not A:
        return "UP"

    B = []
    if opp.get("alive", True) and opp.get("body"):
        B = [(int(p[0]), int(p[1])) for p in opp["body"]]

    apples = frozenset((int(a[0]), int(a[1])) for a in (state.get("apples") or []))
    sa = int(me.get("score", 0))
    sb = int(opp.get("score", 0))
    _TURN = int(state.get("turn", 0))
    _MAXT = int(state.get("max_turns", 100))

    legal = _gen(A, B, apples, W, H)
    if not legal:
        return _fallback(state)
    if len(legal) == 1:
        return legal[0]

    _ECACHE.clear()
    deadline = time.monotonic() + 1.7
    best = legal[0]

    for depth in range(1, 9):
        if time.monotonic() > deadline:
            break
        try:
            m = _root(A, B, apples, sa, sb, depth, W, H, deadline, best)
        except _TO:
            break
        except Exception:
            break
        if m is None:
            break
        best = m
        if time.monotonic() > deadline:
            break

    if best not in DX:
        best = legal[0]
    return best


def _fallback(state):
    try:
        W = int(state.get("width", 10))
        H = int(state.get("height", 10))
        A = [(int(p[0]), int(p[1])) for p in (state["you"].get("body") or [])]
        if not A:
            return "UP"
        B = []
        opp = state.get("opponent") or {}
        if opp.get("alive", True) and opp.get("body"):
            B = [(int(p[0]), int(p[1])) for p in opp["body"]]
        apples = frozenset((int(a[0]), int(a[1])) for a in (state.get("apples") or []))
        legal = _gen(A, B, apples, W, H)
        if legal:
            # pick the safest legal move by flood area
            bestm = legal[0]
            besta = -1
            for name in legal:
                dx, dy = DX[name]
                p = (A[0][0] + dx, A[0][1] + dy)
                blk = set(A[1:]) | set(B)
                ar, _ = _flood(p[0], p[1], blk, W, H)
                if ar > besta:
                    besta = ar
                    bestm = name
            return bestm
        hx, hy = A[0]
        for name, (dx, dy) in DIRS:
            if 0 <= hx + dx < W and 0 <= hy + dy < H:
                return name
    except Exception:
        pass
    return "UP"
