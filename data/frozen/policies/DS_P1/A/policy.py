import time

DIRS = (("UP", (0, 1)), ("DOWN", (0, -1)), ("LEFT", (-1, 0)), ("RIGHT", (1, 0)))
DX = {n: d for n, d in DIRS}

_URG = 0.0
_CACHE = {}


class _TO(Exception):
    pass


def move(state, ctx):
    try:
        return _decide(state)
    except Exception:
        return _fallback(state)


# ---------------------------------------------------------------- helpers

def _inb(p, W, H):
    return 0 <= p[0] < W and 0 <= p[1] < H


def _gen(body, other, apples, W, H):
    """Legal direction names for `body` against `other` (structural legality)."""
    if not body:
        return []
    hx, hy = body[0]
    own = set(body)
    oth = set(other) if other else set()
    otail = other[-1] if other else None
    mytail = body[-1]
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
    if sx < 0 or sx >= W or sy < 0 or sy >= H:
        return 0, dist
    free = [True] * N
    for (bx, by) in blocked:
        if 0 <= bx < W and 0 <= by < H:
            free[by * W + bx] = False
    si = sy * W + sx
    free[si] = True
    dist[si] = 0
    q = [si]
    qi = 0
    while qi < len(q):
        idx = q[qi]
        qi += 1
        x = idx % W
        y = idx // W
        nd = dist[idx] + 1
        if x + 1 < W:
            n = idx + 1
            if dist[n] < 0 and free[n]:
                dist[n] = nd
                q.append(n)
        if x - 1 >= 0:
            n = idx - 1
            if dist[n] < 0 and free[n]:
                dist[n] = nd
                q.append(n)
        if y + 1 < H:
            n = idx + W
            if dist[n] < 0 and free[n]:
                dist[n] = nd
                q.append(n)
        if y - 1 >= 0:
            n = idx - W
            if dist[n] < 0 and free[n]:
                dist[n] = nd
                q.append(n)
    area = 0
    for d in dist:
        if d >= 0:
            area += 1
    return area, dist


def _apply(A, B, ma, mb, apples, sa, sb, W, H):
    hA = A[0]
    if ma is not None:
        dx, dy = DX[ma]
        nA = (hA[0] + dx, hA[1] + dy)
    else:
        nA = None

    nB = None
    if B and mb is not None:
        hB = B[0]
        dx, dy = DX[mb]
        nB = (hB[0] + dx, hB[1] + dy)

    eatA = nA is not None and nA in apples
    eatB = nB is not None and nB in apples

    remA = (set(A) if eatA else set(A[:-1])) if A else set()
    remB = (set(B) if eatB else set(B[:-1])) if B else set()

    deadA = (nA is None) or (not _inb(nA, W, H)) or (nA in remA) or (nA in remB)
    deadB = (nB is None) or (not _inb(nB, W, H)) or (nB in remB) or (nB in remA)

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
        return (sa - sb) * 10000.0
    if da:
        return -1e9
    if db:
        return 1e9
    return 0.0


def _eval(A, B, apples, sa, sb, W, H):
    key = (tuple(A), tuple(B), apples, sa, sb)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached

    if not B:
        return 1e9
    if not A:
        return -1e9

    headA = A[0]
    headB = B[0]
    u = _URG
    lead = sa - sb
    dl = len(A) - len(B)

    blockedA = set(A[1:]) | set(B)
    areaA, distA = _flood(headA[0], headA[1], blockedA, W, H)
    blockedB = set(B[1:]) | set(A)
    areaB, distB = _flood(headB[0], headB[1], blockedB, W, H)

    v = lead * 1500.0
    v += dl * 25.0
    v += (areaA - areaB) * 5.0

    needA = len(A) + 2
    needB = len(B) + 2
    if areaA < needA:
        v -= (needA - areaA) * 55.0
    if areaB < needB:
        v += (needB - areaB) * 25.0

    aw = 240.0 + 800.0 * u
    for ap in apples:
        idx = ap[1] * W + ap[0]
        da = distA[idx]
        db = distB[idx]
        if da < 0:
            da = 999
        if db < 0:
            db = 999
        if da <= db:
            v += aw / (da + 1.5)
            if da < db:
                v += 50.0 / (da + 1.5)
        else:
            v -= (aw * 0.85) / (db + 1.5)

    md = abs(headA[0] - headB[0]) + abs(headA[1] - headB[1])
    if md <= 3:
        base = 180.0 if dl <= 0 else 70.0
        v -= (4 - md) * base * (1.0 - 0.5 * u)

    v -= 0.5 * (abs(headA[0] - (W - 1) / 2.0) + abs(headA[1] - (H - 1) / 2.0))

    _CACHE[key] = v
    return v


def _order(moves, body, other, apples, W, H):
    oh = other[0] if other else None
    ranked = []
    for name, (dx, dy) in ((n, DX[n]) for n in moves):
        p = (body[0][0] + dx, body[0][1] + dy)
        eat = 0 if p in apples else 1
        if apples:
            ad = min(abs(p[0] - a[0]) + abs(p[1] - a[1]) for a in apples)
        else:
            ad = 99
        if oh is not None:
            od = abs(p[0] - oh[0]) + abs(p[1] - oh[1])
        else:
            od = 99
        ranked.append(((eat, ad, od), name))
    ranked.sort()
    return [n for _, n in ranked]


def _search(A, B, apples, sa, sb, depth, alpha, beta, W, H, deadline):
    if time.monotonic() > deadline:
        raise _TO()

    movesA = _gen(A, B, apples, W, H)
    if not movesA:
        return -1e9
    movesA = _order(movesA, A, B, apples, W, H)

    movesB = _gen(B, A, apples, W, H) if B else []
    if movesB:
        movesB = _order(movesB, B, A, apples, W, H)
    else:
        movesB = [None]

    best = -1e18
    for dA in movesA:
        worst = 1e18
        for dB in movesB:
            da, db, nA, nB, naps, nsa, nsb = _apply(
                A, B, dA, dB, apples, sa, sb, W, H
            )
            if da or db:
                v = _term(da, db, nsa, nsb)
            elif depth <= 1:
                v = _eval(nA, nB, naps, nsa, nsb, W, H)
            else:
                v = _search(nA, nB, naps, nsa, nsb, depth - 1, alpha, beta, W, H, deadline)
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


def _root(A, B, apples, sa, sb, depth, W, H, deadline):
    if time.monotonic() > deadline:
        raise _TO()

    movesA = _gen(A, B, apples, W, H)
    if not movesA:
        return None
    movesA = _order(movesA, A, B, apples, W, H)

    movesB = _gen(B, A, apples, W, H) if B else []
    if movesB:
        movesB = _order(movesB, B, A, apples, W, H)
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
                v = _search(nA, nB, naps, nsa, nsb, depth - 1, alpha, 1e18, W, H, deadline)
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


# ---------------------------------------------------------------- decision

def _decide(state):
    global _URG, _CACHE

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
    turn = int(state.get("turn", 0))
    max_turns = int(state.get("max_turns", 100))
    left = max_turns - turn

    if left <= 8:
        _URG = 1.0
    elif left >= 30:
        _URG = 0.0
    else:
        _URG = (30 - left) / 22.0

    _CACHE = {}

    legal = _gen(A, B, apples, W, H)
    if not legal:
        return _fallback(state)
    if len(legal) == 1:
        return legal[0][0]

    deadline = time.monotonic() + 1.50
    best = legal[0]

    for depth in range(1, 7):
        if time.monotonic() > deadline:
            break
        try:
            m = _root(A, B, apples, sa, sb, depth, W, H, deadline)
        except _TO:
            break
        except Exception:
            break
        if m is None:
            break
        best = m
        if time.monotonic() > deadline:
            break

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
            return legal[0]
        hx, hy = A[0]
        for name, (dx, dy) in DIRS:
            if 0 <= hx + dx < W and 0 <= hy + dy < H:
                return name
    except Exception:
        pass
    return "UP"
