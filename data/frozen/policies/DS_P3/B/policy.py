import time

WIN = 1_000_000.0
DIRS = (("UP", 0, 1), ("DOWN", 0, -1), ("LEFT", -1, 0), ("RIGHT", 1, 0))


class SearchTimeout(Exception):
    pass


class _Board:
    __slots__ = ("W", "H", "N", "FULL", "notleft", "notright", "NB")

    def __init__(self, W, H):
        self.W = W
        self.H = H
        self.N = W * H
        FULL = (1 << (W * H)) - 1
        self.FULL = FULL
        col0 = 0
        colL = 0
        for y in range(H):
            col0 |= 1 << (y * W)
            colL |= 1 << (y * W + W - 1)
        self.notleft = FULL & ~col0
        self.notright = FULL & ~colL
        NB = [0] * (W * H)
        for y in range(H):
            for x in range(W):
                i = y * W + x
                m = 0
                if x > 0:
                    m |= 1 << (i - 1)
                if x < W - 1:
                    m |= 1 << (i + 1)
                if y > 0:
                    m |= 1 << (i - W)
                if y < H - 1:
                    m |= 1 << (i + W)
                NB[i] = m
        self.NB = NB

    def expand(self, f):
        return (((f & self.notleft) >> 1) | ((f & self.notright) << 1)
                | ((f << self.W) & self.FULL) | (f >> self.W))

    def flood(self, start, free):
        if not (start & free):
            return 0
        seen = 0
        fr = start
        while fr:
            seen |= fr
            fr = self.expand(fr) & free & ~seen
        return seen.bit_count()

    def dist(self, start, free, targets):
        if start & targets:
            return 0
        seen = start
        fr = start
        d = 0
        while fr:
            d += 1
            fr = self.expand(fr) & free & ~seen
            if not fr:
                break
            seen |= fr
            if fr & targets:
                return d
        return 99


_BOARDS = {}


def _get_board(W, H):
    b = _BOARDS.get((W, H))
    if b is None:
        b = _Board(W, H)
        _BOARDS[(W, H)] = b
    return b


def _bits(body, W):
    m = 0
    for x, y in body:
        m |= 1 << (y * W + x)
    return m


def _gen(board, body, bits, other_bits, other_tail_b, applebits):
    W = board.W
    if not body:
        return []
    head = body[0]
    hb = 1 << (head[1] * W + head[0])
    mytail_b = 1 << (body[-1][1] * W + body[-1][0])
    blocked = (bits & ~mytail_b) | (other_bits & ~other_tail_b)
    free = board.NB[head[1] * W + head[0]] & ~blocked
    out = []
    hx, hy = head
    for name, dx, dy in DIRS:
        nx = hx + dx
        ny = hy + dy
        if nx < 0 or nx >= W or ny < 0 or ny >= board.H:
            continue
        b = 1 << (ny * W + nx)
        if not (free & b):
            continue
        out.append((name, (nx, ny), bool(b & applebits)))
    return out


def _terminal(ms, os, my_dead, op_dead, turn, max_turns, target):
    if my_dead or op_dead:
        if my_dead and op_dead:
            if ms > os:
                return WIN + (ms - os) * 10.0
            if ms < os:
                return -WIN + (ms - os) * 10.0
            return 0.0
        return -WIN if my_dead else WIN
    if ms >= target:
        return WIN + (ms - os) * 10.0
    if os >= target:
        return -WIN + (ms - os) * 10.0
    if turn >= max_turns:
        if ms > os:
            return WIN
        if ms < os:
            return -WIN
        return 0.0
    return None


def _evaluate(board, mybody, obody, mybits, oppbits, apples, applebits, ms, os):
    W = board.W
    mh = mybody[0]
    oh = obody[0]
    mhb = 1 << (mh[1] * W + mh[0])
    ohb = 1 << (oh[1] * W + oh[0])
    mtb = 1 << (mybody[-1][1] * W + mybody[-1][0])
    otb = 1 << (obody[-1][1] * W + obody[-1][0])
    my_core = mybits & ~mtb
    op_core = oppbits & ~otb

    free_my = board.FULL & ~((mybits & ~mtb & ~mhb) | op_core)
    free_op = board.FULL & ~(my_core | (oppbits & ~otb & ~ohb))
    free_d = board.FULL & ~(my_core | op_core)

    area_my = board.flood(mhb, free_my)
    area_op = board.flood(ohb, free_op)
    d_my = board.dist(mhb, free_d, applebits)
    d_op = board.dist(ohb, free_d, applebits)

    diff = ms - os
    val = diff * 900.0
    val += (len(mybody) - len(obody)) * 16.0
    val += (area_my - area_op) * 2.0
    val += (min(d_op, 45) - min(d_my, 45)) * 22.0

    mob_my = (board.NB[mh[1] * W + mh[0]] & free_my).bit_count()
    mob_op = (board.NB[oh[1] * W + oh[0]] & free_op).bit_count()
    val += (mob_my - mob_op) * 10.0

    race = 0
    md_my = 40
    md_op = 40
    for a in apples:
        dm = abs(a[0] - mh[0]) + abs(a[1] - mh[1])
        do = abs(a[0] - oh[0]) + abs(a[1] - oh[1])
        if dm < do:
            race += 1
        elif do < dm:
            race -= 1
        if dm < md_my:
            md_my = dm
        if do < md_op:
            md_op = do
    val += race * 12.0
    val += (md_op - md_my) * 8.0

    need = len(mybody) + 3
    if area_my < need:
        val -= (need - area_my) * 55.0
    need_o = len(obody) + 3
    if area_op < need_o:
        val += (need_o - area_op) * 35.0

    hd = abs(mh[0] - oh[0]) + abs(mh[1] - oh[1])
    if hd <= 1:
        if diff > 0 or (diff == 0 and len(mybody) >= len(obody)):
            val += 150.0
        else:
            val -= 230.0
    elif hd == 2:
        if diff < 0 and len(mybody) <= len(obody):
            val -= 50.0
    return val


def _order_our(moves, oh, apples):
    def k(m):
        _, d, eat = m
        if apples:
            ad = min(abs(d[0] - a[0]) + abs(d[1] - a[1]) for a in apples)
        else:
            ad = 20
        hd = abs(d[0] - oh[0]) + abs(d[1] - oh[1])
        return (1 if eat else 0, -ad, -hd)
    moves.sort(key=k, reverse=True)


def _order_theirs(moves, mh, apples):
    def k(m):
        _, d, eat = m
        hd = abs(d[0] - mh[0]) + abs(d[1] - mh[1])
        if apples:
            ad = min(abs(d[0] - a[0]) + abs(d[1] - a[1]) for a in apples)
        else:
            ad = 20
        return (1 if eat else 0, -hd, -ad)
    moves.sort(key=k, reverse=True)


def _max_node(board, mybody, obody, mybits, oppbits, apples, applebits, ms, os,
              depth, alpha, beta, turn, max_turns, target, dl):
    if time.perf_counter() > dl:
        raise SearchTimeout()
    if depth <= 0:
        return _evaluate(board, mybody, obody, mybits, oppbits, apples, applebits, ms, os)

    W = board.W
    mtb = 1 << (mybody[-1][1] * W + mybody[-1][0])
    otb = 1 << (obody[-1][1] * W + obody[-1][0])

    ours = _gen(board, mybody, mybits, oppbits, otb, applebits)
    if not ours:
        return -WIN
    theirs = _gen(board, obody, oppbits, mybits, mtb, applebits)

    _order_our(ours, obody[0], apples)
    if theirs:
        _order_theirs(theirs, mybody[0], apples)

    best = -float("inf")

    for _name, dest, eat in ours:
        destb = 1 << (dest[1] * W + dest[0])
        my_body_after = mybits if eat else (mybits & ~mtb)
        nb_my = my_body_after | destb
        ms2 = ms + (1 if eat else 0)

        if not theirs:
            worst = _terminal(ms2, os, False, True, turn + 1, max_turns, target)
        else:
            worst = float("inf")
            nmy = (dest,) + (mybody if eat else mybody[:-1])
            napples = apples
            nappleb = applebits
            if eat:
                napples = tuple(a for a in apples if a != dest)
                nappleb = applebits & ~destb

            for _pname, odest, oeat in theirs:
                odestb = 1 << (odest[1] * W + odest[0])
                op_body_after = oppbits if oeat else (oppbits & ~otb)
                my_dead = bool(destb & my_body_after) or bool(destb & (op_body_after | odestb))
                op_dead = bool(odestb & op_body_after) or bool(odestb & (my_body_after | destb))
                os2 = os + (1 if oeat else 0)

                if my_dead or op_dead:
                    val = _terminal(ms2, os2, my_dead, op_dead, turn + 1, max_turns, target)
                elif turn + 1 >= max_turns or ms2 >= target or os2 >= target:
                    val = _terminal(ms2, os2, False, False, turn + 1, max_turns, target)
                else:
                    nop = (odest,) + (obody if oeat else obody[:-1])
                    nb_op = op_body_after | odestb
                    a2 = napples
                    ab2 = nappleb
                    if oeat:
                        a2 = tuple(a for a in a2 if a != odest)
                        ab2 = ab2 & ~odestb
                    val = _max_node(board, nmy, nop, nb_my, nb_op, a2, ab2,
                                    ms2, os2, depth - 1, alpha, min(beta, worst),
                                    turn + 1, max_turns, target, dl)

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


def _root(board, mybody, obody, mybits, oppbits, apples, applebits, ms, os,
          turn, max_turns, target, depth, dl):
    W = board.W
    mtb = 1 << (mybody[-1][1] * W + mybody[-1][0])
    otb = 1 << (obody[-1][1] * W + obody[-1][0])

    ours = _gen(board, mybody, mybits, oppbits, otb, applebits)
    if not ours:
        return [], -WIN
    theirs = _gen(board, obody, oppbits, mybits, mtb, applebits)

    _order_our(ours, obody[0], apples)
    if theirs:
        _order_theirs(theirs, mybody[0], apples)

    results = []
    best_val = -float("inf")
    alpha = -float("inf")
    beta = float("inf")

    for name, dest, eat in ours:
        destb = 1 << (dest[1] * W + dest[0])
        my_body_after = mybits if eat else (mybits & ~mtb)
        nb_my = my_body_after | destb
        ms2 = ms + (1 if eat else 0)

        if not theirs:
            worst = _terminal(ms2, os, False, True, turn + 1, max_turns, target)
        else:
            worst = float("inf")
            nmy = (dest,) + (mybody if eat else mybody[:-1])
            napples = apples
            nappleb = applebits
            if eat:
                napples = tuple(a for a in apples if a != dest)
                nappleb = applebits & ~destb

            for _pname, odest, oeat in theirs:
                odestb = 1 << (odest[1] * W + odest[0])
                op_body_after = oppbits if oeat else (oppbits & ~otb)
                my_dead = bool(destb & my_body_after) or bool(destb & (op_body_after | odestb))
                op_dead = bool(odestb & op_body_after) or bool(odestb & (my_body_after | destb))
                os2 = os + (1 if oeat else 0)

                if my_dead or op_dead:
                    val = _terminal(ms2, os2, my_dead, op_dead, turn + 1, max_turns, target)
                elif turn + 1 >= max_turns or ms2 >= target or os2 >= target:
                    val = _terminal(ms2, os2, False, False, turn + 1, max_turns, target)
                else:
                    nop = (odest,) + (obody if oeat else obody[:-1])
                    nb_op = op_body_after | odestb
                    a2 = napples
                    ab2 = nappleb
                    if oeat:
                        a2 = tuple(a for a in a2 if a != odest)
                        ab2 = ab2 & ~odestb
                    val = _max_node(board, nmy, nop, nb_my, nb_op, a2, ab2,
                                    ms2, os2, depth - 1, alpha,
                                    worst if worst < float("inf") else float("inf"),
                                    turn + 1, max_turns, target, dl)

                if val < worst:
                    worst = val
                if worst <= alpha:
                    break

        results.append((name, worst, dest, eat, nb_my))
        if worst > best_val:
            best_val = worst
        if best_val > alpha:
            alpha = best_val

    return results, best_val


def _fallback(board, mybody, obody, apples, applebits):
    W = board.W
    mybits = _bits(mybody, W)
    oppbits = _bits(obody, W) if obody else 0
    mtb = 1 << (mybody[-1][1] * W + mybody[-1][0])
    otb = (1 << (obody[-1][1] * W + obody[-1][0])) if obody else 0

    moves = _gen(board, mybody, mybits, oppbits, otb, applebits)
    if not moves:
        hx, hy = mybody[0]
        for name, dx, dy in DIRS:
            nx, ny = hx + dx, hy + dy
            if 0 <= nx < W and 0 <= ny < board.H:
                return name
        return "UP"

    best = None
    best_score = -1e18
    for name, dest, eat in moves:
        db = 1 << (dest[1] * W + dest[0])
        nb = (mybits if eat else (mybits & ~mtb)) | db
        free = board.FULL & ~(nb | oppbits)
        free |= db
        area = board.flood(db, free)
        d = board.dist(db, board.FULL & ~(nb | oppbits), applebits)
        sc = area + (14 if eat else 0) - d
        if sc > best_score:
            best_score = sc
            best = name
    return best or "UP"


def _space_after(board, nb_my, oppbits, destb):
    free = board.FULL & ~(nb_my | oppbits)
    free |= destb
    return board.flood(destb, free)


def _choose(state):
    W = int(state.get("width", 10))
    H = int(state.get("height", 10))
    board = _get_board(W, H)
    me = state.get("you", {}) or {}
    opp = state.get("opponent", {}) or {}

    mybody = tuple((int(p[0]), int(p[1])) for p in me.get("body", []))
    obody = tuple((int(p[0]), int(p[1])) for p in opp.get("body", []))
    if not mybody:
        return "UP"

    apples = tuple((int(a[0]), int(a[1])) for a in state.get("apples", []))
    applebits = 0
    for x, y in apples:
        applebits |= 1 << (y * W + x)

    ms = int(me.get("score", 0))
    os = int(opp.get("score", 0))
    turn = int(state.get("turn", 0))
    max_turns = int(state.get("max_turns", 100))
    target = int(state.get("apple_target", 50))

    mybits = _bits(mybody, W)
    oppbits = _bits(obody, W) if obody else 0

    if not obody:
        return _fallback(board, mybody, obody, apples, applebits)

    dl = time.perf_counter() + 1.72
    best = None
    results = None
    best_val = None
    for depth in range(1, 10):
        try:
            res, bv = _root(board, mybody, obody, mybits, oppbits, apples, applebits,
                            ms, os, turn, max_turns, target, depth, dl)
        except SearchTimeout:
            break
        if res:
            results = res
            best_val = bv
            best = res[0][0]
        if time.perf_counter() > dl:
            break

    if best is None:
        return _fallback(board, mybody, obody, apples, applebits)

    # Tie-break among near-best root moves by available space (safer play).
    if results and best_val is not None:
        cand = []
        for name, val, dest, eat, nb_my in results:
            if val >= best_val - 40.0:
                db = 1 << (dest[1] * W + dest[0])
                sp = _space_after(board, nb_my, oppbits, db)
                cand.append((sp, 1 if eat else 0, name))
        if cand:
            cand.sort(reverse=True)
            best = cand[0][2]

    return best


def _emergency(state):
    W = int(state.get("width", 10))
    H = int(state.get("height", 10))
    me = state.get("you", {}) or {}
    opp = state.get("opponent", {}) or {}
    body = [tuple(p) for p in me.get("body", [])]
    if not body:
        return "UP"
    hx, hy = body[0]
    obody = [tuple(p) for p in opp.get("body", [])]
    own = set(body[:-1])
    other = set(obody[:-1]) if obody else set()
    for name, dx, dy in DIRS:
        nx, ny = hx + dx, hy + dy
        if 0 <= nx < W and 0 <= ny < H and (nx, ny) not in own and (nx, ny) not in other:
            return name
    for name, dx, dy in DIRS:
        nx, ny = hx + dx, hy + dy
        if 0 <= nx < W and 0 <= ny < H and (nx, ny) not in own:
            return name
    for name, dx, dy in DIRS:
        nx, ny = hx + dx, hy + dy
        if 0 <= nx < W and 0 <= ny < H:
            return name
    return "UP"


def move(state: dict, ctx) -> str:
    try:
        mv = _choose(state)
        if mv in ("UP", "DOWN", "LEFT", "RIGHT"):
            return mv
    except Exception:
        pass
    try:
        return _emergency(state)
    except Exception:
        return "UP"
