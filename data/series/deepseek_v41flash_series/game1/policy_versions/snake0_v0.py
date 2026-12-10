import time
from collections import deque

DX = {"UP": (0, 1), "DOWN": (0, -1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
DIRS = list(DX.items())


def move(state, ctx):
    try:
        return _move(state)
    except Exception:
        try:
            hx, hy = state["you"]["body"][0]
            W, H = state["width"], state["height"]
            for d, (dx, dy) in DX.items():
                nx, ny = hx + dx, hy + dy
                if 0 <= nx < W and 0 <= ny < H:
                    return d
        except Exception:
            pass
        return "UP"


def _bfs(start, blocked, W, H):
    dist = {start: 0}
    q = deque([start])
    while q:
        x, y = q.popleft()
        d = dist[(x, y)]
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < W and 0 <= ny < H:
                p = (nx, ny)
                if p not in dist and p not in blocked:
                    dist[p] = d + 1
                    q.append(p)
    return dist


def _move(state):
    W = state["width"]
    H = state["height"]
    apples = set(map(tuple, state["apples"]))
    you = state["you"]
    opp = state["opponent"]

    mybody = [tuple(p) for p in you["body"]]
    if not mybody:
        return "UP"
    myhead = mybody[0]
    mytail = mybody[-1]
    my_set = set(mybody)

    obody = [tuple(p) for p in opp["body"]] if (opp.get("alive", True) and opp.get("body")) else []
    op_set = set(obody)
    op_head = obody[0] if obody else None
    op_tail = obody[-1] if obody else None

    # Opponent reach-distance map (conservative: our body fully blocks, their tail vacates).
    op_dist = {}
    op_moves = set()
    if op_head is not None:
        op_blocked = set(op_set)
        op_blocked.discard(op_tail)
        op_blocked |= my_set
        op_blocked.discard(op_head)
        op_dist = _bfs(op_head, op_blocked, W, H)
        for d, (dx, dy) in DIRS:
            nx, ny = op_head[0] + dx, op_head[1] + dy
            if 0 <= nx < W and 0 <= ny < H:
                p = (nx, ny)
                if p not in op_set or p == op_tail:
                    op_moves.add(p)

    def eval_move(nh, eat):
        if eat:
            new_body = [nh] + mybody
        else:
            new_body = [nh] + mybody[:-1]
        blocked = set(new_body[1:]) | op_set
        blocked.discard(nh)
        dist = _bfs(nh, blocked, W, H)
        area = len(dist)

        score = 0.0
        if eat:
            score += 500.0

        for a in apples:
            da = dist.get(a)
            if da is None:
                continue
            oa = op_dist.get(a)
            if oa is None or da < oa:
                score += 200.0 / (da + 1)
                if oa is not None:
                    score += 80.0 / (da + 1)
            elif da > oa:
                score -= 25.0 / (da + 1)
            else:
                score -= 10.0

        score += 5.0 * area

        blen = len(new_body)
        if area <= blen:
            score -= 700.0 + (blen - area) * 40.0
        if area <= 1:
            score -= 800.0

        score -= 0.1 * (abs(nh[0] - (W - 1) / 2.0) + abs(nh[1] - (H - 1) / 2.0))
        return score

    best = None
    best_s = -1e18
    risky = None
    risky_s = -1e18

    for d, (dx, dy) in DIRS:
        nh = (myhead[0] + dx, myhead[1] + dy)
        if not (0 <= nh[0] < W and 0 <= nh[1] < H):
            continue
        if nh in my_set:
            if not (nh == mytail and nh not in apples):
                continue
        if nh in op_set:
            continue
        eat = nh in apples
        s = eval_move(nh, eat)
        if nh in op_moves:
            if s > risky_s:
                risky_s = s
                risky = d
        else:
            if s > best_s:
                best_s = s
                best = d

    if best is not None:
        return best
    if risky is not None:
        return risky

    for d, (dx, dy) in DIRS:
        nh = (myhead[0] + dx, myhead[1] + dy)
        if 0 <= nh[0] < W and 0 <= nh[1] < H:
            return d
    return "UP"
