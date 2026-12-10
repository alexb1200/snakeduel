from collections import deque

DIRS = [("UP", (0, 1)), ("DOWN", (0, -1)), ("LEFT", (-1, 0)), ("RIGHT", (1, 0))]


def move(state: dict, ctx) -> str:
    try:
        return _move(state)
    except Exception:
        try:
            return _fallback(state)
        except Exception:
            return "UP"


def _fallback(state):
    W = state.get("width", 10)
    H = state.get("height", 10)
    me = state.get("you", {})
    opp = state.get("opponent", {})
    body = [tuple(p) for p in me.get("body", [])]
    if not body:
        return "UP"
    x, y = body[0]
    myset = set(body)
    mytail = body[-1]
    oset = set(tuple(p) for p in opp.get("body", []))
    obody = [tuple(p) for p in opp.get("body", [])]
    otail = obody[-1] if obody else None

    def inb(c):
        return 0 <= c[0] < W and 0 <= c[1] < H

    def flood(start, blocked):
        if not inb(start) or start in blocked:
            return 0
        seen = {start}
        st = [start]
        while st:
            cx, cy = st.pop()
            for _, (dx, dy) in DIRS:
                nb = (cx + dx, cy + dy)
                if inb(nb) and nb not in seen and nb not in blocked:
                    seen.add(nb)
                    st.append(nb)
        return len(seen)

    best = None
    best_area = -1
    for name, (dx, dy) in DIRS:
        c = (x + dx, y + dy)
        if not inb(c):
            continue
        if c in myset and not (c == mytail):
            continue
        if c in oset and not (c == otail and c != body[0]):
            continue
        blocked = (myset - {mytail}) | {c}
        if otail is not None and otail != (obody[0] if obody else None):
            blocked.discard(otail)
        blocked.discard(c)
        a = flood(c, blocked)
        if a > best_area:
            best_area = a
            best = name
    if best is not None:
        return best
    # Last resort: any in-bounds direction not in own body
    for name, (dx, dy) in DIRS:
        c = (x + dx, y + dy)
        if inb(c) and c not in myset:
            return name
    return "UP"


def _move(state):
    W = state.get("width", 10)
    H = state.get("height", 10)
    apples = set(tuple(a) for a in state.get("apples", []))
    me = state.get("you", {})
    opp = state.get("opponent", {})

    mybody = [tuple(p) for p in me.get("body", [])]
    obody = [tuple(p) for p in opp.get("body", [])]
    if not mybody:
        return "UP"

    head = mybody[0]
    n = len(mybody)
    myset = set(mybody)
    oset = set(obody)
    mytail = mybody[-1]
    otail = obody[-1] if obody else None
    oh = obody[0] if obody else None

    def inb(c):
        return 0 <= c[0] < W and 0 <= c[1] < H

    def flood(start, blocked):
        if not inb(start) or start in blocked:
            return 0
        seen = {start}
        st = [start]
        while st:
            cx, cy = st.pop()
            for _, (dx, dy) in DIRS:
                nb = (cx + dx, cy + dy)
                if inb(nb) and nb not in seen and nb not in blocked:
                    seen.add(nb)
                    st.append(nb)
        return len(seen)

    def bfs_dist(start, blocked, targets):
        q = deque([(start, 0)])
        seen = {start}
        while q:
            cur, d = q.popleft()
            if cur in targets:
                return d
            for _, (dx, dy) in DIRS:
                nb = (cur[0] + dx, cur[1] + dy)
                if inb(nb) and nb not in seen and nb not in blocked:
                    seen.add(nb)
                    q.append((nb, d + 1))
        return 999

    # Cells the opponent head could move into next turn (conservative).
    opp_reach = set()
    if oh is not None:
        oblk = set(obody)
        if otail is not None and otail != oh:
            oblk.discard(otail)
        for _, (dx, dy) in DIRS:
            nb = (oh[0] + dx, oh[1] + dy)
            if not inb(nb):
                continue
            if nb in oblk:
                continue
            if nb in myset and nb != mytail:
                continue
            opp_reach.add(nb)

    cands = []
    for name, (dx, dy) in DIRS:
        c = (head[0] + dx, head[1] + dy)
        if not inb(c):
            continue

        will_eat = c in apples

        # Own body collision (old tail vacates unless we eat).
        if c in myset:
            if not (c == mytail and not will_eat):
                continue

        # Opponent body collision. Their tail may vacate, but it is risky.
        if c in oset:
            if not (c == otail and otail != oh):
                continue

        if will_eat:
            my_new = set(myset) | {c}
        else:
            my_new = (myset - {mytail}) | {c}

        o_new = set(oset)
        if otail is not None and otail != oh:
            o_new.discard(otail)

        blocked = (my_new | o_new) - {c}
        area = flood(c, blocked)

        block_d = (my_new | o_new) - {c}
        ad = 0 if will_eat else bfs_dist(c, block_d, apples)

        cands.append({
            "dir": name,
            "c": c,
            "eat": will_eat,
            "area": area,
            "ad": ad,
            "risk": c in opp_reach,
            "opp_tail": (c == otail and otail != oh),
        })

    if not cands:
        return _fallback(state)

    best = None
    best_s = -1e18
    for cd in cands:
        newlen = n + (1 if cd["eat"] else 0)
        area = cd["area"]
        s = 0.0

        # Space is the top priority: never walk into a pocket we cannot escape.
        s += min(area, 80) * 1.5
        if area < newlen + 2:
            s -= (newlen + 2 - area) * 60
        elif area < newlen + 5:
            s -= 30

        # Apples.
        if cd["eat"]:
            s += 55
            if area < newlen + 3:
                s -= (newlen + 3 - area) * 25
        else:
            if cd["ad"] >= 900:
                s -= 80
            else:
                s -= cd["ad"] * 5

        # Head-on / contested cell avoidance.
        if cd["risk"]:
            s -= 150
            if cd["eat"]:
                s -= 60

        # Entering the opponent's vacating tail is a last resort.
        if cd["opp_tail"]:
            s -= 200

        if s > best_s:
            best_s = s
            best = cd

    return best["dir"] if best else _fallback(state)
