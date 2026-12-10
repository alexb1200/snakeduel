# policy.py
# SnakeDuel fast stable policy, revised after timeout on turn 26.
# Goals:
# 1) Never time out: shallow, memoized simultaneous search with a hard internal deadline.
# 2) Avoid immediate forced death when alternatives exist.
# 3) Race intelligently for apples while preserving space and tail access.

from collections import deque
import math
import time

DIRS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}
DIR_NAMES = ("UP", "DOWN", "LEFT", "RIGHT")
OPPOSITE = {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"}

WIN = 1_000_000.0
TIME_LIMIT = 1.10


class TimeoutSearch(Exception):
    pass


def add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def md(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def inside(p, w, h):
    return 0 <= p[0] < w and 0 <= p[1] < h


def tup_body(body):
    return tuple((int(p[0]), int(p[1])) for p in body)


def tup_apples(apples):
    return tuple(sorted((int(a[0]), int(a[1])) for a in apples))


def terminal_value(us_alive, op_alive, us_score, op_score):
    if us_alive and not op_alive:
        return WIN + 6000.0 * (us_score - op_score)
    if op_alive and not us_alive:
        return -WIN + 6000.0 * (us_score - op_score)
    if not us_alive and not op_alive:
        if us_score > op_score:
            return 0.82 * WIN + 6000.0 * (us_score - op_score)
        if us_score < op_score:
            return -0.82 * WIN + 6000.0 * (us_score - op_score)
        return -2000.0
    return None


def simulate(pos, um, om, w, h):
    our_body, opp_body, apples, us_score, op_score, turn, max_turns, target = pos
    apple_set = set(apples)

    nh = add(our_body[0], DIRS[um])
    oh = add(opp_body[0], DIRS[om])

    us_alive = inside(nh, w, h)
    op_alive = inside(oh, w, h)

    us_eat = us_alive and nh in apple_set
    op_eat = op_alive and oh in apple_set

    ns = us_score + (1 if us_eat else 0)
    os = op_score + (1 if op_eat else 0)

    if us_alive:
        nb = (nh,) + our_body
        if not us_eat:
            nb = nb[:-1]
    else:
        nb = (nh,) + our_body

    if op_alive:
        ob = (oh,) + opp_body
        if not op_eat:
            ob = ob[:-1]
    else:
        ob = (oh,) + opp_body

    if us_eat:
        apple_set.discard(nh)
    if op_eat:
        apple_set.discard(oh)

    if us_alive and op_alive and nh == oh:
        us_alive = False
        op_alive = False

    if us_alive and nh in nb[1:]:
        us_alive = False
    if op_alive and oh in ob[1:]:
        op_alive = False
    if us_alive and nh in ob[1:]:
        us_alive = False
    if op_alive and oh in nb[1:]:
        op_alive = False

    nturn = turn + 1
    term = terminal_value(us_alive, op_alive, ns, os)

    if term is None:
        if ns >= target and os >= target:
            if ns > os:
                term = WIN
            elif os > ns:
                term = -WIN
            else:
                term = -2000.0
        elif ns >= target:
            term = WIN
        elif os >= target:
            term = -WIN
        elif nturn >= max_turns:
            if ns > os:
                term = 0.70 * WIN + 6000.0 * (ns - os)
            elif os > ns:
                term = -0.70 * WIN + 6000.0 * (ns - os)
            else:
                term = -1500.0

    return (nb, ob, tuple(sorted(apple_set)), ns, os, nturn, max_turns, target), term


def bfs(start, blocked, w, h):
    if not inside(start, w, h) or start in blocked:
        return {}
    q = deque([start])
    dist = {start: 0}
    while q:
        p = q.popleft()
        nd = dist[p] + 1
        for d in DIRS.values():
            np = add(p, d)
            if inside(np, w, h) and np not in blocked and np not in dist:
                dist[np] = nd
                q.append(np)
    return dist


def reachable(start, blocked, w, h, cap=10000):
    if not inside(start, w, h) or start in blocked:
        return 0
    q = deque([start])
    seen = {start}
    while q and len(seen) < cap:
        p = q.popleft()
        for d in DIRS.values():
            np = add(p, d)
            if inside(np, w, h) and np not in blocked and np not in seen:
                seen.add(np)
                q.append(np)
    return len(seen)


def path_exists(start, goal, blocked, w, h):
    if not inside(start, w, h) or not inside(goal, w, h):
        return False
    blocked = set(blocked)
    blocked.discard(start)
    blocked.discard(goal)
    q = deque([start])
    seen = {start}
    while q:
        p = q.popleft()
        if p == goal:
            return True
        for d in DIRS.values():
            np = add(p, d)
            if inside(np, w, h) and np not in blocked and np not in seen:
                seen.add(np)
                q.append(np)
    return False


def liberties(head, our_body, opp_body, w, h):
    # Own tail and opponent tail often vacate; count them leniently.
    blocked = set(our_body[1:-1]) | set(opp_body[1:-1])
    n = 0
    for d in DIRS.values():
        p = add(head, d)
        if inside(p, w, h) and p not in blocked:
            n += 1
    return n


def build_prior(state):
    prior = {m: 0.0 for m in DIR_NAMES}
    hist = state.get("move_history") or []
    if not hist:
        return prior
    wt = 1.0
    for rec in reversed(hist[-16:]):
        m = rec.get("opponent")
        if m in prior:
            prior[m] += 7.0 * wt
        wt *= 0.82
    last = hist[-1].get("opponent")
    if last in prior:
        prior[last] += 28.0
        prior[OPPOSITE[last]] -= 14.0
        streak = 0
        for rec in reversed(hist):
            if rec.get("opponent") == last:
                streak += 1
            else:
                break
        prior[last] += min(30.0, 7.0 * max(0, streak - 1))
    return prior


def is_bad(term):
    return term is not None and term < -0.70 * WIN


def is_good(term):
    return term is not None and term > 0.70 * WIN


def risk(pos):
    diff = pos[3] - pos[4]
    left = pos[6] - pos[5]
    if left <= 22 and diff >= 2:
        return 0.84
    if diff > 0:
        return min(0.72, 0.52 + 0.04 * diff)
    if diff == 0:
        return 0.42
    return max(0.16, 0.30 - 0.035 * min(5, -diff))


def evaluate(pos, w, h):
    our_body, opp_body, apples, us_score, op_score, turn, max_turns, target = pos
    uh = our_body[0]
    oh = opp_body[0]
    diff = us_score - op_score
    left = max(1, max_turns - turn)

    # Tails are usually movable, interiors are not.
    blocked = set(our_body[1:-1]) | set(opp_body[1:-1])
    du = bfs(uh, blocked - {uh}, w, h)
    do = bfs(oh, blocked - {oh}, w, h)

    us_space = len(du)
    op_space = len(do)

    terr = 0
    contested = 0
    for x in range(w):
        for y in range(h):
            p = (x, y)
            if p in blocked:
                continue
            a = du.get(p)
            b = do.get(p)
            if a is None and b is None:
                continue
            if b is None or (a is not None and a < b):
                terr += 1
            elif a is None or b < a:
                terr -= 1
            else:
                contested += 1

    apple_val = 0.0
    best_u = 99
    best_o = 99
    for a in apples:
        au = du.get(a)
        ao = do.get(a)
        if au is not None:
            best_u = min(best_u, au)
            apple_val += 430.0 / (1.0 + au)
            if au == 1:
                apple_val += 310.0
        if ao is not None:
            best_o = min(best_o, ao)
            apple_val -= 310.0 / (1.0 + ao)
            if ao == 1:
                apple_val -= 210.0
        if au is not None and ao is not None:
            margin = ao - au
            if margin > 0:
                apple_val += 230.0 + 75.0 * min(4, margin)
            elif margin == 0:
                apple_val += 35.0 if diff < 0 else -35.0
            else:
                apple_val -= 185.0 + 60.0 * min(4, -margin)
        elif au is not None:
            apple_val += 130.0
        elif ao is not None:
            apple_val -= 95.0

    if best_u < 99:
        if diff < 0:
            apple_val += max(0.0, 700.0 - 90.0 * best_u)
        elif diff == 0:
            apple_val += max(0.0, 390.0 - 55.0 * best_u)
        else:
            apple_val += max(0.0, 180.0 - 25.0 * best_u)
    if best_o < 99:
        apple_val -= max(0.0, 190.0 - 30.0 * best_o)

    guard = left <= 25 and diff >= 2
    if diff < 0:
        apple_val *= 1.45 + 0.12 * min(4, -diff)
    if guard:
        apple_val *= 0.45

    ul = liberties(uh, our_body, opp_body, w, h)
    ol = liberties(oh, opp_body, our_body, w, h)

    trap = 0.0
    if us_space < len(our_body) + 5:
        trap -= 125.0 * (len(our_body) + 5 - us_space)
    if op_space < len(opp_body) + 5:
        trap += 90.0 * (len(opp_body) + 5 - op_space)
    if len(our_body) > 3:
        if path_exists(uh, our_body[-1], set(our_body[1:]) | set(opp_body[1:-1]), w, h):
            trap += 130.0
        else:
            trap -= 420.0
    if len(opp_body) > 3:
        if not path_exists(oh, opp_body[-1], set(opp_body[1:]) | set(our_body[1:-1]), w, h):
            trap += 210.0

    head_val = 0.0
    hd = md(uh, oh)
    if hd <= 2:
        if diff <= 0:
            head_val -= 190.0 * (3 - hd)
        else:
            head_val += 35.0 * (3 - hd)

    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    center = -2.0 * (abs(uh[0] - cx) + abs(uh[1] - cy))

    score_w = 1800.0 + (14.0 * max(0, 35 - left))
    if diff < 0:
        score_w += 120.0 * min(5, -diff)

    val = (
        score_w * diff
        + 28.0 * (len(our_body) - len(opp_body))
        + apple_val
        + (5.8 if guard else 3.0) * terr
        + (4.2 if guard else 1.7) * (us_space - op_space)
        + 0.25 * contested
        + 58.0 * (ul - ol)
        + trap
        + head_val
        + center
        + 0.25 * left * diff
    )

    if guard:
        val += 160.0 * ul
        if ul <= 1:
            val -= 900.0
        if hd <= 5:
            val -= 95.0 * (6 - hd)

    return val


def immediate_allowed(pos, w, h):
    """Moves with no immediate losing reply, if any; otherwise all moves."""
    allm = []
    safe = []
    for um in DIR_NAMES:
        vals = []
        bad = False
        for om in DIR_NAMES:
            npos, term = simulate(pos, um, om, w, h)
            v = term if term is not None else 0.0
            vals.append(v)
            if is_bad(term):
                bad = True
        allm.append(um)
        if not bad:
            safe.append(um)
    return safe if safe else allm


class Searcher:
    def __init__(self, w, h, prior):
        self.w = w
        self.h = h
        self.prior = prior
        self.deadline = time.perf_counter() + TIME_LIMIT
        self.nodes = 0
        self.memo = {}
        self.ememo = {}
        self.wmemo = {}

    def tick(self):
        self.nodes += 1
        if (self.nodes & 255) == 0 and time.perf_counter() > self.deadline:
            raise TimeoutSearch()

    def eval(self, pos):
        v = self.ememo.get(pos)
        if v is None:
            v = evaluate(pos, self.w, self.h)
            self.ememo[pos] = v
        return v

    def child0(self, pos, um, om):
        npos, term = simulate(pos, um, om, self.w, self.h)
        return term if term is not None else self.eval(npos)

    def opp_weights(self, pos):
        got = self.wmemo.get(pos)
        if got is not None:
            return got

        our_body, opp_body, apples, us_score, op_score, turn, max_turns, target = pos
        oh = opp_body[0]
        scores = {}

        for om in DIR_NAMES:
            nh = add(oh, DIRS[om])
            s = self.prior.get(om, 0.0)

            vals = []
            good_for_us = 0
            bad_for_us = 0
            for um in DIR_NAMES:
                npos, term = simulate(pos, um, om, self.w, self.h)
                if is_good(term):
                    good_for_us += 1
                if is_bad(term):
                    bad_for_us += 1
                vals.append(term if term is not None else self.eval(npos))

            # Opponent wants our value low, but avoids throwing the game.
            s += -0.50 * (sum(vals) / 4.0) - 0.28 * max(vals) - 0.22 * min(vals)
            s -= 260000.0 * good_for_us / 4.0

            if inside(nh, self.w, self.h):
                if nh in apples:
                    s += 780.0
                elif apples:
                    s -= 38.0 * min(md(nh, a) for a in apples)

                block = set(opp_body[1:-1]) | set(our_body[1:-1])
                if nh not in block:
                    s += 5.0 * reachable(nh, block, self.w, self.h)
            else:
                s -= 500000.0

            scores[om] = s

        mx = max(scores.values())
        raw = {}
        tot = 0.0
        for m in DIR_NAMES:
            x = math.exp(max(-40.0, min(40.0, (scores[m] - mx) / 470.0)))
            raw[m] = x
            tot += x
        weights = {m: raw[m] / tot if tot > 0 else 0.25 for m in DIR_NAMES}
        self.wmemo[pos] = weights
        return weights

    def order_us(self, pos):
        pred = self.opp_weights(pos)
        allowed = set(immediate_allowed(pos, self.w, self.h))
        rr = risk(pos)
        out = []
        for um in DIR_NAMES:
            vals = []
            expv = 0.0
            for om in DIR_NAMES:
                v = self.child0(pos, um, om)
                vals.append(v)
                expv += pred.get(om, 0.25) * v
            key = rr * min(vals) + (1.0 - rr) * expv + 0.02 * (sum(vals) / 4.0)
            if um in allowed:
                key += 50000.0
            out.append((key, um))
        out.sort(reverse=True)
        return [m for _, m in out]

    def value(self, pos, depth):
        self.tick()
        if depth <= 0:
            return self.eval(pos)

        key = (depth, pos)
        got = self.memo.get(key)
        if got is not None:
            return got

        pred = self.opp_weights(pos)
        rr = risk(pos)
        allowed = set(immediate_allowed(pos, self.w, self.h))
        have_safe = bool(allowed)
        best = -math.inf

        for um in self.order_us(pos):
            vals = []
            expv = 0.0
            bad = False
            for om in DIR_NAMES:
                npos, term = simulate(pos, um, om, self.w, self.h)
                if is_bad(term):
                    bad = True
                v = term if term is not None else self.value(npos, depth - 1)
                vals.append(v)
                expv += pred.get(om, 0.25) * v
            val = rr * min(vals) + (1.0 - rr) * expv + 0.02 * (sum(vals) / 4.0)
            if have_safe and bad:
                val -= 90000.0
            if val > best:
                best = val

        self.memo[key] = best
        return best

    def root(self, pos, depth):
        pred = self.opp_weights(pos)
        rr = risk(pos)
        diff = pos[3] - pos[4]
        if diff < 0:
            rr = max(0.13, rr - 0.05)
        elif diff > 0:
            rr = min(0.78, rr + 0.04)

        allowed = set(immediate_allowed(pos, self.w, self.h))
        have_safe = bool(allowed)

        best_m = "UP"
        best_s = -math.inf
        best_w = -math.inf

        for um in self.order_us(pos):
            vals = []
            expv = 0.0
            bad = False
            good = 0
            for om in DIR_NAMES:
                npos, term = simulate(pos, um, om, self.w, self.h)
                if is_bad(term):
                    bad = True
                if is_good(term):
                    good += 1
                v = term if term is not None else self.value(npos, depth - 1)
                vals.append(v)
                expv += pred.get(om, 0.25) * v

            worst = min(vals)
            avg = sum(vals) / 4.0
            score = rr * worst + (1.0 - rr) * expv + 0.025 * avg

            if have_safe and bad:
                score -= 120000.0
            if good:
                score += 14000.0 * good

            if score > best_s or (abs(score - best_s) <= 1e-9 and worst > best_w):
                best_s = score
                best_w = worst
                best_m = um

        return best_m, best_s


def greedy_fallback(pos, w, h, prior=None):
    prior = prior or {m: 0.0 for m in DIR_NAMES}
    allowed = set(immediate_allowed(pos, w, h))
    pred = {m: 0.25 for m in DIR_NAMES}

    # Cheap opponent preference for apples and non-suicide.
    opp_body = pos[1]
    apples = pos[2]
    oscores = {}
    for om in DIR_NAMES:
        nh = add(opp_body[0], DIRS[om])
        s = prior.get(om, 0.0)
        if not inside(nh, w, h):
            s -= 10000.0
        if nh in apples:
            s += 600.0
        elif apples:
            s -= 30.0 * min(md(nh, a) for a in apples)
        oscores[om] = s
    mx = max(oscores.values())
    raw = {m: math.exp(max(-30.0, min(30.0, (oscores[m] - mx) / 400.0))) for m in DIR_NAMES}
    tot = sum(raw.values())
    if tot > 0:
        pred = {m: raw[m] / tot for m in DIR_NAMES}

    rr = risk(pos)
    best = "UP"
    best_score = -math.inf
    best_worst = -math.inf

    for um in DIR_NAMES:
        vals = []
        expv = 0.0
        bad = False
        for om in DIR_NAMES:
            npos, term = simulate(pos, um, om, w, h)
            if is_bad(term):
                bad = True
            v = term if term is not None else evaluate(npos, w, h)
            vals.append(v)
            expv += pred.get(om, 0.25) * v
        worst = min(vals)
        score = rr * worst + (1.0 - rr) * expv + 0.025 * (sum(vals) / 4.0)
        if allowed and um not in allowed:
            score -= 120000.0
        if allowed and bad:
            score -= 70000.0
        if score > best_score or (abs(score - best_score) <= 1e-9 and worst > best_worst):
            best_score = score
            best_worst = worst
            best = um
    return best


def emergency(state):
    try:
        w = int(state.get("width", 10))
        h = int(state.get("height", 10))
        body = tup_body(state["you"]["body"])
        opp = tup_body(state["opponent"]["body"])
        apples = {tuple(a) for a in state.get("apples", [])}
        head = body[0]
        best = None
        best_s = -10**18
        for m, d in DIRS.items():
            np = add(head, d)
            if not inside(np, w, h):
                continue
            blocked = set(body[1:-1]) | set(opp[:-1])
            if np in blocked:
                continue
            s = 10.0 * reachable(np, blocked | {head}, w, h)
            if np in apples:
                s += 1000.0
            if apples:
                s -= 25.0 * min(md(np, a) for a in apples)
            s += 8.0 * min(np[0], w - 1 - np[0], np[1], h - 1 - np[1])
            if s > best_s:
                best_s = s
                best = m
        return best or "UP"
    except Exception:
        return "UP"


def move(state: dict, ctx) -> str | dict:
    try:
        w = int(state.get("width", 10))
        h = int(state.get("height", 10))
        you = state["you"]
        opp = state["opponent"]

        our_body = tup_body(you["body"])
        opp_body = tup_body(opp["body"])
        apples = tup_apples(state.get("apples", []))
        us_score = int(you.get("score", 0))
        op_score = int(opp.get("score", 0))
        turn = int(state.get("turn", 0))
        max_turns = int(state.get("max_turns", 100))
        target = int(state.get("apple_target", 50))

        pos = (our_body, opp_body, apples, us_score, op_score, turn, max_turns, target)
        prior = build_prior(state)

        best = greedy_fallback(pos, w, h, prior)

        searcher = Searcher(w, h, prior)
        # Depth 3 is usually enough and very safe. Try depth 4 only if time remains.
        for depth in (1, 2, 3, 4):
            try:
                mv, val = searcher.root(pos, depth)
                if mv in DIRS:
                    best = mv
                if time.perf_counter() > searcher.deadline - 0.08:
                    break
            except TimeoutSearch:
                break

        note = "fast-search"
        if us_score < op_score:
            note = "catchup-fast-search"
        elif max_turns - turn <= 25 and us_score > op_score:
            note = "guard-fast-search"

        return {"move": best, "revise": False, "note": note}
    except Exception:
        return emergency(state)
