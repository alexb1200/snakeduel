# policy.py
# SnakeDuel policy, revised for game 3 turn 4:
# - More aggressive early apple acquisition when behind.
# - Still treats immediate death / forced head collisions as catastrophic.
# - Uses simultaneous-move simulation plus time-limited recursive search with
#   a risk/expected-value blend rather than pure worst-case conservatism.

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
TIME_LIMIT = 1.58


class TimeoutSearch(Exception):
    pass


def addp(a, b):
    return (a[0] + b[0], a[1] + b[1])


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def in_bounds(p, w, h):
    return 0 <= p[0] < w and 0 <= p[1] < h


def body_tuple(body):
    return tuple((int(p[0]), int(p[1])) for p in body)


def norm_apples(apples):
    return tuple(sorted((int(a[0]), int(a[1])) for a in apples))


def result_value(us_alive, op_alive, us_score, op_score):
    if us_alive and not op_alive:
        return WIN + 6000.0 * (us_score - op_score)
    if op_alive and not us_alive:
        return -WIN + 6000.0 * (us_score - op_score)
    if not us_alive and not op_alive:
        if us_score > op_score:
            return 0.82 * WIN + 6000.0 * (us_score - op_score)
        if us_score < op_score:
            return -0.82 * WIN + 6000.0 * (us_score - op_score)
        return -3000.0
    return None


def simulate(pos, our_move, opp_move, w, h):
    """
    pos = (our_body, opp_body, apples, us_score, op_score, turn, max_turns, target)
    Body tuples are head first.
    """
    our_body, opp_body, apples, us_score, op_score, turn, max_turns, target = pos
    apple_set = set(apples)

    nh = addp(our_body[0], DIRS[our_move])
    oh = addp(opp_body[0], DIRS[opp_move])

    us_alive = in_bounds(nh, w, h)
    op_alive = in_bounds(oh, w, h)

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
    napples = tuple(sorted(apple_set))

    # Head-to-head.
    if us_alive and op_alive and nh == oh:
        us_alive = False
        op_alive = False

    # Body collisions after non-growing tails have vacated.
    if us_alive and nh in nb[1:]:
        us_alive = False
    if op_alive and oh in ob[1:]:
        op_alive = False
    if us_alive and nh in ob[1:]:
        us_alive = False
    if op_alive and oh in nb[1:]:
        op_alive = False

    term = result_value(us_alive, op_alive, ns, os)
    nturn = turn + 1

    if term is None:
        if ns >= target and os >= target:
            if ns > os:
                term = WIN
            elif ns < os:
                term = -WIN
            else:
                term = -2500.0
        elif ns >= target:
            term = WIN
        elif os >= target:
            term = -WIN
        elif nturn >= max_turns:
            if ns > os:
                term = 0.68 * WIN + 6000.0 * (ns - os)
            elif ns < os:
                term = -0.68 * WIN + 6000.0 * (ns - os)
            else:
                term = -2000.0

    return (nb, ob, napples, ns, os, nturn, max_turns, target), term


def bfs_dist(starts, blocked, w, h):
    q = deque()
    dist = {}
    for s in starts:
        if in_bounds(s, w, h) and s not in blocked and s not in dist:
            dist[s] = 0
            q.append(s)
    while q:
        p = q.popleft()
        nd = dist[p] + 1
        for d in DIRS.values():
            np = addp(p, d)
            if in_bounds(np, w, h) and np not in blocked and np not in dist:
                dist[np] = nd
                q.append(np)
    return dist


def reachable_count(start, blocked, w, h, limit=10000):
    if not in_bounds(start, w, h) or start in blocked:
        return 0
    q = deque([start])
    seen = {start}
    while q and len(seen) < limit:
        p = q.popleft()
        for d in DIRS.values():
            np = addp(p, d)
            if in_bounds(np, w, h) and np not in blocked and np not in seen:
                seen.add(np)
                q.append(np)
    return len(seen)


def path_exists(start, goal, blocked, w, h):
    if start == goal:
        return True
    blocked = set(blocked)
    blocked.discard(start)
    blocked.discard(goal)
    if not in_bounds(start, w, h) or not in_bounds(goal, w, h):
        return False
    q = deque([start])
    seen = {start}
    while q:
        p = q.popleft()
        for d in DIRS.values():
            np = addp(p, d)
            if np == goal:
                return True
            if in_bounds(np, w, h) and np not in blocked and np not in seen:
                seen.add(np)
                q.append(np)
    return False


def first_step_toward(start, goals, blocked, w, h):
    goals = set(goals)
    if not goals:
        return None, 999
    blocked = set(blocked)
    blocked.discard(start)
    for g in goals:
        blocked.discard(g)

    q = deque([start])
    seen = {start}
    parent = {}
    while q:
        p = q.popleft()
        for d in DIRS.values():
            np = addp(p, d)
            if not in_bounds(np, w, h) or np in blocked or np in seen:
                continue
            parent[np] = p
            if np in goals:
                cur = np
                dist = 1
                while parent[cur] != start:
                    cur = parent[cur]
                    dist += 1
                return cur, dist
            seen.add(np)
            q.append(np)
    return None, 999


def move_between(a, b):
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    for m, d in DIRS.items():
        if d == (dx, dy):
            return m
    return None


def liberties(head, our_body, opp_body, w, h):
    blocked = set(our_body[1:-1]) | set(opp_body[:-1])
    n = 0
    for d in DIRS.values():
        p = addp(head, d)
        if in_bounds(p, w, h) and p not in blocked:
            n += 1
    return n


def component_stats(start, blocked, w, h):
    if not in_bounds(start, w, h) or start in blocked:
        return (0, 0, 0)
    q = deque([start])
    seen = {start}
    edge_sum = 0
    deadish = 0
    while q:
        p = q.popleft()
        deg = 0
        for d in DIRS.values():
            np = addp(p, d)
            if in_bounds(np, w, h) and np not in blocked:
                deg += 1
                if np not in seen:
                    seen.add(np)
                    q.append(np)
        edge_sum += deg
        if deg <= 1:
            deadish += 1
    return len(seen), edge_sum, deadish


def open_neighbors(head, blocked, w, h):
    out = set()
    for d in DIRS.values():
        p = addp(head, d)
        if in_bounds(p, w, h) and p not in blocked:
            out.add(p)
    return out


def build_opp_prior(state):
    prior = {m: 0.0 for m in DIR_NAMES}
    hist = state.get("move_history") or []
    if not hist:
        return prior

    weight = 1.0
    for rec in reversed(hist[-16:]):
        m = rec.get("opponent")
        if m in prior:
            prior[m] += 7.0 * weight
        weight *= 0.82

    last = hist[-1].get("opponent")
    if last in prior:
        prior[last] += 45.0
        prior[OPPOSITE[last]] -= 20.0
        streak = 0
        for rec in reversed(hist):
            if rec.get("opponent") == last:
                streak += 1
            else:
                break
        prior[last] += min(55.0, 12.0 * max(0, streak - 1))

    return prior


def is_late_guard(us_score, op_score, turn, max_turns):
    return (max_turns - turn) <= 25 and (us_score - op_score) >= 3


def evaluate(pos, w, h):
    our_body, opp_body, apples, us_score, op_score, turn, max_turns, target = pos
    us_head = our_body[0]
    op_head = opp_body[0]
    score_diff = us_score - op_score
    turns_left = max(1, max_turns - turn)
    late_guard = is_late_guard(us_score, op_score, turn, max_turns)

    # Allow tails to move for planning; interiors are solid.
    blocked = set(our_body[1:-1]) | set(opp_body[1:-1])
    du = bfs_dist([us_head], blocked - {us_head}, w, h)
    do = bfs_dist([op_head], blocked - {op_head}, w, h)

    our_space = len(du)
    opp_space = len(do)

    our_terr = opp_terr = contested = 0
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
                our_terr += 1
            elif a is None or b < a:
                opp_terr += 1
            else:
                contested += 1

    # Apple race value: deliberately stronger early when behind.
    apple_val = 0.0
    best_us = 999
    best_op = 999
    immediate_us = 0
    immediate_op = 0
    if apples:
        for a in apples:
            au = du.get(a)
            ao = do.get(a)
            if au is not None:
                best_us = min(best_us, au)
                apple_val += 330.0 / (1.0 + au)
                if au == 1:
                    immediate_us += 1
            if ao is not None:
                best_op = min(best_op, ao)
                apple_val -= 250.0 / (1.0 + ao)
                if ao == 1:
                    immediate_op += 1

            if au is not None and ao is not None:
                if au < ao:
                    apple_val += 185.0 / (1.0 + au)
                    if au + 1 < ao:
                        apple_val += 65.0
                elif ao < au:
                    apple_val -= 155.0 / (1.0 + ao)
                    if ao + 1 < au:
                        apple_val -= 60.0
                else:
                    # Equal races are poor when ahead, but acceptable when behind.
                    apple_val += 24.0 if score_diff < 0 else -38.0
            elif au is not None:
                apple_val += 120.0 / (1.0 + au)
            elif ao is not None:
                apple_val -= 95.0 / (1.0 + ao)

        if best_us < 999:
            if score_diff < 0:
                apple_val += max(0.0, 430.0 - 72.0 * best_us)
            elif score_diff == 0:
                apple_val += max(0.0, 260.0 - 48.0 * best_us)
            else:
                apple_val += max(0.0, 150.0 - 28.0 * best_us)

        if best_op < 999:
            apple_val -= max(0.0, 120.0 - 22.0 * best_op)

        apple_val += 230.0 * immediate_us - 155.0 * immediate_op

    if score_diff < 0 and turn <= 35:
        apple_val *= 1.55 + min(0.45, 0.10 * (-score_diff))
    elif score_diff < 0 and turns_left <= 30:
        apple_val *= 1.75
    elif late_guard:
        apple_val *= 0.38

    us_lib = liberties(us_head, our_body, opp_body, w, h)
    op_lib = liberties(op_head, opp_body, our_body, w, h)

    comp_block = set(our_body[1:-1]) | set(opp_body[1:-1])
    us_comp, us_edges, us_dead = component_stats(us_head, comp_block, w, h)
    op_comp, op_edges, op_dead = component_stats(op_head, comp_block, w, h)

    trap_val = 0.0
    if our_space <= len(our_body) + 2:
        trap_val -= 280.0 * (len(our_body) + 3 - our_space)
    if opp_space <= len(opp_body) + 2:
        trap_val += 230.0 * (len(opp_body) + 3 - opp_space)

    # Tail accessibility matters more as length grows.
    if len(our_body) > 3:
        solid = set(our_body[1:]) | set(opp_body[1:-1])
        if path_exists(us_head, our_body[-1], solid, w, h):
            trap_val += 160.0
        else:
            trap_val -= 420.0
    if len(opp_body) > 3:
        solid = set(opp_body[1:]) | set(our_body[1:-1])
        if not path_exists(op_head, opp_body[-1], solid, w, h):
            trap_val += 260.0

    if us_comp:
        trap_val += 0.28 * us_edges - 15.0 * us_dead
        if us_comp < len(our_body) + 6:
            trap_val -= 55.0 * (len(our_body) + 6 - us_comp)
    if op_comp:
        trap_val -= 0.22 * op_edges - 10.0 * op_dead
        if op_comp < len(opp_body) + 6:
            trap_val += 42.0 * (len(opp_body) + 6 - op_comp)

    # Head proximity / contested squares.
    head_val = 0.0
    hd = manhattan(us_head, op_head)
    local_block = set(our_body[1:-1]) | set(opp_body[1:-1])
    us_next = open_neighbors(us_head, local_block, w, h)
    op_next = open_neighbors(op_head, local_block, w, h)
    common = len(us_next & op_next)
    if hd <= 3 and common:
        if score_diff < 0:
            head_val -= 360.0 * common
        elif score_diff == 0:
            head_val -= 110.0 * common
        else:
            head_val += 45.0 * common
    if hd == 1 and score_diff <= 0:
        head_val -= 130.0

    center_x = (w - 1) / 2.0
    center_y = (h - 1) / 2.0
    center_val = -1.1 * (abs(us_head[0] - center_x) + abs(us_head[1] - center_y))
    center_val += 0.65 * (abs(op_head[0] - center_x) + abs(op_head[1] - center_y))

    # Score weighting.
    score_w = 1650.0
    if turns_left <= 35:
        score_w += 13.0 * (35 - turns_left)
    if score_diff < 0:
        score_w += 80.0 * min(4, -score_diff)

    terr_w = 4.2 if score_diff >= 0 else 2.25
    space_w = 2.1 if score_diff >= 0 else 1.05
    if late_guard:
        terr_w = 6.6
        space_w = 4.3

    guard_val = 0.0
    if late_guard:
        guard_val += 120.0 * us_lib
        guard_val += 9.0 * our_space
        guard_val += 5.5 * (our_terr - opp_terr)
        guard_val -= 70.0 * us_dead
        if us_lib <= 1:
            guard_val -= 900.0
        if hd <= 5:
            guard_val -= 140.0 * (6 - hd)
        if common:
            guard_val -= 520.0 * common

    return (
        score_w * score_diff
        + 22.0 * (len(our_body) - len(opp_body))
        + apple_val
        + terr_w * (our_terr - opp_terr)
        + space_w * (our_space - opp_space)
        + 0.45 * contested
        + 38.0 * (us_lib - op_lib)
        + trap_val
        + head_val
        + center_val
        + guard_val
        + 0.35 * turns_left * score_diff
    )


def risk_level(pos):
    our_body, opp_body, apples, us_score, op_score, turn, max_turns, target = pos
    diff = us_score - op_score
    left = max_turns - turn
    if left <= 25 and diff >= 3:
        return 0.88
    if diff > 0:
        return 0.58 + min(0.18, 0.035 * diff)
    if diff == 0:
        return 0.44
    # When behind, especially early, do not let unlikely worst-case lines freeze us.
    r = 0.34 - min(0.12, 0.035 * (-diff))
    if turn <= 35:
        r -= 0.06
    if left <= 30:
        r -= 0.04
    return max(0.18, r)


class Searcher:
    def __init__(self, w, h, opp_prior):
        self.w = w
        self.h = h
        self.opp_prior = opp_prior or {m: 0.0 for m in DIR_NAMES}
        self.start = time.perf_counter()
        self.deadline = self.start + TIME_LIMIT
        self.nodes = 0
        self.memo = {}
        self.eval_memo = {}
        self.pred_memo = {}

    def check_time(self):
        self.nodes += 1
        if (self.nodes & 511) == 0 and time.perf_counter() > self.deadline:
            raise TimeoutSearch()

    def eval(self, pos):
        v = self.eval_memo.get(pos)
        if v is None:
            v = evaluate(pos, self.w, self.h)
            self.eval_memo[pos] = v
        return v

    def child_value_0(self, pos, um, om):
        npos, term = simulate(pos, um, om, self.w, self.h)
        return term if term is not None else self.eval(npos)

    def predicted_opp_weights(self, pos):
        got = self.pred_memo.get(pos)
        if got is not None:
            return got

        # Estimate opponent's move distribution from their perspective:
        # low values for us are good for them, but unsafe/off-board moves remain unlikely.
        scores = {}
        for om in DIR_NAMES:
            vals = []
            opp_dead_count = 0
            for um in DIR_NAMES:
                npos, term = simulate(pos, um, om, self.w, self.h)
                if term is not None:
                    v = term
                    if v > 0.7 * WIN:
                        opp_dead_count += 1
                else:
                    v = self.eval(npos)
                vals.append(v)

            avg_us = sum(vals) / 4.0
            best_for_us = max(vals)
            worst_for_us = min(vals)
            s = -0.62 * avg_us - 0.24 * best_for_us - 0.14 * worst_for_us
            s += self.opp_prior.get(om, 0.0)
            s -= 260000.0 * opp_dead_count / 4.0
            scores[om] = s

        mx = max(scores.values())
        scale = 390.0
        raw = {}
        total = 0.0
        for m, s in scores.items():
            x = math.exp(max(-45.0, min(45.0, (s - mx) / scale)))
            raw[m] = x
            total += x

        if total <= 0:
            weights = {m: 0.25 for m in DIR_NAMES}
        else:
            weights = {m: raw[m] / total for m in DIR_NAMES}
        self.pred_memo[pos] = weights
        return weights

    def order_us(self, pos):
        vals = []
        pred = self.predicted_opp_weights(pos)
        r = risk_level(pos)
        for um in DIR_NAMES:
            outcomes = []
            expv = 0.0
            for om in DIR_NAMES:
                v = self.child_value_0(pos, um, om)
                outcomes.append(v)
                expv += pred.get(om, 0.25) * v
            worst = min(outcomes)
            avg = sum(outcomes) / 4.0
            key = r * worst + (1.0 - r) * expv + 0.04 * avg
            vals.append((key, um))
        vals.sort(reverse=True)
        return [m for _, m in vals]

    def value(self, pos, depth):
        self.check_time()
        if depth <= 0:
            return self.eval(pos)

        key = (depth, pos)
        got = self.memo.get(key)
        if got is not None:
            return got

        pred = self.predicted_opp_weights(pos)
        r = risk_level(pos)
        best = -math.inf

        for um in self.order_us(pos):
            vals = []
            expv = 0.0
            for om in DIR_NAMES:
                npos, term = simulate(pos, um, om, self.w, self.h)
                if term is not None:
                    v = term
                else:
                    v = self.value(npos, depth - 1)
                vals.append(v)
                expv += pred.get(om, 0.25) * v

            worst = min(vals)
            avg = sum(vals) / 4.0

            # Catastrophic immediate/near-immediate losses still dominate, but
            # when behind we blend in expected value enough to chase apples.
            val = r * worst + (1.0 - r) * expv + 0.035 * avg
            if val > best:
                best = val

        self.memo[key] = best
        return best

    def root(self, pos, depth):
        pred = self.predicted_opp_weights(pos)
        r = risk_level(pos)
        diff = pos[3] - pos[4]

        best_move = None
        best_score = -math.inf
        best_worst = -math.inf
        best_exp = -math.inf

        for um in self.order_us(pos):
            vals = []
            expv = 0.0
            for om in DIR_NAMES:
                npos, term = simulate(pos, um, om, self.w, self.h)
                if term is not None:
                    v = term
                else:
                    v = self.value(npos, depth - 1)
                vals.append(v)
                expv += pred.get(om, 0.25) * v

            worst = min(vals)
            avg = sum(vals) / 4.0

            # Slightly more expected-value at the root while behind; it fixes
            # early passivity without allowing obvious forced deaths.
            rr = r
            if diff < 0:
                rr = max(0.16, r - 0.05)
            score = rr * worst + (1.0 - rr) * expv + 0.04 * avg

            # If a move has a forced terminal loss and there is any alternative
            # without one, keep it heavily penalized.
            if worst < -0.75 * WIN:
                score -= 90000.0

            if (
                best_move is None
                or score > best_score + 1e-9
                or (abs(score - best_score) <= 1e-9 and worst > best_worst)
                or (abs(score - best_score) <= 1e-9 and abs(worst - best_worst) <= 1e-9 and expv > best_exp)
            ):
                best_move = um
                best_score = score
                best_worst = worst
                best_exp = expv

        return best_move or "UP", best_score


def fallback_move(pos, w, h, opp_prior=None):
    opp_prior = opp_prior or {m: 0.0 for m in DIR_NAMES}
    pred = {m: 0.25 for m in DIR_NAMES}
    r = risk_level(pos)
    diff = pos[3] - pos[4]

    # Lightweight opponent prediction.
    scores = {}
    for om in DIR_NAMES:
        vals = []
        for um in DIR_NAMES:
            npos, term = simulate(pos, um, om, w, h)
            vals.append(term if term is not None else evaluate(npos, w, h))
        scores[om] = -0.7 * (sum(vals) / 4.0) - 0.3 * max(vals) + opp_prior.get(om, 0.0)
    mx = max(scores.values())
    raw = {m: math.exp(max(-35.0, min(35.0, (scores[m] - mx) / 390.0))) for m in DIR_NAMES}
    total = sum(raw.values())
    if total > 0:
        pred = {m: raw[m] / total for m in DIR_NAMES}

    best = "UP"
    best_score = -math.inf
    best_worst = -math.inf
    for um in DIR_NAMES:
        vals = []
        expv = 0.0
        for om in DIR_NAMES:
            npos, term = simulate(pos, um, om, w, h)
            v = term if term is not None else evaluate(npos, w, h)
            vals.append(v)
            expv += pred.get(om, 0.25) * v
        worst = min(vals)
        avg = sum(vals) / 4.0
        rr = max(0.16, r - 0.05) if diff < 0 else r
        score = rr * worst + (1.0 - rr) * expv + 0.04 * avg
        if worst < -0.75 * WIN:
            score -= 90000.0
        if score > best_score or (abs(score - best_score) <= 1e-9 and worst > best_worst):
            best_score = score
            best_worst = worst
            best = um
    return best


def aggressive_apple_override(pos, w, h):
    """
    Early/behind correction: if we can move toward a nearby apple and the first
    step is not an immediate forced terminal loss, take it. This is intentionally
    limited to early deficits so later lead preservation remains search-driven.
    """
    our_body, opp_body, apples, us_score, op_score, turn, max_turns, target = pos
    diff = us_score - op_score
    if diff >= 0 or turn > 32 or not apples:
        return None

    head = our_body[0]
    blocked = set(our_body[1:-1]) | set(opp_body[1:-1])
    step, dist = first_step_toward(head, apples, blocked, w, h)
    if step is None or dist > 5:
        return None
    mv = move_between(head, step)
    if mv not in DIRS:
        return None

    # Require that every opponent response avoids a terminal loss for us.
    # This still allows taking contested-but-not-immediately-fatal apple races.
    worst = math.inf
    exp = 0.0
    for om in DIR_NAMES:
        npos, term = simulate(pos, mv, om, w, h)
        v = term if term is not None else evaluate(npos, w, h)
        worst = min(worst, v)
        exp += 0.25 * v

    if worst < -0.70 * WIN:
        return None

    # Prefer especially adjacent apples and very close races.
    if dist == 1:
        return mv
    if dist <= 3 and exp > -120000.0:
        return mv
    if diff <= -2 and dist <= 5 and exp > -80000.0:
        return mv
    return None


def emergency_move_from_state(state):
    try:
        w = int(state.get("width", 10))
        h = int(state.get("height", 10))
        body = body_tuple(state["you"]["body"])
        opp_body = body_tuple(state["opponent"]["body"])
        apples = {tuple(a) for a in state.get("apples", [])}
        head = body[0]
        blocked = set(body[1:-1]) | set(opp_body[:-1])

        best = None
        best_score = -10**18
        for m, d in DIRS.items():
            np = addp(head, d)
            if not in_bounds(np, w, h) or np in blocked:
                continue
            score = 0.0
            if np in apples:
                score += 500.0
            score += 10.0 * reachable_count(np, blocked | {head}, w, h)
            if apples:
                score -= 18.0 * min(manhattan(np, a) for a in apples)
            edge = min(np[0], w - 1 - np[0], np[1], h - 1 - np[1])
            score += 8.0 * edge
            if len(body) > 3 and path_exists(np, body[-1], set(body[1:]) | set(opp_body[1:-1]), w, h):
                score += 160.0
            if score > best_score:
                best_score = score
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

        our_body = body_tuple(you["body"])
        opp_body = body_tuple(opp["body"])
        apples = norm_apples(state.get("apples", []))
        us_score = int(you.get("score", 0))
        op_score = int(opp.get("score", 0))
        turn = int(state.get("turn", 0))
        max_turns = int(state.get("max_turns", 100))
        target = int(state.get("apple_target", 50))

        pos = (our_body, opp_body, apples, us_score, op_score, turn, max_turns, target)
        opp_prior = build_opp_prior(state)

        override = aggressive_apple_override(pos, w, h)
        if override in DIRS:
            return {"move": override, "revise": False, "note": "early-behind-safe-apple-override"}

        best = fallback_move(pos, w, h, opp_prior)

        searcher = Searcher(w, h, opp_prior)
        # Iterative deepening; depth 4 is usually reached, 5+ when positions are simple.
        max_depth = 6
        for depth in range(1, max_depth + 1):
            try:
                mv, val = searcher.root(pos, depth)
                if mv in DIRS:
                    best = mv
                if time.perf_counter() > searcher.deadline:
                    break
            except TimeoutSearch:
                break

        note = "aggressive-behind-race" if us_score < op_score else "balanced-search"
        if is_late_guard(us_score, op_score, turn, max_turns):
            note = "late-lead-guard"
        return {"move": best, "revise": False, "note": note}
    except Exception:
        return emergency_move_from_state(state)
