# policy.py
# SnakeDuel game 3 revision, turn 7.
# Strategy:
# - Never choose a move with an immediate forced losing reply if a non-forced move exists.
# - When behind early/mid game, use a stronger race-aware apple override:
#   choose safe first steps toward apples we can reach before or near the opponent.
# - Otherwise use iterative deepening simultaneous-move search with a blend of
#   worst-case and predicted-opponent expected value.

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
TIME_LIMIT = 1.62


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
        return WIN + 6500.0 * (us_score - op_score)
    if op_alive and not us_alive:
        return -WIN + 6500.0 * (us_score - op_score)
    if not us_alive and not op_alive:
        if us_score > op_score:
            return 0.84 * WIN + 6500.0 * (us_score - op_score)
        if us_score < op_score:
            return -0.84 * WIN + 6500.0 * (us_score - op_score)
        return -3500.0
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
                term = -3000.0
        elif ns >= target:
            term = WIN
        elif os >= target:
            term = -WIN
        elif nturn >= max_turns:
            if ns > os:
                term = 0.70 * WIN + 6500.0 * (ns - os)
            elif ns < os:
                term = -0.70 * WIN + 6500.0 * (ns - os)
            else:
                term = -2500.0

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


def first_step_to_goal(start, goal, blocked, w, h):
    blocked = set(blocked)
    blocked.discard(start)
    blocked.discard(goal)
    if start == goal:
        return start, 0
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
            if np == goal:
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
    # Own tail is normally movable; opponent tail is often movable, but opponent
    # head and interiors are dangerous.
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
    for rec in reversed(hist[-18:]):
        m = rec.get("opponent")
        if m in prior:
            prior[m] += 7.5 * weight
        weight *= 0.83

    last = hist[-1].get("opponent")
    if last in prior:
        prior[last] += 34.0
        prior[OPPOSITE[last]] -= 18.0
        streak = 0
        for rec in reversed(hist):
            if rec.get("opponent") == last:
                streak += 1
            else:
                break
        # Do not overfit forever; strong streaks are common when chasing apples.
        prior[last] += min(38.0, 8.5 * max(0, streak - 1))

    return prior


def late_guard(us_score, op_score, turn, max_turns):
    return (max_turns - turn) <= 25 and (us_score - op_score) >= 3


def risk_level(pos):
    our_body, opp_body, apples, us_score, op_score, turn, max_turns, target = pos
    diff = us_score - op_score
    left = max_turns - turn
    if left <= 25 and diff >= 3:
        return 0.90
    if diff > 0:
        return 0.56 + min(0.20, 0.035 * diff)
    if diff == 0:
        return 0.40
    # Behind: search should not be frozen by low-probability bad replies, but
    # forced immediate losing replies are still handled outside this blend.
    r = 0.26 - min(0.09, 0.025 * (-diff))
    if turn <= 40:
        r -= 0.04
    if left <= 35:
        r -= 0.03
    return max(0.13, r)


def evaluate(pos, w, h):
    our_body, opp_body, apples, us_score, op_score, turn, max_turns, target = pos
    us_head = our_body[0]
    op_head = opp_body[0]
    diff = us_score - op_score
    turns_left = max(1, max_turns - turn)
    guard = late_guard(us_score, op_score, turn, max_turns)

    # For distance/territory, heads are starts and tails are usually vacating.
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
                if au == 1:
                    immediate_us += 1
                apple_val += 360.0 / (1.0 + au)
            if ao is not None:
                best_op = min(best_op, ao)
                if ao == 1:
                    immediate_op += 1
                apple_val -= 240.0 / (1.0 + ao)

            if au is not None and ao is not None:
                margin = ao - au
                if margin > 0:
                    apple_val += 230.0 / (1.0 + au) + 80.0 * min(3, margin)
                elif margin < 0:
                    apple_val -= 165.0 / (1.0 + ao) + 55.0 * min(3, -margin)
                else:
                    # Equal races are worth considering when we are behind;
                    # at equal/ahead avoid voluntarily creating coin flips.
                    apple_val += 55.0 if diff < 0 else -45.0
            elif au is not None:
                apple_val += 155.0 / (1.0 + au)
            elif ao is not None:
                apple_val -= 105.0 / (1.0 + ao)

        if best_us < 999:
            if diff < 0:
                apple_val += max(0.0, 620.0 - 82.0 * best_us)
            elif diff == 0:
                apple_val += max(0.0, 310.0 - 48.0 * best_us)
            else:
                apple_val += max(0.0, 150.0 - 25.0 * best_us)
        if best_op < 999:
            apple_val -= max(0.0, 135.0 - 20.0 * best_op)

        apple_val += 265.0 * immediate_us - 150.0 * immediate_op

    if diff < 0:
        if turn <= 45:
            apple_val *= 1.78 + min(0.35, 0.08 * (-diff))
        elif turns_left <= 35:
            apple_val *= 1.95
        else:
            apple_val *= 1.35
    elif guard:
        apple_val *= 0.34

    us_lib = liberties(us_head, our_body, opp_body, w, h)
    op_lib = liberties(op_head, opp_body, our_body, w, h)

    comp_block = set(our_body[1:-1]) | set(opp_body[1:-1])
    us_comp, us_edges, us_dead = component_stats(us_head, comp_block, w, h)
    op_comp, op_edges, op_dead = component_stats(op_head, comp_block, w, h)

    trap_val = 0.0
    if our_space <= len(our_body) + 2:
        trap_val -= 340.0 * (len(our_body) + 3 - our_space)
    if opp_space <= len(opp_body) + 2:
        trap_val += 255.0 * (len(opp_body) + 3 - opp_space)

    if len(our_body) > 3:
        solid = set(our_body[1:]) | set(opp_body[1:-1])
        if path_exists(us_head, our_body[-1], solid, w, h):
            trap_val += 175.0
        else:
            trap_val -= 500.0
    if len(opp_body) > 3:
        solid = set(opp_body[1:]) | set(our_body[1:-1])
        if not path_exists(op_head, opp_body[-1], solid, w, h):
            trap_val += 285.0

    if us_comp:
        trap_val += 0.34 * us_edges - 18.0 * us_dead
        if us_comp < len(our_body) + 6:
            trap_val -= 65.0 * (len(our_body) + 6 - us_comp)
    if op_comp:
        trap_val -= 0.25 * op_edges - 11.0 * op_dead
        if op_comp < len(opp_body) + 6:
            trap_val += 48.0 * (len(opp_body) + 6 - op_comp)

    head_val = 0.0
    hd = manhattan(us_head, op_head)
    local_block = set(our_body[1:-1]) | set(opp_body[1:-1])
    us_next = open_neighbors(us_head, local_block, w, h)
    op_next = open_neighbors(op_head, local_block, w, h)
    common = len(us_next & op_next)
    if hd <= 3 and common:
        if diff < 0:
            head_val -= 310.0 * common
        elif diff == 0:
            head_val -= 120.0 * common
        else:
            head_val += 35.0 * common
    if hd == 1 and diff <= 0:
        head_val -= 150.0
    if hd == 2 and diff < 0:
        head_val -= 55.0

    center_x = (w - 1) / 2.0
    center_y = (h - 1) / 2.0
    center_val = -1.0 * (abs(us_head[0] - center_x) + abs(us_head[1] - center_y))
    center_val += 0.60 * (abs(op_head[0] - center_x) + abs(op_head[1] - center_y))

    score_w = 1700.0
    if turns_left <= 40:
        score_w += 16.0 * (40 - turns_left)
    if diff < 0:
        score_w += 110.0 * min(5, -diff)

    terr_w = 3.8 if diff >= 0 else 1.75
    space_w = 2.0 if diff >= 0 else 0.95
    if guard:
        terr_w = 6.8
        space_w = 4.6

    guard_val = 0.0
    if guard:
        guard_val += 135.0 * us_lib
        guard_val += 10.0 * our_space
        guard_val += 6.0 * (our_terr - opp_terr)
        guard_val -= 85.0 * us_dead
        if us_lib <= 1:
            guard_val -= 1050.0
        if hd <= 5:
            guard_val -= 150.0 * (6 - hd)
        if common:
            guard_val -= 560.0 * common

    return (
        score_w * diff
        + 24.0 * (len(our_body) - len(opp_body))
        + apple_val
        + terr_w * (our_terr - opp_terr)
        + space_w * (our_space - opp_space)
        + 0.35 * contested
        + 42.0 * (us_lib - op_lib)
        + trap_val
        + head_val
        + center_val
        + guard_val
        + 0.35 * turns_left * diff
    )


def terminal_is_bad_for_us(term):
    return term is not None and term < -0.72 * WIN


def terminal_is_good_for_us(term):
    return term is not None and term > 0.72 * WIN


def immediate_profile(pos, um, w, h):
    vals = []
    bad = False
    good_count = 0
    for om in DIR_NAMES:
        npos, term = simulate(pos, um, om, w, h)
        v = term if term is not None else evaluate(npos, w, h)
        vals.append(v)
        if terminal_is_bad_for_us(term):
            bad = True
        if terminal_is_good_for_us(term):
            good_count += 1
    return vals, bad, good_count


def safe_moves_against_forced_loss(pos, w, h):
    """Return moves; prefer moves with no immediate losing reply if any exist."""
    all_moves = []
    nonforced = []
    for um in DIR_NAMES:
        vals, bad, _ = immediate_profile(pos, um, w, h)
        worst = min(vals)
        avg = sum(vals) / 4.0
        all_moves.append((um, worst, avg, bad))
        if not bad:
            nonforced.append((um, worst, avg, bad))
    pool = nonforced if nonforced else all_moves
    return [x[0] for x in pool]


def race_catchup_override(pos, w, h, opp_prior):
    """
    Stronger behind strategy:
    If behind, choose a non-forced first step that improves our race to a useful
    apple. This is not pure nearest-apple greed; it scores whether we can reach
    before/tied with the opponent and whether the move leaves space.
    """
    our_body, opp_body, apples, us_score, op_score, turn, max_turns, target = pos
    diff = us_score - op_score
    if diff >= 0 or not apples:
        return None
    if turn > 58 and (max_turns - turn) > 28:
        return None

    head = our_body[0]
    op_head = opp_body[0]

    # Static race distances from current position.
    race_block = set(our_body[1:-1]) | set(opp_body[1:-1])
    du0 = bfs_dist([head], race_block - {head}, w, h)
    do0 = bfs_dist([op_head], race_block - {op_head}, w, h)

    allowed = set(safe_moves_against_forced_loss(pos, w, h))
    if not allowed:
        return None

    # Estimate opponent likely next moves to avoid over-respecting suicidal/legal
    # but extremely implausible choices in apple races.
    opp_like = {}
    for om in DIR_NAMES:
        nh = addp(op_head, DIRS[om])
        sc = opp_prior.get(om, 0.0)
        if not in_bounds(nh, w, h):
            sc -= 10000.0
        if nh in set(opp_body[1:-1]) or nh in set(our_body[1:-1]):
            sc -= 4000.0
        if nh in apples:
            sc += 650.0
        if apples:
            sc -= 45.0 * min(manhattan(nh, a) for a in apples)
        opp_like[om] = sc
    likely_opp = max(opp_like, key=opp_like.get)
    likely_opp_head = addp(op_head, DIRS[likely_opp]) if likely_opp in DIRS else op_head

    best_move = None
    best_score = -math.inf

    for um in DIR_NAMES:
        if um not in allowed:
            continue

        next_head = addp(head, DIRS[um])
        if not in_bounds(next_head, w, h):
            continue

        vals, bad, _ = immediate_profile(pos, um, w, h)
        if bad:
            continue

        # Use average immediate value as a sanity floor; behind we can accept
        # risk, but not moves that are globally awful.
        exp0 = sum(vals) / 4.0
        if exp0 < -210000.0:
            continue

        # Simulate against likely opponent move for better post-move distances.
        npos, term = simulate(pos, um, likely_opp, w, h)
        if terminal_is_bad_for_us(term):
            continue
        if term is not None:
            post_eval = term
            post_head = next_head
            post_opp_head = likely_opp_head
            post_our_body = (next_head,) + our_body
            post_opp_body = (post_opp_head,) + opp_body
        else:
            post_eval = evaluate(npos, w, h)
            post_our_body, post_opp_body = npos[0], npos[1]
            post_head = post_our_body[0]
            post_opp_head = post_opp_body[0]

        post_block = set(post_our_body[1:-1]) | set(post_opp_body[1:-1])
        du = bfs_dist([post_head], post_block - {post_head}, w, h)
        do = bfs_dist([post_opp_head], post_block - {post_opp_head}, w, h)

        race_score = 0.0
        best_after = 999
        for a in apples:
            if a == next_head:
                race_score += 1650.0
                best_after = 0
                continue
            au = du.get(a)
            ao = do.get(a)
            au0 = du0.get(a, 999)
            ao0 = do0.get(a, 999)
            if au is None:
                continue
            best_after = min(best_after, au)
            improvement = au0 - (au + 1)
            margin = (ao if ao is not None else 99) - au

            val = 540.0 / (1.0 + au)
            val += 130.0 * improvement
            if margin >= 2:
                val += 430.0 + 90.0 * min(4, margin)
            elif margin == 1:
                val += 330.0
            elif margin == 0:
                # Ties are acceptable when behind but not as good as clean wins.
                val += 135.0
            else:
                val -= 170.0 * min(5, -margin)

            # If opponent was already much closer, de-emphasize this apple.
            if ao0 + 1 < au0:
                val -= 190.0

            race_score += val

        space_block = set(post_our_body[1:-1]) | set(post_opp_body[:-1])
        space = reachable_count(post_head, space_block, w, h)
        lib = 0
        for d in DIRS.values():
            p = addp(post_head, d)
            if in_bounds(p, w, h) and p not in space_block:
                lib += 1

        score = race_score
        score += 0.0009 * post_eval
        score += 13.0 * space + 95.0 * lib
        if best_after <= 2:
            score += 260.0
        if best_after <= 4:
            score += 180.0
        if space < len(our_body) + 5:
            score -= 650.0 + 90.0 * (len(our_body) + 5 - space)
        if lib <= 1:
            score -= 780.0

        # Prefer reducing Manhattan distance to some apple when all else equal.
        if apples:
            before_m = min(manhattan(head, a) for a in apples)
            after_m = min(manhattan(next_head, a) for a in apples)
            score += 90.0 * (before_m - after_m)

        if score > best_score:
            best_score = score
            best_move = um

    # Threshold is intentionally low while behind, but avoids overriding search
    # for aimless moves.
    if best_move is not None and best_score > 360.0:
        return best_move
    return None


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

        our_body, opp_body, apples, us_score, op_score, turn, max_turns, target = pos
        op_head = opp_body[0]
        diff = us_score - op_score

        scores = {}
        for om in DIR_NAMES:
            vals = []
            terminal_good_for_us = 0
            terminal_bad_for_us = 0
            for um in DIR_NAMES:
                npos, term = simulate(pos, um, om, self.w, self.h)
                if term is not None:
                    v = term
                    if terminal_is_good_for_us(term):
                        terminal_good_for_us += 1
                    if terminal_is_bad_for_us(term):
                        terminal_bad_for_us += 1
                else:
                    v = self.eval(npos)
                vals.append(v)

            avg_us = sum(vals) / 4.0
            best_for_us = max(vals)
            worst_for_us = min(vals)

            # Opponent likes low values for us. Use a mix so it chases apples
            # and tactical shots, not just pure average.
            s = -0.58 * avg_us - 0.25 * best_for_us - 0.17 * worst_for_us
            s += self.opp_prior.get(om, 0.0)

            oh = addp(op_head, DIRS[om])
            if in_bounds(oh, self.w, self.h):
                if oh in apples:
                    s += 720.0
                elif apples:
                    s -= 36.0 * min(manhattan(oh, a) for a in apples)

                # Mild center/space preference for opponent.
                block = set(opp_body[1:-1]) | set(our_body[:-1])
                if oh not in block:
                    s += 8.0 * reachable_count(oh, block, self.w, self.h)

            # Avoid predicting opponent suicides that hand us the game, but if
            # an apparent suicide also kills us while we are behind, keep it plausible.
            s -= 300000.0 * terminal_good_for_us / 4.0
            if diff < 0 and terminal_bad_for_us:
                s += 45000.0 * terminal_bad_for_us / 4.0

            scores[om] = s

        mx = max(scores.values())
        scale = 430.0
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
        allowed = set(safe_moves_against_forced_loss(pos, self.w, self.h))
        for um in DIR_NAMES:
            outcomes = []
            expv = 0.0
            for om in DIR_NAMES:
                v = self.child_value_0(pos, um, om)
                outcomes.append(v)
                expv += pred.get(om, 0.25) * v
            worst = min(outcomes)
            avg = sum(outcomes) / 4.0
            key = r * worst + (1.0 - r) * expv + 0.035 * avg
            if um in allowed:
                key += 85000.0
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
        allowed = set(safe_moves_against_forced_loss(pos, self.w, self.h))

        for um in self.order_us(pos):
            vals = []
            expv = 0.0
            immediate_bad = False

            for om in DIR_NAMES:
                npos, term = simulate(pos, um, om, self.w, self.h)
                if terminal_is_bad_for_us(term):
                    immediate_bad = True
                if term is not None:
                    v = term
                else:
                    v = self.value(npos, depth - 1)
                vals.append(v)
                expv += pred.get(om, 0.25) * v

            worst = min(vals)
            avg = sum(vals) / 4.0
            val = r * worst + (1.0 - r) * expv + 0.03 * avg

            # Harder penalty only when a non-immediate-forced move exists.
            if immediate_bad and um not in allowed:
                val -= 70000.0

            if val > best:
                best = val

        self.memo[key] = best
        return best

    def root(self, pos, depth):
        pred = self.predicted_opp_weights(pos)
        r = risk_level(pos)
        diff = pos[3] - pos[4]
        allowed = set(safe_moves_against_forced_loss(pos, self.w, self.h))
        have_nonforced = bool(allowed)

        best_move = None
        best_score = -math.inf
        best_worst = -math.inf
        best_exp = -math.inf

        for um in self.order_us(pos):
            vals = []
            expv = 0.0
            immediate_bad = False
            immediate_good = 0

            for om in DIR_NAMES:
                npos, term = simulate(pos, um, om, self.w, self.h)
                if terminal_is_bad_for_us(term):
                    immediate_bad = True
                if terminal_is_good_for_us(term):
                    immediate_good += 1
                if term is not None:
                    v = term
                else:
                    v = self.value(npos, depth - 1)
                vals.append(v)
                expv += pred.get(om, 0.25) * v

            worst = min(vals)
            avg = sum(vals) / 4.0

            rr = r
            if diff < 0:
                rr = max(0.11, r - 0.06)
            elif diff > 0:
                rr = min(0.82, r + 0.03)

            score = rr * worst + (1.0 - rr) * expv + 0.035 * avg

            if have_nonforced and immediate_bad:
                # Still avoid immediate forced losing replies, but not so much
                # that behind positions reject all productive apple races.
                score -= 125000.0
            if immediate_good:
                score += 12000.0 * immediate_good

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
    diff = pos[3] - pos[4]
    r = risk_level(pos)
    allowed = set(safe_moves_against_forced_loss(pos, w, h))

    # Lightweight opponent prediction.
    scores = {}
    for om in DIR_NAMES:
        vals = []
        for um in DIR_NAMES:
            npos, term = simulate(pos, um, om, w, h)
            vals.append(term if term is not None else evaluate(npos, w, h))
        scores[om] = -0.62 * (sum(vals) / 4.0) - 0.24 * max(vals) - 0.14 * min(vals) + opp_prior.get(om, 0.0)

    mx = max(scores.values())
    raw = {m: math.exp(max(-35.0, min(35.0, (scores[m] - mx) / 430.0))) for m in DIR_NAMES}
    total = sum(raw.values())
    pred = {m: (raw[m] / total if total > 0 else 0.25) for m in DIR_NAMES}

    best = "UP"
    best_score = -math.inf
    best_worst = -math.inf

    for um in DIR_NAMES:
        vals = []
        expv = 0.0
        immediate_bad = False
        for om in DIR_NAMES:
            npos, term = simulate(pos, um, om, w, h)
            if terminal_is_bad_for_us(term):
                immediate_bad = True
            v = term if term is not None else evaluate(npos, w, h)
            vals.append(v)
            expv += pred.get(om, 0.25) * v

        worst = min(vals)
        avg = sum(vals) / 4.0
        rr = max(0.11, r - 0.06) if diff < 0 else r
        score = rr * worst + (1.0 - rr) * expv + 0.035 * avg

        if allowed and um not in allowed:
            score -= 125000.0
        if immediate_bad and allowed:
            score -= 65000.0

        if score > best_score or (abs(score - best_score) <= 1e-9 and worst > best_worst):
            best_score = score
            best_worst = worst
            best = um

    return best


def emergency_move_from_state(state):
    try:
        w = int(state.get("width", 10))
        h = int(state.get("height", 10))
        body = body_tuple(state["you"]["body"])
        opp_body = body_tuple(state["opponent"]["body"])
        apples = {tuple(a) for a in state.get("apples", [])}
        head = body[0]

        best = None
        best_score = -10**18

        for m, d in DIRS.items():
            np = addp(head, d)
            if not in_bounds(np, w, h):
                continue

            # Conservative immediate blockers; own tail may vacate.
            blocked = set(body[1:-1]) | set(opp_body[:-1])
            if np in blocked:
                continue

            score = 0.0
            if np in apples:
                score += 900.0
            score += 12.0 * reachable_count(np, blocked | {head}, w, h)
            if apples:
                score -= 20.0 * min(manhattan(np, a) for a in apples)
            edge = min(np[0], w - 1 - np[0], np[1], h - 1 - np[1])
            score += 9.0 * edge
            if len(body) > 3 and path_exists(np, body[-1], set(body[1:]) | set(opp_body[1:-1]), w, h):
                score += 170.0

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

        override = race_catchup_override(pos, w, h, opp_prior)
        if override in DIRS:
            return {"move": override, "revise": False, "note": "race-catchup-override"}

        best = fallback_move(pos, w, h, opp_prior)

        searcher = Searcher(w, h, opp_prior)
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

        note = "catchup-search" if us_score < op_score else "balanced-search"
        if late_guard(us_score, op_score, turn, max_turns):
            note = "late-lead-guard"

        return {"move": best, "revise": False, "note": note}
    except Exception:
        return emergency_move_from_state(state)
