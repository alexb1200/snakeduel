# policy.py
# SnakeDuel policy, game 3 revision.
#
# Goal of this revision: early/midgame is intentionally less pure-maximin and
# more apple-race / opponent-prediction driven, especially when behind.  It
# still treats immediate collision/death as very expensive and becomes
# conservative when protecting a late lead.

from collections import deque
import math
import time
import json
import os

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
_SERIES_CACHE = None


class TimeoutSearch(Exception):
    pass


def addp(p, d):
    return (p[0] + d[0], p[1] + d[1])


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def in_bounds(p, w, h):
    return 0 <= p[0] < w and 0 <= p[1] < h


def body_tuple(body):
    return tuple((int(p[0]), int(p[1])) for p in body)


def norm_apples(apples):
    return tuple(sorted((int(a[0]), int(a[1])) for a in apples))


def terminal_value(us_alive, op_alive, us_score, op_score):
    diff = us_score - op_score
    if us_alive and not op_alive:
        return WIN + 5000.0 * diff
    if op_alive and not us_alive:
        return -WIN + 5000.0 * diff
    if not us_alive and not op_alive:
        if diff > 0:
            return 0.82 * WIN + 5000.0 * diff
        if diff < 0:
            return -0.82 * WIN + 5000.0 * diff
        return -3500.0
    return None


def simulate(pos, our_move, opp_move, w, h):
    our_body, opp_body, apples, us_score, op_score, turn, max_turns, target = pos
    apples_set = set(apples)

    oh = addp(our_body[0], DIRS[our_move])
    eh = addp(opp_body[0], DIRS[opp_move])

    us_alive = in_bounds(oh, w, h)
    op_alive = in_bounds(eh, w, h)

    us_eat = us_alive and oh in apples_set
    op_eat = op_alive and eh in apples_set

    ns = us_score + (1 if us_eat else 0)
    no = op_score + (1 if op_eat else 0)

    if us_alive:
        nb_us = (oh,) + our_body
        if not us_eat:
            nb_us = nb_us[:-1]
    else:
        nb_us = (oh,) + our_body

    if op_alive:
        nb_op = (eh,) + opp_body
        if not op_eat:
            nb_op = nb_op[:-1]
    else:
        nb_op = (eh,) + opp_body

    if us_eat:
        apples_set.discard(oh)
    if op_eat:
        apples_set.discard(eh)

    if us_alive and op_alive and oh == eh:
        us_alive = False
        op_alive = False

    if us_alive and oh in nb_us[1:]:
        us_alive = False
    if op_alive and eh in nb_op[1:]:
        op_alive = False

    if us_alive and oh in nb_op[1:]:
        us_alive = False
    if op_alive and eh in nb_us[1:]:
        op_alive = False

    term = terminal_value(us_alive, op_alive, ns, no)
    nt = turn + 1

    if term is None:
        if ns >= target and no >= target:
            if ns > no:
                term = WIN
            elif ns < no:
                term = -WIN
            else:
                term = -2000.0
        elif ns >= target:
            term = WIN
        elif no >= target:
            term = -WIN
        elif nt >= max_turns:
            if ns > no:
                term = 0.65 * WIN + 5000.0 * (ns - no)
            elif ns < no:
                term = -0.65 * WIN + 5000.0 * (ns - no)
            else:
                term = -1500.0

    return (nb_us, nb_op, tuple(sorted(apples_set)), ns, no, nt, max_turns, target), term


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


def reachable_count(start, blocked, w, h, cap=10_000):
    if not in_bounds(start, w, h) or start in blocked:
        return 0
    q = deque([start])
    seen = {start}
    while q and len(seen) < cap:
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
    if not in_bounds(start, w, h) or not in_bounds(goal, w, h):
        return False
    blocked = set(blocked)
    blocked.discard(start)
    blocked.discard(goal)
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


def liberties(head, body, opp_body, w, h):
    blocked = set(body[1:-1]) | set(opp_body[:-1])
    c = 0
    for d in DIRS.values():
        np = addp(head, d)
        if in_bounds(np, w, h) and np not in blocked:
            c += 1
    return c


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
        np = addp(head, d)
        if in_bounds(np, w, h) and np not in blocked:
            out.add(np)
    return out


def late_lead(us_score, op_score, turn, max_turns):
    return (max_turns - turn) <= 25 and (us_score - op_score) >= 4


def evaluate(pos, w, h):
    our_body, opp_body, apples, us_score, op_score, turn, max_turns, target = pos
    us_head = our_body[0]
    op_head = opp_body[0]
    diff = us_score - op_score
    turns_left = max(1, max_turns - turn)
    lead_guard = late_lead(us_score, op_score, turn, max_turns)

    blocked = set(our_body[1:-1]) | set(opp_body[1:-1])
    blocked.discard(us_head)
    blocked.discard(op_head)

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

    us_lib = liberties(us_head, our_body, opp_body, w, h)
    op_lib = liberties(op_head, opp_body, our_body, w, h)

    # Apple race: revised to be much stronger when behind or in early/midgame.
    food = 0.0
    best_us = 99
    best_op = 99
    safe_food = 0.0
    contested_risk = 0.0
    if apples:
        for a in apples:
            au = du.get(a)
            ao = do.get(a)
            if au is not None:
                best_us = min(best_us, au)
            if ao is not None:
                best_op = min(best_op, ao)

            if au is not None:
                # Direct pull to nearby apples.
                base = 210.0 if diff < 0 else (145.0 if diff == 0 else 90.0)
                if turn < 55:
                    base *= 1.30
                food += base / (1.0 + au)
                if au == 1:
                    food += 420.0 if diff < 0 else 290.0
                if au == 2 and diff < 0:
                    food += 130.0

            if ao is not None:
                # Deny opponent food, but less than our own chase when behind.
                food -= (125.0 if diff < 0 else 155.0) / (1.0 + ao)
                if ao == 1:
                    food -= 240.0

            if au is not None and ao is not None:
                if au < ao:
                    food += (390.0 if diff < 0 else 260.0) / (1.0 + au)
                    if au + 1 < ao:
                        food += 125.0
                elif au == ao:
                    # If behind, tied races are acceptable/aggressive; if ahead,
                    # do not invite head-on coin flips.
                    food += (95.0 if diff < 0 else (-75.0 if diff > 0 else 15.0)) / (1.0 + au)
                else:
                    food -= (260.0 if diff <= 0 else 330.0) / (1.0 + ao)
            elif au is not None and ao is None:
                safe_food += 280.0 / (1.0 + au)
            elif ao is not None and au is None:
                food -= 165.0 / (1.0 + ao)

            if lead_guard and au is not None and ao is not None and au <= 3 and ao <= au + 2:
                contested_risk += (4 - au) * 145.0

        if best_us < 99 or best_op < 99:
            race_w = 110.0
            if diff < 0:
                race_w += min(145.0, 46.0 * (-diff))
            if turn < 50:
                race_w += 45.0
            if turns_left <= 30:
                race_w += 35.0
            food += race_w * (best_op - best_us)

            if diff < 0 and best_us < 99:
                food += max(0.0, 520.0 - 95.0 * best_us)
            elif diff == 0 and best_us < 99:
                food += max(0.0, 260.0 - 48.0 * best_us)
            elif diff > 0 and best_us < 99:
                food += max(0.0, 130.0 - 24.0 * best_us)

    if lead_guard:
        food = 0.12 * food + safe_food - contested_risk
    else:
        food += safe_food

    # Trap / self-safety.
    trap = 0.0
    if our_space <= len(our_body) + 2:
        trap -= 290.0 * (len(our_body) + 3 - our_space)
    if opp_space <= len(opp_body) + 2:
        trap += 215.0 * (len(opp_body) + 3 - opp_space)

    solid_us = set(our_body[1:]) | set(opp_body[1:-1])
    tail_ok = path_exists(us_head, our_body[-1], solid_us, w, h) if len(our_body) > 3 else True
    if not tail_ok:
        trap -= 420.0
        if our_space < len(our_body) + 12:
            trap -= 75.0 * (len(our_body) + 12 - our_space)

    solid_op = set(opp_body[1:]) | set(our_body[1:-1])
    op_tail_ok = path_exists(op_head, opp_body[-1], solid_op, w, h) if len(opp_body) > 3 else True
    if not op_tail_ok:
        trap += 250.0
        if opp_space < len(opp_body) + 12:
            trap += 55.0 * (len(opp_body) + 12 - opp_space)

    comp_block = set(our_body[1:-1]) | set(opp_body[1:-1])
    us_comp, us_edges, us_dead = component_stats(us_head, comp_block, w, h)
    op_comp, op_edges, op_dead = component_stats(op_head, comp_block, w, h)
    trap += 0.33 * us_edges - 12.0 * us_dead
    trap -= 0.25 * op_edges - 8.5 * op_dead
    if us_comp and us_comp < len(our_body) + 5:
        trap -= 48.0 * (len(our_body) + 5 - us_comp)
    if op_comp and op_comp < len(opp_body) + 5:
        trap += 34.0 * (len(opp_body) + 5 - op_comp)

    # Head interaction.
    head_dist = manhattan(us_head, op_head)
    local_block = set(our_body[1:-1]) | set(opp_body[1:-1])
    us_targs = open_neighbors(us_head, local_block, w, h)
    op_targs = open_neighbors(op_head, local_block, w, h)
    common = len(us_targs & op_targs)

    head_val = 0.0
    if head_dist <= 3:
        if common:
            if diff < 0:
                # Still avoid equal-head collisions while behind, but not enough
                # to abandon all apple racing.
                head_val -= 430.0 * common
            elif diff == 0:
                head_val -= 180.0 * common
            else:
                head_val += 45.0 * common
        if head_dist == 1:
            head_val -= 155.0 if diff <= 0 else 75.0
    if lead_guard:
        head_val -= 420.0 * common
        if head_dist <= 5:
            head_val -= 155.0 * (6 - head_dist)

    # General board preference.
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    center = -1.55 * (abs(us_head[0] - cx) + abs(us_head[1] - cy))
    center += 0.90 * (abs(op_head[0] - cx) + abs(op_head[1] - cy))

    choke = 0.0
    if us_lib == 0:
        choke -= 1000.0
    elif us_lib == 1:
        choke -= 260.0
    elif us_lib >= 3:
        choke += 45.0
    if op_lib == 0:
        choke += 770.0
    elif op_lib == 1:
        choke += 165.0

    score_w = 1220.0
    if turns_left <= 35:
        score_w += 9.0 * (35 - turns_left)
    if diff < 0 and turn < 65:
        # Do not let the static score deficit suppress active apple racing.
        score_w *= 0.90

    terr_w = 4.7 if diff < 0 else 5.7
    space_w = 1.45 if diff < 0 else 2.15
    if lead_guard:
        terr_w = 7.4
        space_w = 4.2

    guard = 0.0
    if lead_guard:
        guard += 12.0 * our_space + 6.0 * (our_terr - opp_terr)
        guard += 105.0 * us_lib
        if tail_ok:
            guard += 450.0
        else:
            guard -= 950.0
        if our_space < len(our_body) + 16:
            guard -= 80.0 * (len(our_body) + 16 - our_space)
        edge_margin = min(us_head[0], w - 1 - us_head[0], us_head[1], h - 1 - us_head[1])
        guard += 26.0 * edge_margin

    return (
        score_w * diff
        + 18.0 * (len(our_body) - len(opp_body))
        + terr_w * (our_terr - opp_terr)
        + space_w * (our_space - opp_space)
        + 0.65 * contested
        + food
        + 34.0 * (us_lib - op_lib)
        + trap
        + head_val
        + choke
        + center
        + guard
        + 0.24 * turns_left * diff
    )


def _extract_move_strings(obj):
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            lk = str(k).lower()
            if lk in ("opponent_moves", "opponent", "opp_moves", "moves_opponent"):
                if isinstance(v, str):
                    out.append(v)
                elif isinstance(v, list):
                    s = "".join(str(x)[0].upper() for x in v if str(x))
                    if s:
                        out.append(s)
            else:
                out.extend(_extract_move_strings(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(_extract_move_strings(v))
    return out


def load_series_opponent_sequences():
    global _SERIES_CACHE
    if _SERIES_CACHE is not None:
        return _SERIES_CACHE
    seqs = []
    try:
        if os.path.exists("series_history.json"):
            with open("series_history.json", "r", encoding="utf-8") as f:
                data = json.load(f)
            trans = {"U": "UP", "D": "DOWN", "L": "LEFT", "R": "RIGHT"}
            for s in _extract_move_strings(data):
                if isinstance(s, str) and all(ch.upper() in trans for ch in s.strip() if not ch.isspace()):
                    cur = [trans[ch.upper()] for ch in s.strip() if ch.upper() in trans]
                    if cur:
                        seqs.append(cur)
    except Exception:
        pass
    _SERIES_CACHE = seqs
    return seqs


def build_opp_prior(state):
    prior = {m: 0.0 for m in DIR_NAMES}
    hist = state.get("move_history") or []
    turn = int(state.get("turn", len(hist) or 0))

    if hist:
        weight = 1.0
        for rec in reversed(hist[-18:]):
            m = rec.get("opponent")
            if m in prior:
                prior[m] += 7.5 * weight
            weight *= 0.82

        last = hist[-1].get("opponent")
        if last in prior:
            prior[last] += 48.0
            streak = 0
            for rec in reversed(hist):
                if rec.get("opponent") == last:
                    streak += 1
                else:
                    break
            prior[last] += min(60.0, 13.0 * max(0, streak - 1))
            prior[OPPOSITE[last]] -= 24.0

    try:
        seqs = load_series_opponent_sequences()
        opp_hist = [r.get("opponent") for r in hist if r.get("opponent") in DIRS]
        for seq in seqs:
            if 0 <= turn < len(seq) and seq[turn] in prior:
                prior[seq[turn]] += 3.0
            max_k = min(6, len(opp_hist))
            for k in range(max_k, 1, -1):
                suf = opp_hist[-k:]
                for i in range(0, max(0, len(seq) - k)):
                    if seq[i:i + k] == suf and i + k < len(seq):
                        prior[seq[i + k]] += 1.6 * k
                break
    except Exception:
        pass

    return prior


class Searcher:
    def __init__(self, w, h, opp_prior, score_diff, turn, max_turns):
        self.w = w
        self.h = h
        self.opp_prior = opp_prior
        self.score_diff = score_diff
        self.turn = turn
        self.max_turns = max_turns
        self.lead_guard = (max_turns - turn) <= 25 and score_diff >= 4
        self.start = time.perf_counter()
        self.deadline = self.start + TIME_LIMIT
        self.nodes = 0
        self.eval_cache = {}
        self.memo = {}
        self.pred_cache = {}

    def check_time(self):
        self.nodes += 1
        if (self.nodes & 255) == 0 and time.perf_counter() > self.deadline:
            raise TimeoutSearch()

    def eval(self, pos):
        v = self.eval_cache.get(pos)
        if v is None:
            v = evaluate(pos, self.w, self.h)
            self.eval_cache[pos] = v
        return v

    def one(self, pos, um, om):
        npos, term = simulate(pos, um, om, self.w, self.h)
        return term if term is not None else self.eval(npos)

    def predicted_opp_weights(self, pos):
        got = self.pred_cache.get(pos)
        if got is not None:
            return got

        # Opponent prediction: combine adversarial intent with its own apple /
        # safety evaluation.  These weights guide expectation; they are never
        # treated as certainty.
        scores = {}
        for om in DIR_NAMES:
            vals = [self.one(pos, um, om) for um in DIR_NAMES]
            mx = max(vals)
            avg = sum(vals) / 4.0
            mn = min(vals)
            scores[om] = -0.52 * mx - 0.38 * avg - 0.10 * mn + self.opp_prior.get(om, 0.0)

        m = max(scores.values())
        scale = 430.0
        raw = {}
        total = 0.0
        for om, s in scores.items():
            x = math.exp(max(-40.0, min(40.0, (s - m) / scale)))
            raw[om] = x
            total += x
        if total <= 0:
            weights = {om: 0.25 for om in DIR_NAMES}
        else:
            weights = {om: raw[om] / total for om in DIR_NAMES}
        self.pred_cache[pos] = weights
        return weights

    def risk_weights(self, pos=None):
        turns_left = max(1, self.max_turns - self.turn)
        if self.lead_guard:
            return 0.93, 0.05, 0.02  # worst, expected, avg
        if self.score_diff < 0:
            # Revision core: while behind, do not let remote worst-case lines
            # dominate every decision. Keep a meaningful worst-case component
            # for collision safety, but emphasize likely opponent behavior.
            if self.turn < 65:
                return 0.42, 0.48, 0.10
            return 0.52, 0.38, 0.10
        if self.score_diff == 0:
            return 0.58, 0.32, 0.10
        if turns_left <= 30:
            return 0.78, 0.16, 0.06
        return 0.68, 0.24, 0.08

    def aggregate(self, pos, vals_by_om):
        pred = self.predicted_opp_weights(pos)
        worst = min(vals_by_om.values())
        avg = sum(vals_by_om.values()) / 4.0
        expv = sum(pred.get(om, 0.25) * v for om, v in vals_by_om.items())
        ww, ew, aw = self.risk_weights(pos)
        return ww * worst + ew * expv + aw * avg, worst, expv, avg

    def ordered_us(self, pos):
        arr = []
        for um in DIR_NAMES:
            vals = {om: self.one(pos, um, om) for om in DIR_NAMES}
            agg, worst, expv, avg = self.aggregate(pos, vals)
            arr.append((agg, worst, expv, avg, um))
        arr.sort(reverse=True)
        return [x[-1] for x in arr]

    def ordered_opp(self, pos, um):
        # Search likely/harmful opponent moves first.
        pred = self.predicted_opp_weights(pos)
        arr = []
        for om in DIR_NAMES:
            v = self.one(pos, um, om)
            arr.append((v - 120.0 * pred.get(om, 0.25) - 0.04 * self.opp_prior.get(om, 0.0), om))
        arr.sort()
        return [om for _, om in arr]

    def search(self, pos, depth, alpha=-math.inf, beta=math.inf):
        self.check_time()
        if depth <= 0:
            return self.eval(pos)

        key = (depth, pos)
        got = self.memo.get(key)
        if got is not None:
            return got

        best = -math.inf
        for um in self.ordered_us(pos):
            vals = {}
            for om in self.ordered_opp(pos, um):
                npos, term = simulate(pos, um, om, self.w, self.h)
                if term is not None:
                    val = term
                else:
                    val = self.search(npos, depth - 1, alpha, beta)
                vals[om] = val

                # Conservative pruning only; expectation means we cannot prune
                # as aggressively as pure minimax.
                if val < -0.9 * WIN and best > 0.5 * WIN:
                    break

            # Fill any skipped opponent moves with one-ply values.
            if len(vals) < 4:
                for om in DIR_NAMES:
                    if om not in vals:
                        vals[om] = self.one(pos, um, om)

            agg, worst, expv, avg = self.aggregate(pos, vals)

            # Never choose a line whose immediate/deeper worst is a certain
            # death if another non-death line is comparable.
            if worst < -0.9 * WIN:
                agg -= 85_000.0

            if agg > best:
                best = agg
            if best > alpha:
                alpha = best
            if alpha >= beta and self.lead_guard:
                break

        self.memo[key] = best
        return best

    def root(self, pos, depth):
        best_move = None
        best_eff = -math.inf
        best_worst = -math.inf
        best_exp = -math.inf

        root_order = self.ordered_us(pos)
        for um in root_order:
            vals = {}
            immediate_death_count = 0
            for om in self.ordered_opp(pos, um):
                npos, term = simulate(pos, um, om, self.w, self.h)
                if term is not None:
                    val = term
                else:
                    val = self.search(npos, depth - 1)
                vals[om] = val
                if val < -0.9 * WIN:
                    immediate_death_count += 1

            agg, worst, expv, avg = self.aggregate(pos, vals)

            # Root-level safety brake.  Behind we may accept risk, but not
            # casual instant death in multiple opponent replies.
            if immediate_death_count >= 2:
                agg -= 150_000.0
            elif immediate_death_count == 1:
                agg -= 45_000.0 if self.score_diff < 0 and not self.lead_guard else 120_000.0

            if best_move is None:
                choose = True
            else:
                # Behind: prefer higher expectation if worst-case is not
                # catastrophically worse. Ahead/late: prefer worst-case.
                if self.lead_guard:
                    choose = (worst > best_worst + 40.0) or (
                        abs(worst - best_worst) <= 40.0 and agg > best_eff
                    )
                elif self.score_diff < 0:
                    choose = (agg > best_eff + 1e-9) or (
                        abs(agg - best_eff) <= 1e-9 and expv > best_exp
                    )
                else:
                    choose = (agg > best_eff + 1e-9) or (
                        abs(agg - best_eff) <= 1e-9 and worst > best_worst
                    )

            if choose:
                best_move = um
                best_eff = agg
                best_worst = worst
                best_exp = expv

        return best_move or "UP", best_eff


def fallback_move(pos, w, h, opp_prior):
    our_body, opp_body, apples, us_score, op_score, turn, max_turns, target = pos
    diff = us_score - op_score
    lead_guard = late_lead(us_score, op_score, turn, max_turns)

    # Opponent prediction by one-ply harm.
    opp_scores = {}
    for om in DIR_NAMES:
        vals = []
        for um in DIR_NAMES:
            npos, term = simulate(pos, um, om, w, h)
            vals.append(term if term is not None else evaluate(npos, w, h))
        opp_scores[om] = -0.55 * max(vals) - 0.35 * (sum(vals) / 4.0) - 0.10 * min(vals) + opp_prior.get(om, 0.0)

    m = max(opp_scores.values())
    raw = {om: math.exp(max(-35.0, min(35.0, (s - m) / 430.0))) for om, s in opp_scores.items()}
    total = sum(raw.values()) or 1.0
    pred = {om: raw[om] / total for om in DIR_NAMES}

    best_m = "UP"
    best_v = -math.inf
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

        if lead_guard:
            val = 0.94 * worst + 0.04 * expv + 0.02 * avg
        elif diff < 0:
            val = 0.40 * worst + 0.50 * expv + 0.10 * avg
        elif diff == 0:
            val = 0.58 * worst + 0.32 * expv + 0.10 * avg
        else:
            val = 0.70 * worst + 0.22 * expv + 0.08 * avg

        if worst < -0.9 * WIN:
            val -= 55_000.0

        if val > best_v or (abs(val - best_v) <= 1e-9 and worst > best_worst):
            best_v = val
            best_worst = worst
            best_m = um

    return best_m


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
        best_score = -10**9
        for m, d in DIRS.items():
            np = addp(head, d)
            if not in_bounds(np, w, h) or np in blocked:
                continue
            score = 0
            if np in apples:
                score += 500
            score += 9 * reachable_count(np, blocked | {head}, w, h)
            if apples:
                score += max(0, 120 - 18 * min(manhattan(np, a) for a in apples))
            if len(body) > 3 and path_exists(np, body[-1], set(body[1:]) | set(opp_body[1:-1]), w, h):
                score += 160
            score += 8 * min(np[0], w - 1 - np[0], np[1], h - 1 - np[1])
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

        best = fallback_move(pos, w, h, opp_prior)

        searcher = Searcher(
            w,
            h,
            opp_prior=opp_prior,
            score_diff=us_score - op_score,
            turn=turn,
            max_turns=max_turns,
        )

        # Behind/early: depth 5-6 usually enough and expectation matters.
        # Late lead: depth maximin-ish.
        max_depth = 7
        for depth in range(1, max_depth + 1):
            try:
                mv, val = searcher.root(pos, depth)
                if mv in DIRS:
                    best = mv
                if time.perf_counter() > searcher.deadline:
                    break
            except TimeoutSearch:
                break

        if searcher.lead_guard:
            note = "late-lead-maxsafe"
        elif us_score < op_score:
            note = "behind-apple-race-predictive"
        else:
            note = "predictive-balanced-search"
        return {"move": best, "revise": False, "note": note}
    except Exception:
        return emergency_move_from_state(state)
