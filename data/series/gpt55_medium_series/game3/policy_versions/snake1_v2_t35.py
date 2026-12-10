# policy.py
# SnakeDuel game 3: safer, faster policy.
# Main change from previous revision: bounded-depth search with an internal
# deadline well below 2s, plus a strong one-ply fallback. No ctx.llm use.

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
TIME_LIMIT = 1.18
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
        return WIN + 6000.0 * diff
    if op_alive and not us_alive:
        return -WIN + 6000.0 * diff
    if not us_alive and not op_alive:
        if diff > 0:
            return 0.82 * WIN + 6000.0 * diff
        if diff < 0:
            return -0.82 * WIN + 6000.0 * diff
        return -2500.0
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
                term = 0.68 * WIN + 6000.0 * (ns - no)
            elif ns < no:
                term = -0.68 * WIN + 6000.0 * (ns - no)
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
        x, y = p
        for dx, dy in DIRS.values():
            np = (x + dx, y + dy)
            if 0 <= np[0] < w and 0 <= np[1] < h and np not in blocked and np not in dist:
                dist[np] = nd
                q.append(np)
    return dist


def reachable_count(start, blocked, w, h, cap=10000):
    if not in_bounds(start, w, h) or start in blocked:
        return 0
    q = deque([start])
    seen = {start}
    while q and len(seen) < cap:
        p = q.popleft()
        x, y = p
        for dx, dy in DIRS.values():
            np = (x + dx, y + dy)
            if 0 <= np[0] < w and 0 <= np[1] < h and np not in blocked and np not in seen:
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
        x, y = p
        for dx, dy in DIRS.values():
            np = (x + dx, y + dy)
            if np == goal:
                return True
            if 0 <= np[0] < w and 0 <= np[1] < h and np not in blocked and np not in seen:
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


def open_neighbors(head, blocked, w, h):
    out = set()
    for d in DIRS.values():
        np = addp(head, d)
        if in_bounds(np, w, h) and np not in blocked:
            out.add(np)
    return out


def late_lead(us_score, op_score, turn, max_turns):
    return (max_turns - turn) <= 25 and (us_score - op_score) >= 3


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

    our_terr = 0
    opp_terr = 0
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
                our_terr += 1
            elif a is None or b < a:
                opp_terr += 1
            else:
                contested += 1

    us_lib = liberties(us_head, our_body, opp_body, w, h)
    op_lib = liberties(op_head, opp_body, our_body, w, h)

    score_w = 1350.0
    if turns_left <= 35:
        score_w += 12.0 * (35 - turns_left)
    if diff < 0 and turn < 70:
        score_w *= 0.82

    val = score_w * diff
    val += 15.0 * (len(our_body) - len(opp_body))

    terr_w = 5.2 if diff >= 0 else 4.3
    space_w = 2.4 if diff >= 0 else 1.5
    if lead_guard:
        terr_w = 8.2
        space_w = 4.8
    val += terr_w * (our_terr - opp_terr)
    val += space_w * (our_space - opp_space)
    val += 0.45 * contested
    val += 42.0 * (us_lib - op_lib)

    # Apple racing.
    food = 0.0
    best_us = 99
    best_op = 99
    for a in apples:
        au = du.get(a)
        ao = do.get(a)
        if au is not None:
            best_us = min(best_us, au)
            base = 205.0 if diff < 0 else (120.0 if diff == 0 else 75.0)
            if turn < 60:
                base *= 1.20
            food += base / (1.0 + au)
            if au == 1:
                food += 300.0 if diff <= 0 else 170.0
        if ao is not None:
            best_op = min(best_op, ao)
            food -= (150.0 if diff >= 0 else 115.0) / (1.0 + ao)
            if ao == 1:
                food -= 210.0
        if au is not None and ao is not None:
            if au < ao:
                food += (310.0 if diff <= 0 else 190.0) / (1.0 + au)
                if au + 1 < ao:
                    food += 95.0
            elif au == ao:
                food += (45.0 if diff < 0 else (-95.0 if diff > 0 else -25.0)) / (1.0 + au)
            else:
                food -= (210.0 if diff <= 0 else 290.0) / (1.0 + ao)
        elif au is not None and ao is None:
            food += 235.0 / (1.0 + au)
        elif ao is not None and au is None:
            food -= 150.0 / (1.0 + ao)

    if best_us < 99 or best_op < 99:
        race_w = 105.0 + (45.0 if turn < 55 else 0.0)
        if diff < 0:
            race_w += min(145.0, 45.0 * (-diff))
        if turns_left <= 30:
            race_w += 40.0
        food += race_w * (best_op - best_us)
        if diff < 0 and best_us < 99:
            food += max(0.0, 500.0 - 90.0 * best_us)
        elif diff == 0 and best_us < 99:
            food += max(0.0, 240.0 - 45.0 * best_us)

    if lead_guard:
        food *= 0.35
    val += food

    # Self-trap and opponent-trap terms.
    if our_space <= len(our_body) + 2:
        val -= 360.0 * (len(our_body) + 3 - our_space)
    elif our_space < len(our_body) + 12:
        val -= 45.0 * (len(our_body) + 12 - our_space)

    if opp_space <= len(opp_body) + 2:
        val += 250.0 * (len(opp_body) + 3 - opp_space)

    if len(our_body) > 3:
        tail_ok = path_exists(us_head, our_body[-1], set(our_body[1:]) | set(opp_body[1:-1]), w, h)
        if tail_ok:
            val += 130.0
        else:
            val -= 500.0
            if our_space < len(our_body) + 15:
                val -= 65.0 * (len(our_body) + 15 - our_space)

    if len(opp_body) > 3:
        op_tail_ok = path_exists(op_head, opp_body[-1], set(opp_body[1:]) | set(our_body[1:-1]), w, h)
        if not op_tail_ok:
            val += 230.0

    # Head interaction.
    head_dist = manhattan(us_head, op_head)
    local_block = set(our_body[1:-1]) | set(opp_body[1:-1])
    us_targs = open_neighbors(us_head, local_block, w, h)
    op_targs = open_neighbors(op_head, local_block, w, h)
    common = len(us_targs & op_targs)

    if head_dist <= 4:
        if common:
            if diff < 0:
                val -= 320.0 * common
            elif diff == 0:
                val -= 210.0 * common
            else:
                val -= 95.0 * common
        if head_dist == 1:
            val -= 170.0 if diff <= 0 else 95.0

    if lead_guard:
        val -= 430.0 * common
        if head_dist <= 5:
            val -= 130.0 * (6 - head_dist)
        val += 110.0 * us_lib
        val += 11.0 * our_space
        edge_margin = min(us_head[0], w - 1 - us_head[0], us_head[1], h - 1 - us_head[1])
        val += 24.0 * edge_margin

    # Mild center preference.
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    val -= 1.5 * (abs(us_head[0] - cx) + abs(us_head[1] - cy))
    val += 0.8 * (abs(op_head[0] - cx) + abs(op_head[1] - cy))

    if us_lib == 0:
        val -= 900.0
    elif us_lib == 1:
        val -= 260.0
    elif us_lib >= 3:
        val += 45.0

    if op_lib == 0:
        val += 650.0
    elif op_lib == 1:
        val += 145.0

    val += 0.28 * turns_left * diff
    return val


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
                if isinstance(s, str):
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
        for rec in reversed(hist[-14:]):
            m = rec.get("opponent")
            if m in prior:
                prior[m] += 6.5 * weight
            weight *= 0.80

        last = hist[-1].get("opponent")
        if last in prior:
            prior[last] += 36.0
            streak = 0
            for rec in reversed(hist):
                if rec.get("opponent") == last:
                    streak += 1
                else:
                    break
            prior[last] += min(45.0, 10.0 * max(0, streak - 1))
            prior[OPPOSITE[last]] -= 20.0

    try:
        seqs = load_series_opponent_sequences()
        opp_hist = [r.get("opponent") for r in hist if r.get("opponent") in DIRS]
        for seq in seqs:
            if 0 <= turn < len(seq) and seq[turn] in prior:
                prior[seq[turn]] += 2.5
            max_k = min(5, len(opp_hist))
            for k in range(max_k, 1, -1):
                suf = opp_hist[-k:]
                matched = False
                for i in range(0, max(0, len(seq) - k)):
                    if seq[i:i + k] == suf and i + k < len(seq):
                        prior[seq[i + k]] += 1.2 * k
                        matched = True
                if matched:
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
        self.lead_guard = late_lead(score_diff, 0, turn, max_turns)
        self.start = time.perf_counter()
        self.deadline = self.start + TIME_LIMIT
        self.nodes = 0
        self.eval_cache = {}
        self.memo = {}
        self.pred_cache = {}

    def check_time(self):
        self.nodes += 1
        if (self.nodes & 127) == 0 and time.perf_counter() > self.deadline:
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

    def risk_weights(self):
        turns_left = max(1, self.max_turns - self.turn)
        if self.lead_guard:
            return 0.90, 0.08, 0.02
        if self.score_diff < 0:
            if self.turn < 68:
                return 0.44, 0.46, 0.10
            return 0.54, 0.36, 0.10
        if self.score_diff == 0:
            return 0.62, 0.28, 0.10
        if turns_left <= 30:
            return 0.80, 0.15, 0.05
        return 0.72, 0.20, 0.08

    def predicted_opp_weights(self, pos):
        got = self.pred_cache.get(pos)
        if got is not None:
            return got

        scores = {}
        for om in DIR_NAMES:
            vals = [self.one(pos, um, om) for um in DIR_NAMES]
            mx = max(vals)
            avg = sum(vals) / 4.0
            mn = min(vals)
            # More likely if bad for us, but avoid assuming pure minimax.
            scores[om] = -0.44 * mx - 0.42 * avg - 0.14 * mn + self.opp_prior.get(om, 0.0)

        m = max(scores.values())
        scale = 420.0
        raw = {}
        total = 0.0
        for om, s in scores.items():
            x = math.exp(max(-35.0, min(35.0, (s - m) / scale)))
            raw[om] = x
            total += x
        if total <= 0:
            weights = {om: 0.25 for om in DIR_NAMES}
        else:
            weights = {om: raw[om] / total for om in DIR_NAMES}
        self.pred_cache[pos] = weights
        return weights

    def aggregate(self, pos, vals_by_om):
        pred = self.predicted_opp_weights(pos)
        worst = min(vals_by_om.values())
        avg = sum(vals_by_om.values()) / 4.0
        expv = sum(pred.get(om, 0.25) * v for om, v in vals_by_om.items())
        ww, ew, aw = self.risk_weights()
        return ww * worst + ew * expv + aw * avg, worst, expv, avg

    def ordered_us(self, pos):
        arr = []
        for um in DIR_NAMES:
            vals = {om: self.one(pos, um, om) for om in DIR_NAMES}
            agg, worst, expv, avg = self.aggregate(pos, vals)
            arr.append((agg, worst, expv, um))
        arr.sort(reverse=True)
        return [x[-1] for x in arr]

    def ordered_opp(self, pos, um):
        pred = self.predicted_opp_weights(pos)
        arr = []
        for om in DIR_NAMES:
            v = self.one(pos, um, om)
            arr.append((v - 100.0 * pred.get(om, 0.25) - 0.03 * self.opp_prior.get(om, 0.0), om))
        arr.sort()
        return [om for _, om in arr]

    def value(self, pos, depth):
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
                    val = self.value(npos, depth - 1)
                vals[om] = val

            agg, worst, expv, avg = self.aggregate(pos, vals)
            if worst < -0.9 * WIN:
                agg -= 70000.0
            if agg > best:
                best = agg

        self.memo[key] = best
        return best

    def root(self, pos, depth):
        best_move = None
        best_eff = -math.inf
        best_worst = -math.inf
        best_exp = -math.inf

        for um in self.ordered_us(pos):
            vals = {}
            death_count = 0
            for om in self.ordered_opp(pos, um):
                npos, term = simulate(pos, um, om, self.w, self.h)
                if term is not None:
                    val = term
                else:
                    val = self.value(npos, depth - 1)
                vals[om] = val
                if val < -0.9 * WIN:
                    death_count += 1

            agg, worst, expv, avg = self.aggregate(pos, vals)

            if death_count >= 2:
                agg -= 160000.0
            elif death_count == 1:
                agg -= 50000.0 if self.score_diff < 0 and not self.lead_guard else 125000.0

            if best_move is None:
                choose = True
            elif self.lead_guard:
                choose = (worst > best_worst + 30.0) or (abs(worst - best_worst) <= 30.0 and agg > best_eff)
            elif self.score_diff < 0:
                choose = (agg > best_eff + 1e-9) or (abs(agg - best_eff) <= 1e-9 and expv > best_exp)
            else:
                choose = (agg > best_eff + 1e-9) or (abs(agg - best_eff) <= 1e-9 and worst > best_worst)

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

    opp_scores = {}
    for om in DIR_NAMES:
        vals = []
        for um in DIR_NAMES:
            npos, term = simulate(pos, um, om, w, h)
            vals.append(term if term is not None else evaluate(npos, w, h))
        opp_scores[om] = -0.48 * max(vals) - 0.38 * (sum(vals) / 4.0) - 0.14 * min(vals) + opp_prior.get(om, 0.0)

    m = max(opp_scores.values())
    raw = {om: math.exp(max(-35.0, min(35.0, (s - m) / 420.0))) for om, s in opp_scores.items()}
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
            val = 0.91 * worst + 0.07 * expv + 0.02 * avg
        elif diff < 0:
            val = 0.42 * worst + 0.48 * expv + 0.10 * avg
        elif diff == 0:
            val = 0.62 * worst + 0.28 * expv + 0.10 * avg
        else:
            val = 0.72 * worst + 0.20 * expv + 0.08 * avg

        if worst < -0.9 * WIN:
            val -= 60000.0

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
        best_score = -10**12

        for m, d in DIRS.items():
            np = addp(head, d)
            if not in_bounds(np, w, h) or np in blocked:
                continue

            score = 0.0
            if np in apples:
                score += 600.0
            score += 9.0 * reachable_count(np, blocked | {head}, w, h)
            if apples:
                score += max(0.0, 150.0 - 20.0 * min(manhattan(np, a) for a in apples))
            if len(body) > 3 and path_exists(np, body[-1], set(body[1:]) | set(opp_body[1:-1]), w, h):
                score += 170.0
            score += 7.0 * min(np[0], w - 1 - np[0], np[1], h - 1 - np[1])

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

        # Deliberately bounded: previous version timed out. Depth 4 is usually
        # enough on 10x10 and the internal deadline prevents repeating moves.
        max_depth = 4
        if max_turns - turn <= 20 or abs(us_score - op_score) >= 4:
            max_depth = 5

        for depth in range(1, max_depth + 1):
            try:
                mv, val = searcher.root(pos, depth)
                if mv in DIRS:
                    best = mv
                if time.perf_counter() > searcher.deadline:
                    break
            except TimeoutSearch:
                break

        if late_lead(us_score, op_score, turn, max_turns):
            note = "fast-safe-lead-search"
        elif us_score < op_score:
            note = "fast-predictive-catchup"
        else:
            note = "fast-balanced-search"

        return {"move": best, "revise": False, "note": note}
    except Exception:
        return emergency_move_from_state(state)
