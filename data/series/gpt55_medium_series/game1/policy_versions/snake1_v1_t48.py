# policy.py
# SnakeDuel policy: adversarial search with stronger corridor/tail safety and
# light opponent-prediction/history bias.  Python 3.12 standard library only.

from collections import deque
import time
import math

DIRS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}
DIR_NAMES = ("UP", "DOWN", "LEFT", "RIGHT")
OPPOSITE = {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"}

WIN = 1_000_000.0
TIME_LIMIT = 1.68  # margin under the 2s compute limit


class TimeoutSearch(Exception):
    pass


def addp(p, d):
    return (p[0] + d[0], p[1] + d[1])


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def in_bounds(p, w, h):
    return 0 <= p[0] < w and 0 <= p[1] < h


def norm_apples(apples):
    return tuple(sorted((int(a[0]), int(a[1])) for a in apples))


def body_tuple(body):
    return tuple((int(p[0]), int(p[1])) for p in body)


def result_value(us_alive, op_alive, us_score, op_score):
    """Terminal utility from our perspective."""
    if us_alive and not op_alive:
        return WIN + 5000.0 * (us_score - op_score)
    if op_alive and not us_alive:
        return -WIN + 5000.0 * (us_score - op_score)
    if not us_alive and not op_alive:
        if us_score > op_score:
            return WIN * 0.82 + 5000.0 * (us_score - op_score)
        if us_score < op_score:
            return -WIN * 0.82 + 5000.0 * (us_score - op_score)
        # A mutual-death draw is usually worse than continuing unless clearly forced.
        return -2500.0
    return None


def simulate(pos, our_move, opp_move, w, h):
    """
    pos = (our_body, opp_body, apples, our_score, opp_score, turn, max_turns, target)
    Returns (new_pos, terminal_value_or_None).
    Apples are only the currently known apples; future respawns are unknowable.
    """
    our_body, opp_body, apples, us_score, op_score, turn, max_turns, target = pos
    apples_set = set(apples)

    oh = addp(our_body[0], DIRS[our_move])
    eh = addp(opp_body[0], DIRS[opp_move])

    us_alive = in_bounds(oh, w, h)
    op_alive = in_bounds(eh, w, h)

    us_eat = us_alive and oh in apples_set
    op_eat = op_alive and eh in apples_set

    new_us_score = us_score + (1 if us_eat else 0)
    new_op_score = op_score + (1 if op_eat else 0)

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
    new_apples = tuple(sorted(apples_set))

    # Collision checks after movement and tail-vacating.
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

    term = result_value(us_alive, op_alive, new_us_score, new_op_score)
    new_turn = turn + 1

    if term is None:
        if new_us_score >= target and new_op_score >= target:
            if new_us_score > new_op_score:
                term = WIN
            elif new_us_score < new_op_score:
                term = -WIN
            else:
                term = -2000.0
        elif new_us_score >= target:
            term = WIN
        elif new_op_score >= target:
            term = -WIN
        elif new_turn >= max_turns:
            if new_us_score > new_op_score:
                term = WIN * 0.65 + 5000.0 * (new_us_score - new_op_score)
            elif new_us_score < new_op_score:
                term = -WIN * 0.65 + 5000.0 * (new_us_score - new_op_score)
            else:
                term = -1500.0

    return (nb_us, nb_op, new_apples, new_us_score, new_op_score, new_turn, max_turns, target), term


def multi_source_dist(starts, blocked, w, h):
    dist = {}
    q = deque()
    for s in starts:
        if in_bounds(s, w, h) and s not in blocked and s not in dist:
            dist[s] = 0
            q.append(s)
    while q:
        p = q.popleft()
        nd = dist[p] + 1
        for d in DIRS.values():
            np = (p[0] + d[0], p[1] + d[1])
            if 0 <= np[0] < w and 0 <= np[1] < h and np not in blocked and np not in dist:
                dist[np] = nd
                q.append(np)
    return dist


def reachable_count(start, blocked, w, h, limit=10_000):
    if not in_bounds(start, w, h) or start in blocked:
        return 0
    seen = {start}
    q = deque([start])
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


def count_liberties(head, body, opp_body, w, h):
    # Own neck/body interiors and opponent non-vacating cells are solid.
    blocked = set(body[1:-1]) | set(opp_body[:-1])
    c = 0
    for d in DIRS.values():
        np = addp(head, d)
        if in_bounds(np, w, h) and np not in blocked:
            c += 1
    return c


def open_neighbors(head, blocked, w, h):
    out = []
    for d in DIRS.values():
        np = addp(head, d)
        if in_bounds(np, w, h) and np not in blocked:
            out.append(np)
    return out


def component_stats(start, blocked, w, h):
    """Return (size, edge_count_sum, low_lib_cells)."""
    if not in_bounds(start, w, h) or start in blocked:
        return (0, 0, 0)
    seen = {start}
    q = deque([start])
    edge_sum = 0
    low_lib = 0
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
            low_lib += 1
    return (len(seen), edge_sum, low_lib)


def legal_static_moves(body, other_body, w, h):
    """Cheap legal-ish moves ignoring simultaneous head-head effects."""
    head = body[0]
    blocked = set(body[1:-1]) | set(other_body[:-1])
    out = []
    for m, d in DIRS.items():
        np = addp(head, d)
        if in_bounds(np, w, h) and np not in blocked:
            out.append(m)
    return out


def evaluate(pos, w, h):
    our_body, opp_body, apples, us_score, op_score, turn, max_turns, target = pos
    us_head = our_body[0]
    op_head = opp_body[0]

    score_diff = us_score - op_score
    length_diff = len(our_body) - len(opp_body)

    # For territory/pathing, allow both tails to vacate but keep body interiors solid.
    blocked = set(our_body[1:-1]) | set(opp_body[1:-1])
    blocked.discard(us_head)
    blocked.discard(op_head)

    du = multi_source_dist([us_head], blocked - {us_head}, w, h)
    do = multi_source_dist([op_head], blocked - {op_head}, w, h)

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

    our_space = len(du)
    opp_space = len(do)

    # Food race on known apples.
    food_val = 0.0
    if apples:
        best_us = 99
        best_op = 99
        apple_control = 0.0
        for a in apples:
            au = du.get(a)
            ao = do.get(a)
            if au is not None:
                best_us = min(best_us, au)
            if ao is not None:
                best_op = min(best_op, ao)
            if au is not None or ao is not None:
                if ao is None:
                    apple_control += 1.2
                elif au is None:
                    apple_control -= 1.2
                elif au < ao:
                    apple_control += 1.0 / (1 + au)
                elif ao < au:
                    apple_control -= 1.0 / (1 + ao)
                else:
                    if score_diff > 0:
                        apple_control += 0.04
                    elif score_diff == 0:
                        apple_control -= 0.02
                    else:
                        apple_control -= 0.10
        if best_us < 99 or best_op < 99:
            food_val += 34.0 * (best_op - best_us)
        food_val += 82.0 * apple_control

    us_lib = count_liberties(us_head, our_body, opp_body, w, h)
    op_lib = count_liberties(op_head, opp_body, our_body, w, h)
    lib_diff = us_lib - op_lib

    # Trap/tail-connectivity heuristics. These are intentionally strong because
    # most losses in long snakes come from forced corridors, not one-ply blunders.
    trap_val = 0.0
    if our_space <= len(our_body) + 2:
        trap_val -= 255.0 * (len(our_body) + 3 - our_space)
    if opp_space <= len(opp_body) + 2:
        trap_val += 205.0 * (len(opp_body) + 3 - opp_space)

    solid_for_us = set(our_body[1:]) | set(opp_body[1:-1])
    tail_reach_us = path_exists(us_head, our_body[-1], solid_for_us, w, h) if len(our_body) > 3 else True
    us_tail_dist = du.get(our_body[-1])
    if len(our_body) > 3 and not tail_reach_us:
        trap_val -= max(0.0, 190.0 - 2.4 * our_space)
        if our_space < len(our_body) + 10:
            trap_val -= 70.0 * (len(our_body) + 10 - our_space)
    elif us_tail_dist is not None and our_space < len(our_body) + 12:
        # In cramped positions, being able to follow tail is worth more than greed.
        trap_val += max(0.0, 95.0 - 7.5 * us_tail_dist)

    solid_for_op = set(opp_body[1:]) | set(our_body[1:-1])
    tail_reach_op = path_exists(op_head, opp_body[-1], solid_for_op, w, h) if len(opp_body) > 3 else True
    op_tail_dist = do.get(opp_body[-1])
    if len(opp_body) > 3 and not tail_reach_op:
        trap_val += max(0.0, 145.0 - 2.1 * opp_space)
        if opp_space < len(opp_body) + 10:
            trap_val += 55.0 * (len(opp_body) + 10 - opp_space)
    elif op_tail_dist is not None and opp_space < len(opp_body) + 12:
        trap_val -= max(0.0, 75.0 - 6.0 * op_tail_dist)

    # Component shape: roomy branched components are safer than narrow corridors.
    comp_block = set(our_body[1:-1]) | set(opp_body[1:-1])
    us_comp_size, us_edge_sum, us_low = component_stats(us_head, comp_block, w, h)
    op_comp_size, op_edge_sum, op_low = component_stats(op_head, comp_block, w, h)
    if us_comp_size:
        trap_val += 0.36 * us_edge_sum - 12.5 * us_low
        if us_comp_size < len(our_body) + 5:
            trap_val -= 42.0 * (len(our_body) + 5 - us_comp_size)
    if op_comp_size:
        trap_val -= 0.26 * op_edge_sum - 8.8 * op_low
        if op_comp_size < len(opp_body) + 5:
            trap_val += 34.0 * (len(opp_body) + 5 - op_comp_size)

    # Head-on pressure. Common next cells are dangerous when not ahead.
    head_pressure = 0.0
    if manhattan(us_head, op_head) <= 3:
        local_block = set(our_body[1:-1]) | set(opp_body[1:-1])
        us_targets = set(open_neighbors(us_head, local_block, w, h))
        op_targets = set(open_neighbors(op_head, local_block, w, h))
        common_targets = len(us_targets & op_targets)
        if common_targets:
            if score_diff < 0:
                head_pressure -= 665.0 * common_targets
            elif score_diff == 0:
                head_pressure -= 155.0 * common_targets
            else:
                head_pressure += 62.0 * common_targets

        # If adjacent, avoid allowing opponent to choose a draw/kill unless our
        # score makes mutual death acceptable.
        if manhattan(us_head, op_head) == 1 and score_diff <= 0:
            head_pressure -= 120.0

    # Weak center preference; do not overcommit to walls without compensation.
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    center = -2.0 * (abs(us_head[0] - cx) + abs(us_head[1] - cy))
    center += 1.35 * (abs(op_head[0] - cx) + abs(op_head[1] - cy))

    # Immediate choke geometry.
    choke = 0.0
    if us_lib == 0:
        choke -= 950.0
    elif us_lib == 1:
        choke -= 220.0
    if op_lib == 0:
        choke += 735.0
    elif op_lib == 1:
        choke += 155.0

    turns_left = max(1, max_turns - turn)
    late = 1.0 + (turn / max(1, max_turns)) * 0.70
    chase = 1.0 + max(0, -score_diff) * 0.15
    protect = 1.0 + max(0, score_diff) * 0.05

    # In the last stretch while ahead, survival/territory matters more; while
    # behind, known apple races matter more.
    late_survival = 1.0
    if turns_left <= 25 and score_diff > 0:
        late_survival += min(0.55, 0.035 * score_diff + 0.012 * (25 - turns_left))
    if turns_left <= 25 and score_diff < 0:
        chase += min(0.65, 0.035 * (-score_diff) + 0.015 * (25 - turns_left))

    return (
        1165.0 * score_diff
        + 18.0 * length_diff
        + late_survival
        * protect
        * late
        * (6.35 * (our_terr - opp_terr) + 2.35 * (our_space - opp_space) + 0.9 * contested)
        + chase * food_val
        + 30.0 * lib_diff
        + trap_val
        + head_pressure
        + choke
        + center
        + 0.24 * turns_left * score_diff
    )


def build_opp_prior(state):
    """Small history prior for opponent move prediction/order only, never a hard rule."""
    prior = {m: 0.0 for m in DIR_NAMES}
    hist = state.get("move_history") or []
    if not hist:
        return prior

    # Exponentially-weighted recent frequency.
    recent = hist[-18:]
    weight = 1.0
    for rec in reversed(recent):
        m = rec.get("opponent")
        if m in prior:
            prior[m] += 8.0 * weight
        weight *= 0.82

    last = hist[-1].get("opponent")
    if last in prior:
        prior[last] += 62.0
        # Models often continue down corridors; reinforce streak continuation.
        streak = 0
        for rec in reversed(hist):
            if rec.get("opponent") == last:
                streak += 1
            else:
                break
        prior[last] += min(85.0, 18.0 * max(0, streak - 1))
        prior[OPPOSITE[last]] -= 28.0

    # If it recently alternated, give a tiny bump to continuing the alternation.
    if len(hist) >= 3:
        a = hist[-1].get("opponent")
        b = hist[-2].get("opponent")
        c = hist[-3].get("opponent")
        if a in prior and b in prior and c in prior and a == c and a != b:
            prior[b] += 18.0

    return prior


class Searcher:
    def __init__(self, w, h, opp_prior=None, score_diff=0, turn=0, max_turns=100):
        self.w = w
        self.h = h
        self.start = time.perf_counter()
        self.deadline = self.start + TIME_LIMIT
        self.memo = {}
        self.eval_memo = {}
        self.nodes = 0
        self.opp_prior = opp_prior or {m: 0.0 for m in DIR_NAMES}
        self.score_diff = score_diff
        self.turn = turn
        self.max_turns = max_turns
        self.pred_cache = {}

    def check_time(self):
        self.nodes += 1
        if (self.nodes & 255) == 0 and time.perf_counter() > self.deadline:
            raise TimeoutSearch()

    def eval(self, pos):
        v = self.eval_memo.get(pos)
        if v is None:
            v = evaluate(pos, self.w, self.h)
            self.eval_memo[pos] = v
        return v

    def one_ply_value(self, pos, um, om):
        npos, term = simulate(pos, um, om, self.w, self.h)
        if term is not None:
            return term
        return self.eval(npos)

    def predicted_opp_weights(self, pos):
        """Predict opponent's simultaneous root move from one-ply robust scores + history."""
        got = self.pred_cache.get(pos)
        if got is not None:
            return got

        scores = {}
        for om in DIR_NAMES:
            vals = []
            for um in DIR_NAMES:
                vals.append(self.one_ply_value(pos, um, om))
            # Opponent wants low utility for us. Because its move is simultaneous,
            # a robust opponent dislikes moves where we have a very good reply.
            mx = max(vals)
            avg = sum(vals) / 4.0
            mn = min(vals)
            opp_score = -0.70 * mx - 0.22 * avg - 0.08 * mn + self.opp_prior.get(om, 0.0)
            scores[om] = opp_score

        # Softmax with scale matched to eval units; keep nonzero weight on all legal-ish moves.
        m = max(scores.values())
        scale = 520.0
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

    def ordered_moves_for_us(self, pos):
        pred = self.predicted_opp_weights(pos)
        vals = []
        for um in DIR_NAMES:
            worst = math.inf
            avg = 0.0
            pexp = 0.0
            for om in DIR_NAMES:
                v = self.one_ply_value(pos, um, om)
                worst = min(worst, v)
                avg += v
                pexp += pred.get(om, 0.25) * v
            vals.append((0.78 * worst + 0.12 * (avg / 4.0) + 0.10 * pexp, um))
        vals.sort(reverse=True)
        return [m for _, m in vals]

    def ordered_moves_for_opp(self, pos, um):
        vals = []
        for om in DIR_NAMES:
            # Value remains minimax; prior only improves move ordering.
            vals.append((self.one_ply_value(pos, um, om) - 0.04 * self.opp_prior.get(om, 0.0), om))
        vals.sort()
        return [m for _, m in vals]

    def minimax(self, pos, depth, alpha=-math.inf, beta=math.inf):
        self.check_time()
        if depth <= 0:
            return self.eval(pos)

        k = (depth, pos)
        got = self.memo.get(k)
        if got is not None:
            return got

        best = -math.inf
        beta_cut = False

        for um in self.ordered_moves_for_us(pos):
            worst = math.inf
            for om in self.ordered_moves_for_opp(pos, um):
                npos, term = simulate(pos, um, om, self.w, self.h)
                if term is not None:
                    val = term
                else:
                    val = self.minimax(npos, depth - 1, alpha, min(beta, worst))
                if val < worst:
                    worst = val
                if worst <= alpha:
                    break

            if worst > best:
                best = worst
            if best > alpha:
                alpha = best
            if alpha >= beta:
                beta_cut = True
                break

        if not beta_cut:
            self.memo[k] = best
        return best

    def root(self, pos, max_depth):
        best_move = None
        best_worst = -math.inf
        best_eff = -math.inf
        best_avg = -math.inf

        pred = self.predicted_opp_weights(pos)

        root_order = []
        for um in DIR_NAMES:
            worst = math.inf
            avg = 0.0
            pexp = 0.0
            for om in DIR_NAMES:
                npos, term = simulate(pos, um, om, self.w, self.h)
                val = term if term is not None else self.eval(npos)
                worst = min(worst, val)
                avg += val
                pexp += pred.get(om, 0.25) * val
            avg /= 4.0
            root_order.append((0.76 * worst + 0.13 * avg + 0.11 * pexp, worst, avg, pexp, um))
        root_order.sort(reverse=True)

        # Prediction is a tie-break/near-tie-break, not a license to ignore forced losses.
        turns_left = max(1, self.max_turns - self.turn)
        tolerance = 115.0
        if self.score_diff < 0:
            tolerance += min(260.0, 70.0 * (-self.score_diff))
        if turns_left <= 18 and self.score_diff < 0:
            tolerance += 120.0
        if self.score_diff > 0:
            tolerance *= 0.65

        for _, _, _, _, um in root_order:
            worst = math.inf
            avg = 0.0
            pexp = 0.0
            for om in self.ordered_moves_for_opp(pos, um):
                npos, term = simulate(pos, um, om, self.w, self.h)
                if term is not None:
                    val = term
                else:
                    val = self.minimax(npos, max_depth - 1, best_worst, worst)
                if val < worst:
                    worst = val
                avg += val
                pexp += pred.get(om, 0.25) * val
                if worst <= best_worst - tolerance:
                    break

            avg /= 4.0
            # Cap the predictive bonus so a slightly lower maximin line can be
            # chosen only when model/history evidence is meaningfully better.
            pred_bonus = max(-450.0, min(450.0, pexp - worst))
            blend = 0.055 if self.score_diff < 0 else 0.035
            eff = worst + blend * pred_bonus + 0.004 * avg

            if best_move is None:
                choose = True
            elif worst > best_worst + tolerance:
                choose = True
            elif worst < best_worst - tolerance:
                choose = False
            else:
                choose = eff > best_eff + 1e-9 or (abs(eff - best_eff) <= 1e-9 and avg > best_avg)

            if choose:
                best_move = um
                best_worst = worst
                best_eff = eff
                best_avg = avg

        return best_move, best_worst


def fallback_move(pos, w, h, opp_prior=None):
    """Fast robust one-ply maximin fallback with corridor-aware evaluation."""
    opp_prior = opp_prior or {m: 0.0 for m in DIR_NAMES}

    # Predict opponent one-ply move distribution cheaply.
    opp_scores = {}
    for om in DIR_NAMES:
        vals = []
        for um in DIR_NAMES:
            npos, term = simulate(pos, um, om, w, h)
            vals.append(term if term is not None else evaluate(npos, w, h))
        opp_scores[om] = -0.75 * max(vals) - 0.25 * (sum(vals) / 4.0) + opp_prior.get(om, 0.0)
    m = max(opp_scores.values())
    raw = {om: math.exp(max(-35.0, min(35.0, (s - m) / 520.0))) for om, s in opp_scores.items()}
    total = sum(raw.values()) or 1.0
    pred = {om: raw[om] / total for om in DIR_NAMES}

    best_m = "UP"
    best_v = -math.inf
    best_worst = -math.inf
    for um in DIR_NAMES:
        worst = math.inf
        avg = 0.0
        pexp = 0.0
        for om in DIR_NAMES:
            npos, term = simulate(pos, um, om, w, h)
            val = term if term is not None else evaluate(npos, w, h)
            worst = min(worst, val)
            avg += val
            pexp += pred.get(om, 0.25) * val
        avg /= 4.0
        v = 0.84 * worst + 0.08 * avg + 0.08 * pexp
        if v > best_v or (abs(v - best_v) <= 1e-9 and worst > best_worst):
            best_v = v
            best_worst = worst
            best_m = um
    return best_m


def emergency_move_from_state(state):
    """Last-resort legal-ish move if main logic raises unexpectedly."""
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
                score += 110
            score += 5 * min(np[0], w - 1 - np[0], np[1], h - 1 - np[1])
            score += 2 * reachable_count(np, blocked | {head}, w, h)
            if len(body) > 3 and path_exists(np, body[-1], set(body[1:]) | set(opp_body[1:-1]), w, h):
                score += 70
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

        # Always compute a robust fallback before deeper work.
        fallback = fallback_move(pos, w, h, opp_prior)
        best_completed = fallback

        searcher = Searcher(
            w,
            h,
            opp_prior=opp_prior,
            score_diff=us_score - op_score,
            turn=turn,
            max_turns=max_turns,
        )

        # Iterative deepening. The board is small, but eval is intentionally rich.
        max_try = 7
        for depth in range(1, max_try + 1):
            try:
                mv, val = searcher.root(pos, depth)
                if mv in DIRS:
                    best_completed = mv
                if time.perf_counter() > searcher.deadline:
                    break
            except TimeoutSearch:
                break

        return {"move": best_completed, "revise": False, "note": "adv-search+corridor+pred"}
    except Exception:
        return emergency_move_from_state(state)
