# policy.py
# SnakeDuel policy: robust adversarial search with safety, territory, food-race,
# head-on/trap heuristics, and conservative exploitation tie-breaks.
# Python 3.12 standard library only.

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

WIN = 1_000_000.0
TIME_LIMIT = 1.72  # keep margin under 2s compute limit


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
        # A mutual-death draw is normally worse than continuing.
        return -2500.0
    return None


def simulate(pos, our_move, opp_move, w, h):
    """
    pos = (our_body, opp_body, apples, our_score, opp_score, turn, max_turns, target)
    Returns (new_pos, terminal_value_or_None)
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

    # Known apples only; future respawns are unknown to the search.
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
    # Immediate liberties; own tail and opponent tail may vacate, so don't fully block them.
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
    """Return (size, edge_count_sum, low_lib_cells). Small helper for trap evaluation."""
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


def evaluate(pos, w, h):
    our_body, opp_body, apples, us_score, op_score, turn, max_turns, target = pos
    us_head = our_body[0]
    op_head = opp_body[0]

    score_diff = us_score - op_score
    length_diff = len(our_body) - len(opp_body)

    # For territory/pathing, allow both tails to vacate but keep interiors solid.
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
                    # Tied apples are dangerous if behind/even because conflict may favor opponent.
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

    # Trap and tail-connectivity heuristics.
    trap_val = 0.0
    if our_space <= len(our_body) + 2:
        trap_val -= 235.0 * (len(our_body) + 3 - our_space)
    if opp_space <= len(opp_body) + 2:
        trap_val += 190.0 * (len(opp_body) + 3 - opp_space)

    solid_for_us = set(our_body[1:]) | set(opp_body[1:-1])
    if len(our_body) > 3 and not path_exists(us_head, our_body[-1], solid_for_us, w, h):
        trap_val -= max(0.0, 140.0 - 3.0 * our_space)

    solid_for_op = set(opp_body[1:]) | set(our_body[1:-1])
    if len(opp_body) > 3 and not path_exists(op_head, opp_body[-1], solid_for_op, w, h):
        trap_val += max(0.0, 110.0 - 2.5 * opp_space)

    # Component shape: roomy components with internal branching are safer than corridors.
    comp_block_us = set(our_body[1:-1]) | set(opp_body[1:-1])
    us_comp_size, us_edge_sum, us_low = component_stats(us_head, comp_block_us, w, h)
    op_comp_size, op_edge_sum, op_low = component_stats(op_head, comp_block_us, w, h)
    if us_comp_size:
        trap_val += 0.33 * us_edge_sum - 11.0 * us_low
    if op_comp_size:
        trap_val -= 0.24 * op_edge_sum - 8.0 * op_low

    # Head-on pressure. A common next target can be lethal/drawing.
    head_pressure = 0.0
    if manhattan(us_head, op_head) <= 2:
        local_block = set(our_body[1:-1]) | set(opp_body[1:-1])
        us_targets = set(open_neighbors(us_head, local_block, w, h))
        op_targets = set(open_neighbors(op_head, local_block, w, h))
        common_targets = len(us_targets & op_targets)
        if common_targets:
            if score_diff < 0:
                head_pressure -= 620.0 * common_targets
            elif score_diff == 0:
                head_pressure -= 135.0 * common_targets
            else:
                # If ahead, mutual death favors us, but survival/continued scoring is still preferred.
                head_pressure += 70.0 * common_targets

    # Weak center preference; avoid overcommitting to edges unless space/food says so.
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    center = -2.0 * (abs(us_head[0] - cx) + abs(us_head[1] - cy))
    center += 1.35 * (abs(op_head[0] - cx) + abs(op_head[1] - cy))

    # Dead-end immediate geometry.
    choke = 0.0
    if us_lib == 0:
        choke -= 900.0
    elif us_lib == 1:
        choke -= 190.0
    if op_lib == 0:
        choke += 700.0
    elif op_lib == 1:
        choke += 145.0

    turns_left = max(1, max_turns - turn)
    late = 1.0 + (turn / max(1, max_turns)) * 0.65
    chase = 1.0 + max(0, -score_diff) * 0.14
    protect = 1.0 + max(0, score_diff) * 0.04

    return (
        1160.0 * score_diff
        + 18.0 * length_diff
        + protect * late * (6.2 * (our_terr - opp_terr) + 2.25 * (our_space - opp_space) + 0.9 * contested)
        + chase * food_val
        + 29.0 * lib_diff
        + trap_val
        + head_pressure
        + choke
        + center
        + 0.24 * turns_left * score_diff
    )


class Searcher:
    def __init__(self, w, h):
        self.w = w
        self.h = h
        self.start = time.perf_counter()
        self.deadline = self.start + TIME_LIMIT
        self.memo = {}
        self.eval_memo = {}
        self.nodes = 0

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

    def ordered_moves_for_us(self, pos):
        vals = []
        for um in DIR_NAMES:
            worst = math.inf
            avg = 0.0
            for om in DIR_NAMES:
                v = self.one_ply_value(pos, um, om)
                worst = min(worst, v)
                avg += v
            vals.append((0.82 * worst + 0.18 * avg / 4.0, um))
        vals.sort(reverse=True)
        return [m for _, m in vals]

    def ordered_moves_for_opp(self, pos, um):
        vals = []
        for om in DIR_NAMES:
            vals.append((self.one_ply_value(pos, um, om), om))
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
        best_val = -math.inf
        best_avg = -math.inf

        root_order = []
        for um in DIR_NAMES:
            worst = math.inf
            avg = 0.0
            for om in DIR_NAMES:
                npos, term = simulate(pos, um, om, self.w, self.h)
                val = term if term is not None else self.eval(npos)
                worst = min(worst, val)
                avg += val
            avg /= 4.0
            root_order.append((0.80 * worst + 0.20 * avg, worst, avg, um))
        root_order.sort(reverse=True)

        for _, _, root_avg, um in root_order:
            worst = math.inf
            for om in self.ordered_moves_for_opp(pos, um):
                npos, term = simulate(pos, um, om, self.w, self.h)
                if term is not None:
                    val = term
                else:
                    val = self.minimax(npos, max_depth - 1, best_val, worst)
                if val < worst:
                    worst = val
                if worst <= best_val:
                    break

            # Primary maximin, with a tiny average-value tie-break for practically equal lines.
            if (
                best_move is None
                or worst > best_val + 1e-9
                or (abs(worst - best_val) <= 1e-9 and root_avg > best_avg)
            ):
                best_val = worst
                best_avg = root_avg
                best_move = um

        return best_move, best_val


def fallback_move(pos, w, h):
    """Fast robust one-ply maximin fallback."""
    best_m = "UP"
    best_v = -math.inf
    for um in DIR_NAMES:
        worst = math.inf
        avg = 0.0
        for om in DIR_NAMES:
            npos, term = simulate(pos, um, om, w, h)
            val = term if term is not None else evaluate(npos, w, h)
            worst = min(worst, val)
            avg += val
        v = 0.86 * worst + 0.14 * (avg / 4.0)
        if v > best_v:
            best_v = v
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
        # Assume no eating for tail vacancy; prefer in-bounds not immediately occupied.
        blocked = set(body[1:-1]) | set(opp_body[:-1])
        best = None
        best_score = -10**9
        for m, d in DIRS.items():
            np = addp(head, d)
            if not in_bounds(np, w, h) or np in blocked:
                continue
            score = 0
            if np in apples:
                score += 100
            score += 5 * min(np[0], w - 1 - np[0], np[1], h - 1 - np[1])
            score += reachable_count(np, blocked | {head}, w, h)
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

        # Always compute a safe-ish fallback before deeper work.
        fallback = fallback_move(pos, w, h)
        best_completed = fallback

        searcher = Searcher(w, h)

        # Iterative deepening. On a 10x10 board this usually completes depth 5-7.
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

        return {"move": best_completed, "revise": False, "note": "adv-search"}
    except Exception:
        return emergency_move_from_state(state)
