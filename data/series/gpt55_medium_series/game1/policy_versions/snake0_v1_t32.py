# policy.py
# SnakeDuel policy: deterministic adversarial minimax with stronger legality,
# body/tail modelling, apple racing, space control, and tactical head-risk terms.
# Python 3.12 standard library only.

from collections import deque
import time
import math
import os

DIRS = ("UP", "DOWN", "LEFT", "RIGHT")
DELTA = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}

DEATH_WIN = 100_000_000
SCORE_WIN = 50_000_000


class SearchTimeout(Exception):
    pass


def add(p, d):
    return (p[0] + d[0], p[1] + d[1])


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class Engine:
    def __init__(self, state):
        self.W = int(state.get("width", 10))
        self.H = int(state.get("height", 10))
        self.max_turns = int(state.get("max_turns", 100))
        self.apple_target = int(state.get("apple_target", 50))
        self.start_time = time.perf_counter()
        self.deadline = self.start_time + 1.72
        self.nodes = 0
        self.cache = {}
        self.secret = self.load_secret()

    def load_secret(self):
        path = "snake_secret.txt"
        try:
            with open(path, "r", encoding="utf-8") as f:
                return int(f.read().strip())
        except Exception:
            try:
                val = int.from_bytes(os.urandom(8), "little") ^ time.time_ns()
            except Exception:
                val = time.time_ns()
            try:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(str(val))
            except Exception:
                pass
            return val

    def small_bias(self, st, move):
        us, op, apples, us_score, op_score, turn, *_ = st
        x = self.secret ^ (turn * 0x9E3779B185EBCA87)
        x ^= (us[0][0] + 17 * us[0][1] + 131 * op[0][0] + 997 * op[0][1])
        x ^= (us_score * 1009 + op_score * 9176 + DIRS.index(move) * 65537)
        for a in apples:
            x ^= (a[0] * 1000003 + a[1] * 917551) & ((1 << 64) - 1)
            x = ((x << 13) ^ (x >> 7) ^ 0xD6E8FEB86659FD93) & ((1 << 64) - 1)
        return ((x % 2001) - 1000) / 1000.0

    def check_time(self):
        self.nodes += 1
        if (self.nodes & 1023) == 0 and time.perf_counter() > self.deadline:
            raise SearchTimeout()

    def in_bounds(self, p):
        return 0 <= p[0] < self.W and 0 <= p[1] < self.H

    def normalize_state(self, state):
        you = tuple(tuple(x) for x in state["you"]["body"])
        opp = tuple(tuple(x) for x in state["opponent"]["body"])
        apples = tuple(sorted(tuple(a) for a in state.get("apples", [])))
        return (
            you,
            opp,
            apples,
            int(state["you"].get("score", 0)),
            int(state["opponent"].get("score", 0)),
            int(state.get("turn", 0)),
            bool(state["you"].get("alive", True)),
            bool(state["opponent"].get("alive", True)),
        )

    def terminal_value(self, st):
        us, op, apples, us_score, op_score, turn, us_alive, op_alive = st

        if not us_alive or not op_alive:
            if us_alive and not op_alive:
                return DEATH_WIN + 10000 * (us_score - op_score)
            if op_alive and not us_alive:
                return -DEATH_WIN + 10000 * (us_score - op_score)

            if us_score > op_score:
                return DEATH_WIN // 2 + 10000 * (us_score - op_score)
            if us_score < op_score:
                return -DEATH_WIN // 2 + 10000 * (us_score - op_score)
            return -25_000

        if (
            us_score >= self.apple_target
            or op_score >= self.apple_target
            or turn >= self.max_turns
        ):
            if us_score > op_score:
                return SCORE_WIN + 10000 * (us_score - op_score)
            if us_score < op_score:
                return -SCORE_WIN + 10000 * (us_score - op_score)
            return -5_000

        return None

    def step(self, st, my_move, op_move):
        us, op, apples_t, us_score, op_score, turn, us_alive, op_alive = st
        if not us_alive or not op_alive:
            return st

        apples = set(apples_t)
        uh = add(us[0], DELTA[my_move])
        oh = add(op[0], DELTA[op_move])

        u_ate = uh in apples
        o_ate = oh in apples

        new_us_score = us_score + (1 if u_ate else 0)
        new_op_score = op_score + (1 if o_ate else 0)

        new_us_body = (uh,) + us if u_ate else (uh,) + us[:-1]
        new_op_body = (oh,) + op if o_ate else (oh,) + op[:-1]

        u_dead = False
        o_dead = False

        if not self.in_bounds(uh):
            u_dead = True
        if not self.in_bounds(oh):
            o_dead = True

        if not u_dead and uh in new_us_body[1:]:
            u_dead = True
        if not o_dead and oh in new_op_body[1:]:
            o_dead = True

        if uh == oh:
            u_dead = True
            o_dead = True

        # Old heads are body after movement, so swaps are body collisions.
        if not u_dead and uh in new_op_body[1:]:
            u_dead = True
        if not o_dead and oh in new_us_body[1:]:
            o_dead = True

        if u_ate or o_ate:
            apples.discard(uh)
            apples.discard(oh)

        return (
            new_us_body,
            new_op_body,
            tuple(sorted(apples)),
            new_us_score,
            new_op_score,
            turn + 1,
            not u_dead,
            not o_dead,
        )

    def body_after_own_move(self, body, move, apples_t):
        nh = add(body[0], DELTA[move])
        ate = nh in set(apples_t)
        return nh, ate, ((nh,) + body if ate else (nh,) + body[:-1])

    def static_move_penalty(self, body, other, apples_t, move):
        """Fast local legality/risk estimate for ordering/eval.
        Exact simultaneous collisions are handled by step/search.
        """
        nh, ate, nb = self.body_after_own_move(body, move, apples_t)
        if not self.in_bounds(nh):
            return -9_000_000
        pen = 0
        if nh in nb[1:]:
            pen -= 8_000_000

        # Entering the opponent's current body is usually fatal. Their tail may
        # vacate unless they eat, so it is risky rather than absolutely illegal.
        if len(other) > 1:
            if nh in other[:-1]:
                pen -= 7_000_000
            elif nh == other[-1]:
                pen -= 65_000
        elif nh == other[0]:
            pen -= 7_000_000

        # Adjacent-head contested squares. If we trail/tie, mutual death is bad.
        for om in DIRS:
            if add(other[0], DELTA[om]) == nh:
                pen -= 260_000
        return pen

    def flood_count(self, start, blocked):
        if not self.in_bounds(start) or start in blocked:
            return 0
        q = deque([start])
        seen = {start}
        while q:
            p = q.popleft()
            for d in DELTA.values():
                np = (p[0] + d[0], p[1] + d[1])
                if (
                    0 <= np[0] < self.W
                    and 0 <= np[1] < self.H
                    and np not in blocked
                    and np not in seen
                ):
                    seen.add(np)
                    q.append(np)
        return len(seen)

    def bfs_distances(self, start, blocked):
        dist = {}
        if not self.in_bounds(start) or start in blocked:
            return dist
        q = deque([start])
        dist[start] = 0
        while q:
            p = q.popleft()
            nd = dist[p] + 1
            for d in DELTA.values():
                np = (p[0] + d[0], p[1] + d[1])
                if (
                    0 <= np[0] < self.W
                    and 0 <= np[1] < self.H
                    and np not in blocked
                    and np not in dist
                ):
                    dist[np] = nd
                    q.append(np)
        return dist

    def plausible_safe_moves(self, body, other, apples_t, score_diff_for_body=0):
        apples = set(apples_t)
        out = []
        for m in DIRS:
            nh = add(body[0], DELTA[m])
            if not self.in_bounds(nh):
                continue
            ate = nh in apples
            nb = (nh,) + body if ate else (nh,) + body[:-1]
            if nh in nb[1:]:
                continue
            if len(other) > 1 and nh in other[:-1]:
                continue
            if len(other) == 1 and nh == other[0]:
                continue
            # Other tail is allowed but risky; include for mobility.
            out.append(m)
        return out

    def mobility(self, body, other, apples_t):
        return len(self.plausible_safe_moves(body, other, apples_t))

    def tail_distance_bonus(self, body, blocked):
        if len(body) < 2:
            return 0
        tail = body[-1]
        b = set(blocked)
        b.discard(tail)
        b.discard(body[0])
        d = self.bfs_distances(body[0], b).get(tail)
        if d is None:
            return -420
        return max(0, 185 - 13 * d)

    def chamber_score_after_move(self, body, other, apples_t, move):
        nh, ate, nb = self.body_after_own_move(body, move, apples_t)
        if not self.in_bounds(nh):
            return -1_000_000
        blocked = set(nb[1:]) | set(other)
        if not ate and len(body) > 1:
            blocked.discard(body[-1])
        # Opp tail may vacate; do not over-penalize it.
        if len(other) > 1:
            blocked.discard(other[-1])
        space = self.flood_count(nh, blocked)
        need = len(nb) + 2
        score = 1150 * space
        if space < need:
            score -= 190_000 * (need - space)
        elif space < need + 5:
            score -= 24_000 * (need + 5 - space)
        return score

    def evaluate(self, st):
        tv = self.terminal_value(st)
        if tv is not None:
            return tv

        us, op, apples_t, us_score, op_score, turn, us_alive, op_alive = st
        apples = list(apples_t)
        score_diff = us_score - op_score
        remaining = max(0, self.max_turns - turn)

        # Dynamic distance map: heads and tails are treated as passable origins /
        # near-future vacancies, while interior body segments are blocked.
        blocked = set(us[1:-1]) | set(op[1:-1])
        du = self.bfs_distances(us[0], blocked)
        do = self.bfs_distances(op[0], blocked)

        u_space = len(du)
        o_space = len(do)

        u_vor = 0
        o_vor = 0
        contested = 0
        edge_owned_u = 0
        edge_owned_o = 0
        cut_u = 0
        cut_o = 0

        for x in range(self.W):
            for y in range(self.H):
                p = (x, y)
                if p in blocked:
                    continue
                a = du.get(p)
                b = do.get(p)
                if a is None and b is None:
                    continue
                edge_pen = 1 if (x == 0 or y == 0 or x == self.W - 1 or y == self.H - 1) else 0
                if b is None or (a is not None and a < b):
                    u_vor += 1
                    edge_owned_u += edge_pen
                    if a is not None and a <= 4:
                        cut_u += 1
                elif a is None or b < a:
                    o_vor += 1
                    edge_owned_o += edge_pen
                    if b is not None and b <= 4:
                        cut_o += 1
                else:
                    contested += 1

        apple_score = 0.0
        closest_u = None
        closest_o = None
        apples_closer_u = 0
        apples_closer_o = 0

        if apples:
            for a in apples:
                da = du.get(a)
                db = do.get(a)

                if da is not None:
                    apple_score += 1220.0 / (da + 1)
                    closest_u = da if closest_u is None else min(closest_u, da)
                else:
                    apple_score -= 130
                if db is not None:
                    apple_score -= 1030.0 / (db + 1)
                    closest_o = db if closest_o is None else min(closest_o, db)
                else:
                    apple_score += 85

                if da is not None and (db is None or da < db):
                    apples_closer_u += 1
                    apple_score += 390
                    if db is not None:
                        apple_score += 42 * min(7, db - da)
                elif db is not None and (da is None or db < da):
                    apples_closer_o += 1
                    apple_score -= 345
                    if da is not None:
                        apple_score -= 38 * min(7, da - db)
                else:
                    # Tied apple races are tactically dangerous unless ahead.
                    if da is not None:
                        apple_score += 20 if score_diff > 0 else -85

            if closest_u is not None and closest_o is not None:
                apple_score += 105 * (closest_o - closest_u)

            apple_score += 205 * (apples_closer_u - apples_closer_o)

        u_mob = self.mobility(us, op, apples_t)
        o_mob = self.mobility(op, us, apples_t)

        center = ((self.W - 1) / 2.0, (self.H - 1) / 2.0)
        center_term = -7.0 * (
            abs(us[0][0] - center[0]) + abs(us[0][1] - center[1])
        ) + 5.2 * (
            abs(op[0][0] - center[0]) + abs(op[0][1] - center[1])
        )

        # Head-to-head and common-next-square pressure.
        head_term = 0
        hdist = manhattan(us[0], op[0])
        if hdist <= 3:
            head_term += 245 * (u_mob - o_mob)
            if score_diff <= 0:
                head_term -= 165 * (4 - hdist)
            else:
                head_term += 75 * (4 - hdist)

        u_next = {}
        o_next = {}
        for m in self.plausible_safe_moves(us, op, apples_t):
            u_next[add(us[0], DELTA[m])] = m
        for m in self.plausible_safe_moves(op, us, apples_t):
            o_next[add(op[0], DELTA[m])] = m
        common = set(u_next) & set(o_next)
        if common:
            if score_diff <= 0:
                head_term -= 320 * len(common)
            else:
                head_term += 95 * len(common)

        trap_term = 0
        if u_space < len(us) + 2:
            trap_term -= 1300 * (len(us) + 2 - u_space)
        if o_space < len(op) + 2:
            trap_term += 1050 * (len(op) + 2 - o_space)

        if u_space < len(us) + 8:
            trap_term -= 155 * (len(us) + 8 - u_space)
        if o_space < len(op) + 8:
            trap_term += 125 * (len(op) + 8 - o_space)

        tail_term = self.tail_distance_bonus(us, blocked) - self.tail_distance_bonus(op, blocked)

        endgame_score_term = 0
        if remaining <= 28:
            endgame_score_term += (28 - remaining) * 555 * score_diff
        if remaining <= 12 and score_diff < 0:
            apple_score *= 1.25
        if remaining <= 8 and score_diff > 0:
            # When ahead very late, survival/space matters even more.
            trap_term *= 1.18
            head_term -= 160 * max(0, 2 - hdist)

        length_term = 7 * (len(us) - len(op))
        edge_term = -5.5 * edge_owned_u + 3.5 * edge_owned_o
        local_reach_term = 22 * (cut_u - cut_o)

        return (
            12750 * score_diff
            + endgame_score_term
            + 78 * (u_vor - o_vor)
            + 20 * (u_space - o_space)
            + 335 * (u_mob - o_mob)
            + apple_score
            + center_term
            + head_term
            + trap_term
            + 2.2 * (contested if u_space >= o_space else -contested)
            + 4.8 * tail_term
            + length_term
            + edge_term
            + local_reach_term
        )

    def ordered_my_moves(self, st):
        us, op, apples, us_score, op_score, *_ = st
        apples_set = set(apples)
        moves = list(DIRS)

        def key(m):
            nh = add(us[0], DELTA[m])
            k = self.static_move_penalty(us, op, apples, m)
            if k < -5_000_000:
                return k + self.small_bias(st, m)
            ate = nh in apples_set

            if ate:
                k += 92_000
            if apples:
                k -= 54 * min(manhattan(nh, a) for a in apples)

            # Prefer moves that leave a chamber large enough to live in.
            k += 0.40 * self.chamber_score_after_move(us, op, apples, m)

            # Avoid/embrace head collision depending on score.
            for om in DIRS:
                if add(op[0], DELTA[om]) == nh:
                    k -= 35_000 if us_score > op_score else 125_000

            k += min(nh[0], self.W - 1 - nh[0], nh[1], self.H - 1 - nh[1]) * 46
            k += self.small_bias(st, m)
            return k

        moves.sort(key=key, reverse=True)
        return moves

    def ordered_op_moves(self, st):
        us, op, apples, us_score, op_score, *_ = st
        apples_set = set(apples)
        moves = list(DIRS)

        def key(m):
            nh = add(op[0], DELTA[m])
            # From opponent perspective: static penalty with bodies swapped.
            k = self.static_move_penalty(op, us, apples, m)
            if k < -5_000_000:
                return k
            ate = nh in apples_set
            if ate:
                k += 92_000
            if apples:
                k -= 54 * min(manhattan(nh, a) for a in apples)
            k += 0.33 * self.chamber_score_after_move(op, us, apples, m)

            for mm in DIRS:
                if add(us[0], DELTA[mm]) == nh:
                    # If opponent leads, mutual death can be attractive to it.
                    k += 28_000 if op_score >= us_score else 9_000

            k += min(nh[0], self.W - 1 - nh[0], nh[1], self.H - 1 - nh[1]) * 46
            return k

        moves.sort(key=key, reverse=True)
        return moves

    def search(self, st, depth, alpha=-math.inf, beta=math.inf):
        self.check_time()

        tv = self.terminal_value(st)
        if tv is not None:
            return tv
        if depth <= 0:
            return self.evaluate(st)

        key = (st, depth)
        entry = self.cache.get(key)
        alpha0 = alpha
        beta0 = beta
        if entry is not None:
            kind, val = entry
            if kind == "EXACT":
                return val
            if kind == "LOWER":
                alpha = max(alpha, val)
            elif kind == "UPPER":
                beta = min(beta, val)
            if alpha >= beta:
                return val

        best = -math.inf
        my_moves = self.ordered_my_moves(st)
        op_moves = self.ordered_op_moves(st)

        for mm in my_moves:
            worst = math.inf
            for om in op_moves:
                ns = self.step(st, mm, om)
                val = self.search(ns, depth - 1, alpha, min(beta, worst))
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

        if best <= alpha0:
            kind = "UPPER"
        elif best >= beta0:
            kind = "LOWER"
        else:
            kind = "EXACT"
        self.cache[key] = (kind, best)
        return best

    def root_search(self, st, depth):
        best_move = "UP"
        best_val = -math.inf
        best_bias = -math.inf
        details = {}

        for mm in self.ordered_my_moves(st):
            worst = math.inf
            worst_reply = None
            for om in self.ordered_op_moves(st):
                ns = self.step(st, mm, om)
                val = self.search(ns, depth - 1, best_val, worst)
                if val < worst:
                    worst = val
                    worst_reply = om
                if worst <= best_val - 35:
                    break

            details[mm] = (worst, worst_reply)
            b = self.small_bias(st, mm)
            if worst > best_val + 35 or (abs(worst - best_val) <= 35 and b > best_bias):
                best_val = worst
                best_move = mm
                best_bias = b

        return best_move, best_val, details

    def emergency_move(self, st):
        us, op, apples_t, us_score, op_score, turn, *_ = st
        apples = set(apples_t)
        best = None
        best_score = -10**18

        for m in DIRS:
            nh = add(us[0], DELTA[m])
            ate = nh in apples
            nb = (nh,) + us if ate else (nh,) + us[:-1]
            score = 0

            if not self.in_bounds(nh):
                score -= 20_000_000
            if nh in nb[1:]:
                score -= 14_000_000
            if len(op) > 1 and nh in op[:-1]:
                score -= 13_000_000
            if len(op) == 1 and nh == op[0]:
                score -= 13_000_000
            if len(op) > 1 and nh == op[-1]:
                score -= 80_000

            # One-ply minimax emergency evaluation, with exact simultaneous step.
            worst = math.inf
            for om in DIRS:
                try:
                    val = self.evaluate(self.step(st, m, om))
                except Exception:
                    val = -10**12
                if val < worst:
                    worst = val
            score += worst

            if self.in_bounds(nh):
                score += 30 * min(nh[0], self.W - 1 - nh[0], nh[1], self.H - 1 - nh[1])

            if nh in apples:
                score += 170_000

            for om in DIRS:
                oh = add(op[0], DELTA[om])
                if oh == nh:
                    if us_score > op_score:
                        score -= 25_000
                    else:
                        score -= 350_000

            blocked = set(nb[1:]) | set(op)
            if not ate and len(us) > 1:
                blocked.discard(us[-1])
            if len(op) > 1:
                blocked.discard(op[-1])
            space = self.flood_count(nh, blocked)
            score += 1450 * space
            if space < len(nb) + 2:
                score -= 230_000 * (len(nb) + 2 - space)

            if apples:
                score -= 92 * min(manhattan(nh, a) for a in apples)

            follow = 0
            for m2 in DIRS:
                p2 = add(nh, DELTA[m2])
                if self.in_bounds(p2) and p2 not in blocked:
                    follow += 1
            score += 6000 * follow
            score += self.small_bias(st, m)

            if score > best_score:
                best_score = score
                best = m

        return best or "UP"


def move(state: dict, ctx):
    eng = Engine(state)
    st = eng.normalize_state(state)

    if not st[6]:
        return "UP"

    best = eng.emergency_move(st)
    best_val = -math.inf

    turn = int(state.get("turn", 0))
    total_len = len(state["you"]["body"]) + len(state["opponent"]["body"])
    remaining = int(state.get("max_turns", 100)) - turn

    max_depth = 5
    if remaining <= 14:
        max_depth = 6
    elif total_len <= 22 and turn >= 8:
        max_depth = 6
    elif total_len > 54:
        max_depth = 4

    try:
        for depth in range(1, max_depth + 1):
            if time.perf_counter() > eng.deadline:
                break
            eng.cache.clear()
            bm, bv, _ = eng.root_search(st, depth)
            best, best_val = bm, bv
            if best_val > DEATH_WIN // 2:
                break
    except SearchTimeout:
        pass
    except Exception:
        best = eng.emergency_move(st)

    if best not in DELTA:
        best = eng.emergency_move(st)

    return {"move": best, "revise": False}
