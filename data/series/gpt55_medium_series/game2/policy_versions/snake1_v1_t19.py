# policy.py
# SnakeDuel policy, game 2 revision.
# Deterministic policy emphasizing aggressive apple racing when separated/trailing,
# while retaining conservative minimax tactics in contact.

from collections import deque
import math
import os
import time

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
        self.deadline = self.start_time + 1.18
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
                v = int.from_bytes(os.urandom(8), "little") ^ time.time_ns()
            except Exception:
                v = time.time_ns()
            try:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(str(v))
            except Exception:
                pass
            return v

    def bias(self, st, move):
        us, op, apples, uss, ops, turn, *_ = st
        x = self.secret ^ (turn * 0x9E3779B185EBCA87)
        x ^= us[0][0] * 1009 + us[0][1] * 9176 + op[0][0] * 65537 + op[0][1] * 31337
        x ^= uss * 99991 + ops * 104729 + DIRS.index(move) * 2718281
        for a in apples:
            x ^= (a[0] * 1000003 + a[1] * 917551) & ((1 << 64) - 1)
            x = ((x << 13) ^ (x >> 7) ^ 0xD6E8FEB86659FD93) & ((1 << 64) - 1)
        return ((x % 2001) - 1000) / 1000.0

    def check_time(self):
        self.nodes += 1
        if (self.nodes & 127) == 0 and time.perf_counter() > self.deadline:
            raise SearchTimeout()

    def in_bounds(self, p):
        return 0 <= p[0] < self.W and 0 <= p[1] < self.H

    def normalize_state(self, state):
        return (
            tuple(tuple(x) for x in state["you"]["body"]),
            tuple(tuple(x) for x in state["opponent"]["body"]),
            tuple(sorted(tuple(a) for a in state.get("apples", []))),
            int(state["you"].get("score", 0)),
            int(state["opponent"].get("score", 0)),
            int(state.get("turn", 0)),
            bool(state["you"].get("alive", True)),
            bool(state["opponent"].get("alive", True)),
        )

    def terminal_value(self, st):
        us, op, apples, uss, ops, turn, ua, oa = st
        if not ua or not oa:
            if ua and not oa:
                return DEATH_WIN + 15000 * (uss - ops)
            if oa and not ua:
                return -DEATH_WIN + 15000 * (uss - ops)
            if uss > ops:
                return DEATH_WIN // 2 + 15000 * (uss - ops)
            if uss < ops:
                return -DEATH_WIN // 2 + 15000 * (uss - ops)
            return -25000
        if uss >= self.apple_target or ops >= self.apple_target or turn >= self.max_turns:
            if uss > ops:
                return SCORE_WIN + 15000 * (uss - ops)
            if uss < ops:
                return -SCORE_WIN + 15000 * (uss - ops)
            return -5000
        return None

    def step(self, st, my_move, op_move):
        us, op, apples_t, uss, ops, turn, ua, oa = st
        if not ua or not oa:
            return st

        apples = set(apples_t)
        uh = add(us[0], DELTA[my_move])
        oh = add(op[0], DELTA[op_move])

        ueat = uh in apples
        oeat = oh in apples

        nus = (uh,) + us if ueat else (uh,) + us[:-1]
        nop = (oh,) + op if oeat else (oh,) + op[:-1]

        udead = False
        odead = False

        if not self.in_bounds(uh):
            udead = True
        if not self.in_bounds(oh):
            odead = True

        if not udead and uh in nus[1:]:
            udead = True
        if not odead and oh in nop[1:]:
            odead = True

        if uh == oh:
            udead = True
            odead = True

        if not udead and uh in nop[1:]:
            udead = True
        if not odead and oh in nus[1:]:
            odead = True

        if ueat or oeat:
            apples.discard(uh)
            apples.discard(oh)

        return (
            nus,
            nop,
            tuple(sorted(apples)),
            uss + (1 if ueat else 0),
            ops + (1 if oeat else 0),
            turn + 1,
            not udead,
            not odead,
        )

    def bfs(self, start, blocked):
        if not self.in_bounds(start) or start in blocked:
            return {}
        q = deque([start])
        dist = {start: 0}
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

    def flood(self, start, blocked):
        return len(self.bfs(start, blocked))

    def body_after(self, body, move, apples_t):
        nh = add(body[0], DELTA[move])
        ate = nh in set(apples_t)
        nb = (nh,) + body if ate else (nh,) + body[:-1]
        return nh, ate, nb

    def static_penalty(self, body, other, apples_t, move):
        nh, ate, nb = self.body_after(body, move, apples_t)
        if not self.in_bounds(nh):
            return -20_000_000
        p = 0
        if nh in nb[1:]:
            p -= 16_000_000

        # Opponent tail is only mildly bad if it is likely to vacate; all other
        # body cells are lethal.
        if len(other) > 1:
            if nh in other[:-1]:
                p -= 15_000_000
            elif nh == other[-1]:
                p -= 45_000
        elif nh == other[0]:
            p -= 15_000_000

        return p

    def plausible_moves(self, body, other, apples_t):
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
            out.append(m)
        return out

    def mobility(self, body, other, apples_t):
        return len(self.plausible_moves(body, other, apples_t))

    def chamber_after(self, body, other, apples_t, move):
        nh, ate, nb = self.body_after(body, move, apples_t)
        if not self.in_bounds(nh):
            return -1_000_000
        blocked = set(nb[1:]) | set(other)
        if not ate and len(body) > 1:
            blocked.discard(body[-1])
        if len(other) > 1:
            blocked.discard(other[-1])
        space = self.flood(nh, blocked)
        need = len(nb) + 2
        val = 1050 * space
        if space < need:
            val -= 220_000 * (need - space)
        elif space < need + 5:
            val -= 25_000 * (need + 5 - space)
        return val

    def route_potential(self, head, apples):
        rem = list(apples)
        cur = head
        total = 0
        val = 0.0
        disc = 1.0
        for _ in range(min(4, len(rem))):
            best_i = 0
            best_d = 10**9
            for i, a in enumerate(rem):
                d = manhattan(cur, a)
                if d < best_d:
                    best_d = d
                    best_i = i
            a = rem.pop(best_i)
            total += best_d
            val += disc * (1250.0 / (total + 1))
            disc *= 0.66
            cur = a
        return val

    def separated_intent(self, st):
        us, op, apples, uss, ops, turn, *_ = st
        hdist = manhattan(us[0], op[0])
        score_diff = uss - ops
        remaining = max(0, self.max_turns - turn)

        if hdist <= 4:
            return 0.0
        if hdist == 5:
            return 0.22 if score_diff < 0 else 0.12

        # This revision is intentionally much less pessimistic when racing far
        # from the opponent, especially while trailing.  Opponent "suicide
        # replies" on the other side of the board should not dominate apple
        # choices.
        lam = 0.72
        if hdist >= 8:
            lam += 0.10
        if score_diff < 0:
            lam += min(0.20, 0.07 * (-score_diff))
        elif score_diff > 0:
            lam -= min(0.16, 0.04 * score_diff)
        if remaining <= 15:
            lam -= 0.10
        return max(0.0, min(0.95, lam))

    def tail_bonus(self, body, blocked):
        if len(body) < 2:
            return 0
        b = set(blocked)
        b.discard(body[0])
        b.discard(body[-1])
        d = self.bfs(body[0], b).get(body[-1])
        if d is None:
            return -420
        return max(0, 190 - 13 * d)

    def evaluate(self, st):
        tv = self.terminal_value(st)
        if tv is not None:
            return tv

        us, op, apples_t, uss, ops, turn, ua, oa = st
        apples = list(apples_t)
        score_diff = uss - ops
        remaining = max(0, self.max_turns - turn)
        hdist = manhattan(us[0], op[0])
        separated = hdist >= 6
        trailing = score_diff < 0

        blocked = set(us[1:-1]) | set(op[1:-1])
        du = self.bfs(us[0], blocked)
        do = self.bfs(op[0], blocked)
        u_space = len(du)
        o_space = len(do)

        u_vor = 0
        o_vor = 0
        contested = 0
        edge_u = 0
        edge_o = 0
        near_u = 0
        near_o = 0
        for x in range(self.W):
            for y in range(self.H):
                p = (x, y)
                if p in blocked:
                    continue
                a = du.get(p)
                b = do.get(p)
                if a is None and b is None:
                    continue
                edge = 1 if x == 0 or y == 0 or x == self.W - 1 or y == self.H - 1 else 0
                if b is None or (a is not None and a < b):
                    u_vor += 1
                    edge_u += edge
                    if a is not None and a <= 4:
                        near_u += 1
                elif a is None or b < a:
                    o_vor += 1
                    edge_o += edge
                    if b is not None and b <= 4:
                        near_o += 1
                else:
                    contested += 1

        u_mob = self.mobility(us, op, apples_t)
        o_mob = self.mobility(op, us, apples_t)

        # Score matters, but if we are behind and separated, the marginal apple
        # race must be valued high enough to choose direct paths instead of
        # over-defensive space-maximizing moves.
        score_weight = 12800
        if remaining <= 25:
            score_weight += 700
        if remaining <= 15:
            score_weight += 900
        if separated and trailing:
            score_weight += 500

        val = score_weight * score_diff

        # Endgame: lock a lead, or chase hard if behind.
        if remaining <= 30:
            val += (30 - remaining) * 650 * score_diff

        val += 66 * (u_vor - o_vor)
        val += 15 * (u_space - o_space)
        val += 290 * (u_mob - o_mob)
        val += 18 * (near_u - near_o)
        val += -4.4 * edge_u + 3.0 * edge_o
        val += 2.0 * (contested if u_space >= o_space else -contested)

        # Trap/space safety remains decisive only when genuinely short of room.
        if u_space < len(us) + 2:
            val -= 1700 * (len(us) + 2 - u_space)
        if o_space < len(op) + 2:
            val += 1200 * (len(op) + 2 - o_space)
        if u_space < len(us) + 8:
            val -= 125 * (len(us) + 8 - u_space)
        if o_space < len(op) + 8:
            val += 90 * (len(op) + 8 - o_space)

        val += 4.0 * (self.tail_bonus(us, blocked) - self.tail_bonus(op, blocked))
        val += 6 * (len(us) - len(op))

        center = ((self.W - 1) / 2.0, (self.H - 1) / 2.0)
        val += -4.8 * (abs(us[0][0] - center[0]) + abs(us[0][1] - center[1]))
        val += 3.8 * (abs(op[0][0] - center[0]) + abs(op[0][1] - center[1]))

        # Contact tactics.  Avoid mutually reachable head cells only when there
        # is actual contact risk.  Far-away head-to-head fear should not blunt
        # apple racing.
        if hdist <= 3:
            val += 330 * (u_mob - o_mob)
            if score_diff <= 0:
                val -= 260 * (4 - hdist)
            else:
                val += 85 * (4 - hdist)
        elif hdist <= 5:
            val += 85 * (u_mob - o_mob)

        if hdist <= 5:
            u_next = {add(us[0], DELTA[m]) for m in self.plausible_moves(us, op, apples_t)}
            o_next = {add(op[0], DELTA[m]) for m in self.plausible_moves(op, us, apples_t)}
            common = u_next & o_next
            if common:
                val += (-360 if score_diff <= 0 else 80) * len(common)

        # Apple race evaluation.
        apple_score = 0.0
        closest_u = None
        closest_o = None
        reachable_u = []
        reachable_o = []
        closer_u = 0
        closer_o = 0

        race = 1.18
        if separated:
            race += 0.48
        if trailing:
            race += min(0.75, 0.22 * (-score_diff))
        if score_diff == 0 and remaining <= 70:
            race += 0.20
        if remaining <= 25 and score_diff <= 0:
            race += 0.30
        if remaining <= 12 and score_diff < 0:
            race += 0.35

        if apples:
            for a in apples:
                da = du.get(a)
                db = do.get(a)

                if da is not None:
                    reachable_u.append((da, a))
                    closest_u = da if closest_u is None else min(closest_u, da)
                    apple_score += race * (1780.0 / (da + 1))
                    if separated and trailing and da <= 5:
                        apple_score += 520 / (da + 1)
                else:
                    apple_score -= 130

                if db is not None:
                    reachable_o.append((db, a))
                    closest_o = db if closest_o is None else min(closest_o, db)
                    apple_score -= (1110.0 / (db + 1)) * (1.10 if score_diff <= 0 else 0.92)
                else:
                    apple_score += 90

                if da is not None and (db is None or da < db):
                    closer_u += 1
                    margin = 8 if db is None else min(8, db - da)
                    apple_score += race * (610 + 82 * margin)
                    if trailing:
                        apple_score += min(760, 150 * (-score_diff)) / (da + 1)
                elif db is not None and (da is None or db < da):
                    closer_o += 1
                    margin = 8 if da is None else min(8, da - db)
                    apple_score -= 430 + 58 * margin
                    if trailing:
                        apple_score -= min(700, 120 * (-score_diff)) / (db + 1)
                else:
                    if da is not None:
                        # Tied races are acceptable when behind/separated; do
                        # not concede them automatically.
                        if score_diff <= 0 or separated:
                            apple_score += 115
                        else:
                            apple_score += 10

            if closest_u is not None and closest_o is not None:
                apple_score += race * 185 * (closest_o - closest_u)
                if trailing and separated:
                    apple_score += 95 * (closest_o - closest_u)

            apple_score += race * 355 * closer_u - 230 * closer_o

            if reachable_u:
                du0, _ = min(reachable_u)
                apple_score += race * max(0, 1120 - 110 * du0)
                if trailing:
                    apple_score += min(1800, 390 * (-score_diff)) / (du0 + 1)

            if reachable_o and score_diff <= 0:
                do0, ao = min(reachable_o)
                our_to_their = du.get(ao)
                if our_to_their is None or do0 + 1 < our_to_their:
                    apple_score -= 430 / (do0 + 1) + 85 * max(1, -score_diff)

            route_u = self.route_potential(us[0], apples)
            route_o = self.route_potential(op[0], apples)
            route_w = 125 + (75 if separated else 0) + (70 if trailing else 0)
            apple_score += route_w * (route_u - route_o)

        val += apple_score
        return val

    def opponent_raw(self, st, move):
        us, op, apples, uss, ops, turn, *_ = st
        nh = add(op[0], DELTA[move])
        k = self.static_penalty(op, us, apples, move)
        if k < -5_000_000:
            return k

        apples_set = set(apples)
        ate = nh in apples_set
        if ate:
            k += 130_000
            if ops <= uss:
                k += 28_000

        if apples:
            dmin = min(manhattan(nh, a) for a in apples)
            k -= 75 * dmin
            for a in apples:
                da = manhattan(nh, a)
                db = manhattan(us[0], a)
                if da < db:
                    k += max(0, 850 - 108 * da) * 0.36
                elif da == db:
                    k += 55
            k += 25 * self.route_potential(nh, apples)

        k += 0.27 * self.chamber_after(op, us, apples, move)

        # Head-contact preference for opponent only matters near us.
        if manhattan(us[0], op[0]) <= 5:
            for mm in DIRS:
                if add(us[0], DELTA[mm]) == nh:
                    k += 18000 if ops >= uss else -36000

        k += min(nh[0], self.W - 1 - nh[0], nh[1], self.H - 1 - nh[1]) * 35
        return k

    def ordered_op_moves(self, st):
        moves = list(DIRS)
        moves.sort(key=lambda m: self.opponent_raw(st, m), reverse=True)
        return moves

    def considered_op_moves(self, st, depth):
        us, op, apples, uss, ops, turn, *_ = st
        hdist = manhattan(us[0], op[0])
        moves = self.ordered_op_moves(st)
        if hdist <= 5:
            return moves
        # Far away, the opponent's implausible worst move should not dominate.
        if depth <= 1:
            return moves[:3]
        return moves[:3]

    def ordered_my_moves(self, st):
        us, op, apples, uss, ops, turn, *_ = st
        apples_set = set(apples)
        score_diff = uss - ops
        hdist = manhattan(us[0], op[0])
        separated = hdist >= 6
        trailing = score_diff < 0
        remaining = max(0, self.max_turns - turn)

        def key(m):
            nh = add(us[0], DELTA[m])
            k = self.static_penalty(us, op, apples, m)
            if k < -5_000_000:
                return k + self.bias(st, m)

            ate = nh in apples_set
            if ate:
                k += 150_000
                if trailing:
                    k += 58_000 * min(4, -score_diff)
                elif score_diff == 0 and remaining <= 70:
                    k += 25_000

            if apples:
                dmin = min(manhattan(nh, a) for a in apples)
                pull = 85
                if separated:
                    pull += 50
                if trailing:
                    pull += min(80, 22 * (-score_diff))
                elif score_diff == 0:
                    pull += 16
                k -= pull * dmin

                for a in apples:
                    da = manhattan(nh, a)
                    db = manhattan(op[0], a)
                    if da < db:
                        k += max(0, 980 - 125 * da) * (0.55 if trailing else 0.40)
                    elif da == db:
                        k += 130 if (trailing or separated) else 45
                    elif separated and trailing and da <= 5:
                        k += max(0, 530 - 80 * da)

                k += (40 if trailing or separated else 28) * self.route_potential(nh, apples)

            k += 0.30 * self.chamber_after(us, op, apples, m)

            # Only strongly avoid head contests when contact is possible.  When
            # separated, direct apple routing should dominate.
            if hdist <= 5:
                for om in DIRS:
                    if add(op[0], DELTA[om]) == nh:
                        k -= 45_000 if uss > ops else 180_000

            k += min(nh[0], self.W - 1 - nh[0], nh[1], self.H - 1 - nh[1]) * 34
            k += self.bias(st, m)
            return k

        moves = list(DIRS)
        moves.sort(key=key, reverse=True)
        return moves

    def combine_op(self, st, vals, op_moves):
        if not vals:
            return -math.inf

        worst = min(vals)
        lam = self.separated_intent(st)
        if lam <= 0.001:
            return worst

        raws = [self.opponent_raw(st, m) for m in op_moves]
        mx = max(raws)
        weights = []
        for r in raws:
            if r < -5_000_000:
                weights.append(0.0)
            else:
                weights.append(math.exp(max(-40.0, min(40.0, (r - mx) / 60000.0))))
        sw = sum(weights)
        if sw <= 0:
            return worst

        avg = sum(v * w for v, w in zip(vals, weights)) / sw
        ranked = sorted(range(len(op_moves)), key=lambda i: raws[i], reverse=True)
        plausible_worst = min(vals[i] for i in ranked[: min(2, len(ranked))])
        intent = 0.72 * avg + 0.28 * plausible_worst
        return (1.0 - lam) * worst + lam * intent

    def search(self, st, depth, alpha=-math.inf, beta=math.inf):
        self.check_time()

        tv = self.terminal_value(st)
        if tv is not None:
            return tv
        if depth <= 0:
            return self.evaluate(st)

        key = (st, depth)
        v = self.cache.get(key)
        if v is not None:
            return v

        best = -math.inf
        my_moves = self.ordered_my_moves(st)
        op_moves = self.considered_op_moves(st, depth)
        lam = self.separated_intent(st)

        for mm in my_moves:
            if time.perf_counter() > self.deadline:
                raise SearchTimeout()

            vals = []
            strict_worst = math.inf
            for om in op_moves:
                ns = self.step(st, mm, om)
                val = self.search(ns, depth - 1, alpha, beta)
                vals.append(val)
                if val < strict_worst:
                    strict_worst = val

                if lam <= 0.001 and strict_worst <= alpha:
                    break
                if lam > 0.001 and strict_worst < alpha - 3_500_000:
                    break

            eff = self.combine_op(st, vals, op_moves[: len(vals)])
            if eff > best:
                best = eff
            if best > alpha:
                alpha = best
            if lam <= 0.001 and alpha >= beta:
                break

        self.cache[key] = best
        return best

    def root_search(self, st, depth):
        best_move = "UP"
        best_val = -math.inf
        best_bias = -math.inf
        op_moves = self.considered_op_moves(st, depth)

        for mm in self.ordered_my_moves(st):
            if time.perf_counter() > self.deadline:
                raise SearchTimeout()

            vals = []
            for om in op_moves:
                ns = self.step(st, mm, om)
                vals.append(self.search(ns, depth - 1, best_val, math.inf))

            eff = self.combine_op(st, vals, op_moves)
            b = self.bias(st, mm)
            if eff > best_val + 35 or (abs(eff - best_val) <= 35 and b > best_bias):
                best_val = eff
                best_move = mm
                best_bias = b

        return best_move, best_val

    def emergency_move(self, st):
        us, op, apples_t, uss, ops, turn, *_ = st
        apples = set(apples_t)
        best = None
        best_score = -10**18
        hdist = manhattan(us[0], op[0])
        trailing = uss < ops

        for m in DIRS:
            nh = add(us[0], DELTA[m])
            ate = nh in apples
            nb = (nh,) + us if ate else (nh,) + us[:-1]
            score = 0

            if not self.in_bounds(nh):
                score -= 25_000_000
            if nh in nb[1:]:
                score -= 18_000_000
            if len(op) > 1 and nh in op[:-1]:
                score -= 17_000_000
            if len(op) == 1 and nh == op[0]:
                score -= 17_000_000
            if len(op) > 1 and nh == op[-1]:
                score -= 45_000

            worst = math.inf
            for om in DIRS:
                try:
                    v = self.evaluate(self.step(st, m, om))
                except Exception:
                    v = -10**12
                if v < worst:
                    worst = v
            score += worst

            if nh in apples:
                score += 260_000 + (70_000 if trailing else 20_000)

            if hdist <= 5:
                for om in DIRS:
                    if add(op[0], DELTA[om]) == nh:
                        score -= 55_000 if uss > ops else 420_000

            if self.in_bounds(nh):
                blocked = set(nb[1:]) | set(op)
                if not ate and len(us) > 1:
                    blocked.discard(us[-1])
                if len(op) > 1:
                    blocked.discard(op[-1])
                space = self.flood(nh, blocked)
                score += 1450 * space
                if space < len(nb) + 2:
                    score -= 240_000 * (len(nb) + 2 - space)

            if apples:
                pull = 135 if trailing or hdist >= 6 else 105
                score -= pull * min(manhattan(nh, a) for a in apples)
                score += (35 if trailing or hdist >= 6 else 24) * self.route_potential(nh, apples)

            score += self.bias(st, m)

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
    remaining = int(state.get("max_turns", 100)) - turn
    total_len = len(state["you"]["body"]) + len(state["opponent"]["body"])
    score_diff = int(state["you"].get("score", 0)) - int(state["opponent"].get("score", 0))
    hdist = manhattan(tuple(state["you"]["body"][0]), tuple(state["opponent"]["body"][0]))

    # Depth schedule: maintain contact depth, but do not let far-separated
    # worst-case branches slow down or over-defend the apple race.
    max_depth = 4
    if hdist <= 5 and total_len <= 32 and turn >= 5:
        max_depth = 5
    if remaining <= 10 and total_len <= 42:
        max_depth = 5
    if total_len > 58:
        max_depth = 3
    if hdist >= 7 and remaining > 12:
        max_depth = min(max_depth, 4)

    try:
        for depth in range(1, max_depth + 1):
            if time.perf_counter() > eng.deadline:
                break
            eng.cache.clear()
            bm, bv = eng.root_search(st, depth)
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
