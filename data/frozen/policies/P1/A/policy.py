# policy.py
# SnakeDuel policy, game 3 late-game revision.
# Compact deterministic tactical + separated/endgame BFS race policy.
# No ctx.llm calls during play.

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
        self.deadline = self.start_time + 1.55
        self.nodes = 0
        self.cache = {}
        self.secret = self._load_secret()

    def _load_secret(self):
        path = "snake_secret.txt"
        try:
            with open(path, "r", encoding="utf-8") as f:
                return int(f.read().strip())
        except Exception:
            try:
                v = int.from_bytes(os.urandom(8), "little") ^ time.time_ns()
                with open(path, "w", encoding="utf-8") as f:
                    f.write(str(v))
                return v
            except Exception:
                return time.time_ns()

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

    def bias(self, st, move):
        us, op, apples, uss, ops, turn, *_ = st
        x = self.secret ^ (turn * 0x9E3779B185EBCA87)
        x ^= us[0][0] * 1009 + us[0][1] * 9176
        x ^= op[0][0] * 65537 + op[0][1] * 31337
        x ^= uss * 99991 + ops * 104729 + DIRS.index(move) * 2718281
        for a in apples:
            x ^= (a[0] * 1000003 + a[1] * 917551) & ((1 << 64) - 1)
            x = ((x << 13) ^ (x >> 7) ^ 0xD6E8FEB86659FD93) & ((1 << 64) - 1)
        return ((x % 2001) - 1000) / 1000.0

    def terminal_value(self, st):
        us, op, apples, uss, ops, turn, ua, oa = st
        if not ua or not oa:
            if ua and not oa:
                return DEATH_WIN + 20000 * (uss - ops)
            if oa and not ua:
                return -DEATH_WIN + 20000 * (uss - ops)
            if uss > ops:
                return DEATH_WIN // 2 + 20000 * (uss - ops)
            if uss < ops:
                return -DEATH_WIN // 2 + 20000 * (uss - ops)
            return -20000
        if uss >= self.apple_target or ops >= self.apple_target or turn >= self.max_turns:
            if uss > ops:
                return SCORE_WIN + 20000 * (uss - ops)
            if uss < ops:
                return -SCORE_WIN + 20000 * (uss - ops)
            return -8000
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

    def body_after(self, body, move, apples_t):
        nh = add(body[0], DELTA[move])
        ate = nh in set(apples_t)
        nb = (nh,) + body if ate else (nh,) + body[:-1]
        return nh, ate, nb

    def bfs(self, start, blocked):
        if not self.in_bounds(start) or start in blocked:
            return {}
        q = deque([start])
        dist = {start: 0}
        while q:
            p = q.popleft()
            nd = dist[p] + 1
            for dx, dy in DELTA.values():
                np = (p[0] + dx, p[1] + dy)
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

    def static_penalty(self, body, other, apples_t, move):
        nh, ate, nb = self.body_after(body, move, apples_t)
        if not self.in_bounds(nh):
            return -30_000_000
        p = 0
        if nh in nb[1:]:
            p -= 25_000_000
        if len(other) > 1:
            if nh in other[:-1]:
                p -= 24_000_000
            elif nh == other[-1]:
                p -= 45_000
        elif nh == other[0]:
            p -= 24_000_000
        return p

    def plausible_moves(self, body, other, apples_t):
        out = []
        apples = set(apples_t)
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

    def blocked_for_us_after(self, us, op, apples_t, move, full_opp=False):
        nh, ate, nb = self.body_after(us, move, apples_t)
        blocked = set(nb[1:])
        blocked |= set(op if full_opp else op[:-1])
        if not ate and len(us) > 1:
            blocked.discard(us[-1])
        if (not full_opp) and len(op) > 1:
            blocked.discard(op[-1])
        return nh, ate, nb, blocked

    def current_dist_maps(self, st):
        us, op, apples_t, *_ = st
        bu = set(us[1:-1]) | set(op[:-1])
        bo = set(op[1:-1]) | set(us[:-1])
        return self.bfs(us[0], bu), self.bfs(op[0], bo)

    def basic_safe(self, st, move, reject_h2h=True):
        us, op, apples_t, uss, ops, turn, *_ = st
        if self.static_penalty(us, op, apples_t, move) < -5_000_000:
            return False
        nh = add(us[0], DELTA[move])
        if reject_h2h and uss <= ops:
            for om in self.plausible_moves(op, us, apples_t) or DIRS:
                if add(op[0], DELTA[om]) == nh:
                    return False
        return True

    def immediate_safe(self, st, move, relaxed_far=False):
        us, op, apples_t, uss, ops, turn, *_ = st
        if self.static_penalty(us, op, apples_t, move) < -5_000_000:
            return False

        hdist = manhattan(us[0], op[0])
        op_moves = self.plausible_moves(op, us, apples_t) or list(DIRS)

        if relaxed_far and hdist >= 6:
            nh = add(us[0], DELTA[move])
            for om in op_moves:
                if add(op[0], DELTA[om]) == nh and uss <= ops:
                    return False
            return True

        if hdist >= 7:
            ordered = self.ordered_op_moves(st)
            keep = set(ordered[:2])
            nh = add(us[0], DELTA[move])
            for om in op_moves:
                if add(op[0], DELTA[om]) == nh:
                    keep.add(om)
            op_moves = [m for m in ordered if m in keep] or ordered[:2]

        for om in op_moves:
            ns = self.step(st, move, om)
            if not ns[6] and ns[7]:
                return False
            if not ns[6] and not ns[7] and uss <= ops:
                return False
        return True

    def route_potential(self, head, apples):
        rem = list(apples)
        cur = head
        total = 0
        val = 0.0
        disc = 1.0
        for _ in range(min(5, len(rem))):
            bi = 0
            bd = 10**9
            for i, a in enumerate(rem):
                d = manhattan(cur, a)
                if d < bd:
                    bd = d
                    bi = i
            a = rem.pop(bi)
            total += bd
            val += disc * (1300.0 / (total + 1))
            disc *= 0.67
            cur = a
        return val

    def chamber_value_after(self, body, other, apples_t, move):
        nh, ate, nb = self.body_after(body, move, apples_t)
        if not self.in_bounds(nh):
            return -1_000_000
        blocked = set(nb[1:]) | set(other)
        if not ate and len(body) > 1:
            blocked.discard(body[-1])
        if len(other) > 1:
            blocked.discard(other[-1])
        dm = self.bfs(nh, blocked)
        space = len(dm)
        val = 1500 * space
        need = len(nb) + 3
        if space < need:
            val -= 360_000 * (need - space)
        tail = nb[-1] if nb else None
        if tail in dm:
            val += 120_000
        elif space < len(nb) + 8:
            val -= 160_000
        exits = 0
        for d in DELTA.values():
            np = add(nh, d)
            if self.in_bounds(np) and np not in blocked:
                exits += 1
        if exits <= 1 and space < 18:
            val -= 220_000
        return val

    def opponent_raw(self, st, move):
        us, op, apples, uss, ops, turn, *_ = st
        nh = add(op[0], DELTA[move])
        k = self.static_penalty(op, us, apples, move)
        if k < -5_000_000:
            return k

        hdist = manhattan(us[0], op[0])
        score_diff = uss - ops
        apples_set = set(apples)
        if nh in apples_set:
            k += 220_000
            if ops <= uss:
                k += 40_000

        if apples:
            dmin = min(manhattan(nh, a) for a in apples)
            k -= 120 * dmin
            for a in apples:
                da = manhattan(nh, a)
                db = manhattan(us[0], a)
                if da < db:
                    k += max(0, 1300 - 140 * da)
                elif da == db:
                    k += 120
            k += 45 * self.route_potential(nh, apples)

        k += 0.25 * self.chamber_value_after(op, us, apples, move)

        if hdist <= 5:
            for mm in DIRS:
                if add(us[0], DELTA[mm]) == nh:
                    k += 35_000 if ops >= uss else -35_000

        k += min(nh[0], self.W - 1 - nh[0], nh[1], self.H - 1 - nh[1]) * 30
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
        if hdist >= 8:
            return moves[:2 if depth <= 2 else 3]
        if hdist >= 6:
            return moves[:3]
        return moves

    def close_escape_value(self, st, move):
        us, op, apples_t, uss, ops, turn, *_ = st
        nh, ate, nb = self.body_after(us, move, apples_t)
        if not self.in_bounds(nh):
            return -30_000_000
        if self.static_penalty(us, op, apples_t, move) < -5_000_000:
            return -25_000_000

        hdist = manhattan(us[0], op[0])
        if hdist > 5:
            return 0.0

        curd = hdist
        nd = manhattan(nh, op[0])
        val = 170_000 * (nd - curd)

        op_next = {add(op[0], DELTA[om]) for om in (self.plausible_moves(op, us, apples_t) or DIRS)}
        if nh in op_next:
            val -= 950_000 if uss <= ops else 170_000
        if nd <= 1:
            val -= 520_000 if uss <= ops else 90_000
        elif nd == 2:
            val -= 100_000 if uss <= ops else 18_000
        if nd >= 3 and curd <= 2:
            val += 220_000
        if nd >= 4 and curd <= 3:
            val += 100_000

        blocked = set(nb[1:]) | set(op)
        if not ate and len(us) > 1:
            blocked.discard(us[-1])
        if len(op) > 1:
            blocked.discard(op[-1])
        space = self.flood(nh, blocked)
        val += 4200 * space
        if space < len(nb) + 4:
            val -= 260_000 * (len(nb) + 4 - space)

        return val

    def evaluate(self, st):
        tv = self.terminal_value(st)
        if tv is not None:
            return tv

        us, op, apples_t, uss, ops, turn, ua, oa = st
        score_diff = uss - ops
        remaining = max(0, self.max_turns - turn)
        hdist = manhattan(us[0], op[0])
        separated = hdist >= 5
        trailing = score_diff < 0

        du, do = self.current_dist_maps(st)
        u_space = len(du)
        o_space = len(do)
        u_mob = len(self.plausible_moves(us, op, apples_t))
        o_mob = len(self.plausible_moves(op, us, apples_t))

        score_weight = 17_000
        if remaining <= 45:
            score_weight += 1800
        if remaining <= 30:
            score_weight += 2300
        if remaining <= 15:
            score_weight += 3500
        if trailing and separated:
            score_weight += 3800
        val = score_weight * score_diff

        val += 90 * (u_space - o_space)
        val += 520 * (u_mob - o_mob)
        if u_space < len(us) + 3:
            val -= 2800 * (len(us) + 3 - u_space)
        if o_space < len(op) + 3:
            val += 1900 * (len(op) + 3 - o_space)

        if hdist <= 5:
            val += self.close_escape_value(st, "UP") * 0.0
            val += 900 * (u_mob - o_mob)
            if score_diff <= 0:
                val -= 1100 * max(0, 4 - hdist)
            u_next = {add(us[0], DELTA[m]) for m in self.plausible_moves(us, op, apples_t)}
            o_next = {add(op[0], DELTA[m]) for m in self.plausible_moves(op, us, apples_t)}
            val += (-1300 if score_diff <= 0 else 90) * len(u_next & o_next)

        if apples_t:
            race = 2.0
            if separated:
                race += 1.4
            if trailing:
                race += min(2.3, 0.65 * (-score_diff))
            if remaining <= 45 and score_diff <= 0:
                race += 1.0

            closest_u = 999
            closest_o = 999
            closer_u = 0
            closer_o = 0
            apple_score = 0.0

            for a in apples_t:
                da = du.get(a)
                db = do.get(a)
                if da is not None:
                    closest_u = min(closest_u, da)
                    apple_score += race * (3800.0 / (da + 1))
                    if trailing and da <= 8:
                        apple_score += 2600.0 / (da + 1)
                else:
                    apple_score -= 300

                if db is not None:
                    closest_o = min(closest_o, db)
                    apple_score -= (1550.0 / (db + 1)) * (1.15 if score_diff <= 0 else 0.9)
                else:
                    apple_score += 160

                if da is not None and (db is None or da < db):
                    closer_u += 1
                    margin = 8 if db is None else min(8, db - da)
                    apple_score += race * (1300 + 190 * margin)
                    if trailing:
                        apple_score += 600 / (da + 1)
                elif db is not None and (da is None or db < da):
                    closer_o += 1
                    margin = 8 if da is None else min(8, da - db)
                    loss = 520 + 90 * margin
                    if trailing and separated:
                        loss *= 0.75
                    apple_score -= loss
                else:
                    if da is not None:
                        apple_score += 450 if score_diff <= 0 else 80

            if closest_u < 999 and closest_o < 999:
                apple_score += race * 480 * (closest_o - closest_u)
                if trailing and separated:
                    apple_score += 420 * (closest_o - closest_u)

            apple_score += race * 850 * closer_u - 280 * closer_o
            apple_score += (260 + (220 if separated else 0) + (300 if trailing else 0)) * (
                self.route_potential(us[0], apples_t) - self.route_potential(op[0], apples_t)
            )
            val += apple_score

        return val

    def ordered_my_moves(self, st):
        us, op, apples, uss, ops, turn, *_ = st
        apples_set = set(apples)
        score_diff = uss - ops
        hdist = manhattan(us[0], op[0])
        separated = hdist >= 5
        trailing = score_diff < 0
        remaining = max(0, self.max_turns - turn)

        def key(m):
            nh = add(us[0], DELTA[m])
            k = self.static_penalty(us, op, apples, m)
            if k < -5_000_000:
                return k + self.bias(st, m)

            ate = nh in apples_set
            if ate:
                k += 420_000
                if trailing:
                    k += 320_000 * min(4, -score_diff)
                elif score_diff == 0:
                    k += 120_000
                if remaining <= 45:
                    k += 180_000

            if apples:
                dmin = min(manhattan(nh, a) for a in apples)
                pull = 160 + (160 if separated else 0)
                if trailing:
                    pull += min(260, 80 * (-score_diff))
                if remaining <= 45 and score_diff <= 0:
                    pull += 110
                k -= pull * dmin

                for a in apples:
                    da = manhattan(nh, a)
                    db = manhattan(op[0], a)
                    if da < db:
                        mult = 1.25 if trailing else (0.9 if separated else 0.55)
                        k += max(0, 1600 - 180 * da) * mult
                    elif da == db:
                        k += 380 if (trailing or separated) else 80
                    elif trailing and separated and da <= 6:
                        k += max(0, 1250 - 145 * da)

                k += (160 if trailing or separated else 45) * self.route_potential(nh, apples)

            k += 0.30 * self.chamber_value_after(us, op, apples, m)

            if hdist <= 5:
                k += self.close_escape_value(st, m)
                for om in DIRS:
                    if add(op[0], DELTA[om]) == nh:
                        k -= 150_000 if uss > ops else 650_000

            k += min(nh[0], self.W - 1 - nh[0], nh[1], self.H - 1 - nh[1]) * 28
            k += self.bias(st, m)
            return k

        moves = list(DIRS)
        moves.sort(key=key, reverse=True)
        return moves

    def separated_intent(self, st):
        us, op, apples, uss, ops, turn, *_ = st
        hdist = manhattan(us[0], op[0])
        score_diff = uss - ops
        remaining = max(0, self.max_turns - turn)
        if hdist <= 4:
            return 0.0
        if hdist == 5:
            return 0.45 if score_diff < 0 else 0.28
        lam = 0.92
        if hdist >= 8:
            lam += 0.04
        if score_diff < 0:
            lam += min(0.06, 0.03 * (-score_diff))
        elif score_diff > 0:
            lam -= min(0.20, 0.05 * score_diff)
        if remaining <= 12:
            lam -= 0.06
        return max(0.0, min(0.98, lam))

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
        intent = 0.82 * avg + 0.18 * plausible_worst
        return (1.0 - lam) * worst + lam * intent

    def search(self, st, depth, alpha=-math.inf, beta=math.inf):
        self.check_time()
        tv = self.terminal_value(st)
        if tv is not None:
            return tv
        if depth <= 0:
            return self.evaluate(st)

        key = (st, depth)
        if key in self.cache:
            return self.cache[key]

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
                strict_worst = min(strict_worst, val)
                if lam <= 0.001 and strict_worst <= alpha:
                    break
                if lam > 0.001 and strict_worst < alpha - 4_500_000:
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

    def safe_reply_count(self, st):
        cnt = 0
        for m in DIRS:
            if self.immediate_safe(st, m):
                cnt += 1
        return cnt

    def tactical_contact_value(self, st, move):
        us, op, apples_t, uss, ops, turn, *_ = st
        score_diff = uss - ops
        nh, ate, nb = self.body_after(us, move, apples_t)

        if self.static_penalty(us, op, apples_t, move) < -5_000_000:
            return -60_000_000
        if not self.immediate_safe(st, move):
            return -55_000_000

        op_plaus = self.plausible_moves(op, us, apples_t) or list(DIRS)
        op_next = {add(op[0], DELTA[om]) for om in op_plaus}
        pre = 0.0
        if nh in op_next:
            pre -= 1_500_000 if score_diff <= 0 else 180_000

        blocked = set(nb[1:]) | set(op)
        if not ate and len(us) > 1:
            blocked.discard(us[-1])
        if len(op) > 1:
            blocked.discard(op[-1])
        if self.in_bounds(nh):
            space = self.flood(nh, blocked)
            pre += 5300 * space
            if space < len(nb) + 4:
                pre -= 420_000 * (len(nb) + 4 - space)

        worst = math.inf
        vals = []
        for om in op_plaus:
            ns = self.step(st, move, om)
            tv = self.terminal_value(ns)
            if tv is not None:
                v = tv
            else:
                nus, nop, napples, nuss, nops, *_ = ns
                v = 0.0
                replies = self.safe_reply_count(ns)
                if replies <= 0:
                    v -= 8_000_000
                elif replies == 1 and nuss <= nops:
                    v -= 900_000
                else:
                    v += 120_000 * min(3, replies)

                if napples and nuss <= nops:
                    our_adj_apples = [a for a in napples if manhattan(nus[0], a) == 1]
                    opp_adj = {add(nop[0], DELTA[x]) for x in (self.plausible_moves(nop, nus, napples) or DIRS)}
                    for a in our_adj_apples:
                        if a in opp_adj:
                            v -= 760_000

                try:
                    self.cache.clear()
                    v += self.search(ns, 2, -math.inf, math.inf)
                except SearchTimeout:
                    raise
                except Exception:
                    v += self.evaluate(ns)
            vals.append(v)
            worst = min(worst, v)

        if worst is math.inf:
            worst = -50_000_000
        if len(vals) > 1 and score_diff > 0:
            raws = [self.opponent_raw(st, om) for om in op_plaus]
            ranked = sorted(range(len(vals)), key=lambda i: raws[i], reverse=True)
            likely = min(vals[i] for i in ranked[: min(2, len(ranked))])
            worst = 0.80 * worst + 0.20 * likely

        return worst + pre + self.close_escape_value(st, move) + self.bias(st, move)

    def close_contact_override(self, st):
        us, op, apples_t, uss, ops, turn, *_ = st
        if manhattan(us[0], op[0]) > 4:
            return None

        cand = []
        for m in DIRS:
            if time.perf_counter() > self.deadline:
                break
            v = self.tactical_contact_value(st, m)
            if v > -50_000_000:
                cand.append((v, m))
        if not cand:
            return None
        cand.sort(reverse=True)

        if uss <= ops and len(cand) >= 2:
            best_v, best_m = cand[0]
            best_d = manhattan(add(us[0], DELTA[best_m]), op[0])
            for v, m in cand[1:]:
                nd = manhattan(add(us[0], DELTA[m]), op[0])
                if nd > best_d and best_v - v < 180_000:
                    return m
        return cand[0][1]

    def endgame_race_override(self, st):
        """Aggressive separated race mode.

        This is intentionally less adversarial than minimax when heads are far
        apart and we are tied/trailing late.  It uses true BFS from the candidate
        next head, values apples by arrival time and opponent margin, and has
        explicit chamber/tail safety so we do not loiter in a corridor.
        """
        us, op, apples_t, uss, ops, turn, *_ = st
        if not apples_t:
            return None

        score_diff = uss - ops
        remaining = max(0, self.max_turns - turn)
        hdist = manhattan(us[0], op[0])

        if hdist < 5:
            return None
        if not (turn >= 38 and score_diff <= 1 or remaining <= 55 and score_diff <= 0):
            return None

        apples = set(apples_t)
        du_cur, do_cur = self.current_dist_maps(st)
        nearest_before = min((du_cur.get(a, 999) for a in apples_t), default=999)

        best_m = None
        best_v = -10**18

        for m in DIRS:
            if not self.basic_safe(st, m, reject_h2h=True):
                continue
            if not self.immediate_safe(st, m, relaxed_far=True):
                continue

            nh, ate, nb, blocked_rel = self.blocked_for_us_after(us, op, apples_t, m, full_opp=False)
            if not self.in_bounds(nh):
                continue

            dist = self.bfs(nh, blocked_rel)
            if not dist:
                continue

            blocked_strict = set(nb[1:]) | set(op)
            if not ate and len(us) > 1:
                blocked_strict.discard(us[-1])
            if len(op) > 1:
                blocked_strict.discard(op[-1])
            strict_dist = self.bfs(nh, blocked_strict)
            strict_space = len(strict_dist)

            val = 0.0
            if ate:
                val += 1_850_000
                if score_diff < 0:
                    val += 750_000 + 180_000 * min(4, -score_diff)
                elif score_diff == 0:
                    val += 320_000
                if remaining <= 45:
                    val += 280_000

            need = len(nb) + 3
            val += min(260_000, 3700 * strict_space)
            if strict_space < need:
                val -= 850_000 * (need - strict_space)
            elif strict_space < need + 5:
                val -= 95_000 * (need + 5 - strict_space)

            tail = nb[-1]
            if tail in strict_dist or tail in dist:
                val += 170_000
            elif strict_space < len(nb) + 9:
                val -= 260_000

            exits = 0
            for d in DELTA.values():
                np = add(nh, d)
                if self.in_bounds(np) and np not in blocked_strict:
                    exits += 1
            if exits <= 1 and strict_space < 20:
                val -= 260_000
            elif exits >= 3:
                val += 60_000

            nearest_after = min((dist.get(a, 999) for a in apples_t), default=999)
            if nearest_after + 1 <= nearest_before:
                val += 360_000
            else:
                val -= 145_000 * min(5, nearest_after + 1 - nearest_before)

            # Avoid useless right-wall/corridor loitering when it does not
            # improve apple distance.  This is soft: top-right apples remain
            # attractive if BFS says we are actually going there.
            if score_diff <= 0 and nh[0] >= self.W - 2 and nearest_after >= nearest_before:
                val -= 210_000
            if score_diff <= 0 and nh[0] >= self.W - 2 and exits <= 2 and strict_space < 25:
                val -= 160_000

            # Score all reachable apples.  Arrival from current turn is dist+1
            # except an eaten apple has dist 0 and scores immediately.
            target_best = -10**12
            target_second = -10**12
            for a in apples_t:
                da = dist.get(a)
                if da is None:
                    continue
                our_arrival = da + 1
                opp_d = do_cur.get(a)
                if opp_d is None:
                    opp_eff = manhattan(op[0], a) + 4
                else:
                    opp_eff = opp_d
                margin = opp_eff - our_arrival

                tv = 0.0
                tv += 720_000.0 / (da + 1)
                tv -= 42_000 * da

                if da == 0:
                    tv += 1_350_000

                if margin >= 0:
                    tv += 330_000 + 70_000 * min(8, margin)
                    if score_diff < 0:
                        tv += 260_000 + 70_000 * min(4, -score_diff)
                    elif score_diff == 0:
                        tv += 110_000
                elif margin == -1:
                    tv += 70_000 if score_diff < 0 else -20_000
                else:
                    # Still permit attacking a slightly contested apple while
                    # trailing, but do not race to clearly lost fruit.
                    penalty = 75_000 * min(8, -margin)
                    if score_diff < 0:
                        penalty *= 0.72
                    tv -= penalty

                if remaining <= 45 and score_diff <= 0:
                    tv += 185_000.0 / (da + 1)
                if da <= 2:
                    tv += 180_000
                elif da <= 5:
                    tv += 65_000

                # Prefer clusters after this target.
                cluster = 0.0
                for b in apples_t:
                    if b != a:
                        cluster += 1.0 / (manhattan(a, b) + 1)
                tv += 45_000 * cluster

                if tv > target_best:
                    target_second = target_best
                    target_best = tv
                elif tv > target_second:
                    target_second = tv

            if target_best < -10**11:
                val -= 450_000
            else:
                val += target_best + 0.30 * max(-250_000, target_second)

            val += 180 * self.route_potential(nh, apples_t)
            val += self.close_escape_value(st, m)
            val += self.bias(st, m)

            if val > best_v:
                best_v = val
                best_m = m

        if best_m is None:
            return None

        # Do not override if the selected move is only marginally safe.
        nh, ate, nb, _ = self.blocked_for_us_after(us, op, apples_t, best_m, full_opp=True)
        if self.in_bounds(nh):
            blocked = set(nb[1:]) | set(op)
            if not ate and len(us) > 1:
                blocked.discard(us[-1])
            if len(op) > 1:
                blocked.discard(op[-1])
            if self.flood(nh, blocked) < len(nb) + 1:
                return None

        return best_m

    def apple_race_fallback(self, st, current_move=None, force=False):
        us, op, apples_t, uss, ops, turn, *_ = st
        if not apples_t:
            return None
        score_diff = uss - ops
        hdist = manhattan(us[0], op[0])
        remaining = max(0, self.max_turns - turn)
        if not force and not (hdist >= 5 and (score_diff <= 0 or remaining <= 45)):
            return None

        best_m = None
        best_v = -10**18
        for m in DIRS:
            if not self.immediate_safe(st, m, relaxed_far=True):
                continue
            nh, ate, nb, blocked = self.blocked_for_us_after(us, op, apples_t, m, full_opp=False)
            dm = self.bfs(nh, blocked)
            if not dm:
                continue
            val = 0.0
            if ate:
                val += 1_500_000 + (600_000 if score_diff < 0 else 150_000)
            nearest = min((dm.get(a, 999) for a in apples_t), default=999)
            val -= 75_000 * nearest
            for a in apples_t:
                da = dm.get(a)
                if da is None:
                    continue
                val += 520_000 / (da + 1)
                oppd = manhattan(op[0], a)
                val += 55_000 * min(8, oppd - (da + 1))
            val += self.chamber_value_after(us, op, apples_t, m)
            val += self.bias(st, m)
            if val > best_v:
                best_v = val
                best_m = m
        return best_m

    def emergency_move(self, st):
        us, op, apples_t, uss, ops, turn, *_ = st
        apples = set(apples_t)
        best = None
        best_score = -10**18
        hdist = manhattan(us[0], op[0])
        trailing = uss < ops
        separated = hdist >= 5

        for m in DIRS:
            nh = add(us[0], DELTA[m])
            ate = nh in apples
            nb = (nh,) + us if ate else (nh,) + us[:-1]
            score = 0.0

            score += self.static_penalty(us, op, apples_t, m)
            if nh in apples:
                score += 900_000 + (420_000 if trailing else 90_000)

            worst = math.inf
            for om in DIRS:
                try:
                    v = self.evaluate(self.step(st, m, om))
                except Exception:
                    v = -10**12
                worst = min(worst, v)
            score += worst

            if hdist <= 5:
                score += self.close_escape_value(st, m)
                for om in DIRS:
                    if add(op[0], DELTA[om]) == nh:
                        score -= 170_000 if uss > ops else 800_000

            if self.in_bounds(nh):
                blocked = set(nb[1:]) | set(op)
                if not ate and len(us) > 1:
                    blocked.discard(us[-1])
                if len(op) > 1:
                    blocked.discard(op[-1])
                dm = self.bfs(nh, blocked)
                space = len(dm)
                score += 1800 * space
                if space < len(nb) + 2:
                    score -= 350_000 * (len(nb) + 2 - space)
                if nb and nb[-1] in dm:
                    score += 110_000

            if apples:
                pull = 260 if trailing or separated else 120
                score -= pull * min(manhattan(nh, a) for a in apples)
                score += (125 if trailing or separated else 35) * self.route_potential(nh, apples)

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

    us, op, apples_t, uss, ops, turn, *_ = st
    score_diff = uss - ops
    hdist = manhattan(us[0], op[0])
    remaining = int(state.get("max_turns", 100)) - int(state.get("turn", 0))
    total_len = len(us) + len(op)

    # Close head contact remains strict worst-case.
    try:
        close = eng.close_contact_override(st)
        if close in DELTA:
            return {"move": close, "revise": False}
    except SearchTimeout:
        pass
    except Exception:
        pass

    # New late-game separated race mode: choose a true-BFS apple plan before
    # minimax can over-conserve around remote unlikely opponent lines.
    try:
        race = eng.endgame_race_override(st)
        if race in DELTA:
            return {"move": race, "revise": False}
    except SearchTimeout:
        pass
    except Exception:
        pass

    # If tied/trailing and separated, still strongly prefer apple progress.
    try:
        race2 = eng.apple_race_fallback(
            st,
            current_move=None,
            force=(hdist >= 5 and (score_diff <= 0 or remaining <= 55)),
        )
        if race2 in DELTA:
            return {"move": race2, "revise": False}
    except Exception:
        pass

    best = eng.emergency_move(st)
    best_val = -math.inf

    max_depth = 4
    if hdist <= 5 and total_len <= 34 and turn >= 5:
        max_depth = 5
    if remaining <= 10 and total_len <= 44:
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

    # Post-search race veto: if minimax picked a loitering move while we need
    # apples, replace it with the explicit BFS race move.
    try:
        race = eng.endgame_race_override(st)
        if race in DELTA:
            best = race
        else:
            race2 = eng.apple_race_fallback(st, current_move=best, force=False)
            if race2 in DELTA:
                best = race2
    except Exception:
        pass

    try:
        if hdist <= 4:
            close = eng.close_contact_override(st)
            if close in DELTA:
                best = close
    except Exception:
        pass

    if best not in DELTA:
        best = eng.emergency_move(st)

    return {"move": best, "revise": False}
