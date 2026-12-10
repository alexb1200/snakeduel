# policy.py
# Frozen SnakeDuel policy: no LLM, no revisions.
# Aggressive apple-racing with exact immediate collision checks, shallow
# simultaneous search, flood-fill trap avoidance, and score-aware contact play.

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

WIN = 100_000_000
SCORE_WIN = 45_000_000


class Timeout(Exception):
    pass


def add(p, d):
    return (p[0] + d[0], p[1] + d[1])


def md(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class Bot:
    def __init__(self, state):
        self.W = int(state.get("width", 10))
        self.H = int(state.get("height", 10))
        self.max_turns = int(state.get("max_turns", 100))
        self.target = int(state.get("apple_target", 50))
        self.t0 = time.perf_counter()
        self.deadline = self.t0 + 1.72
        self.nodes = 0
        self.cache = {}
        self.secret = self._secret()

    def _secret(self):
        path = "snake_duel_secret.txt"
        try:
            with open(path, "r", encoding="utf-8") as f:
                return int(f.read().strip())
        except Exception:
            v = time.time_ns()
            try:
                v ^= int.from_bytes(os.urandom(8), "little")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(str(v))
            except Exception:
                pass
            return v

    def tick(self):
        self.nodes += 1
        if (self.nodes & 255) == 0 and time.perf_counter() > self.deadline:
            raise Timeout()

    def inside(self, p):
        return 0 <= p[0] < self.W and 0 <= p[1] < self.H

    def norm(self, state):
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

    def bias(self, st, m):
        us, op, apples, uss, ops, turn, *_ = st
        x = self.secret ^ (turn * 0x9E3779B97F4A7C15)
        x ^= (us[0][0] + 17 * us[0][1] + 257 * op[0][0] + 4099 * op[0][1])
        x ^= uss * 99991 + ops * 104729 + DIRS.index(m) * 65537
        for a in apples:
            x ^= (a[0] * 1000003 + a[1] * 917551)
            x = ((x << 13) ^ (x >> 7) ^ 0xD6E8FEB86659FD93) & ((1 << 64) - 1)
        return ((x % 2001) - 1000) / 1000.0

    def terminal(self, st):
        us, op, apples, uss, ops, turn, ua, oa = st
        if not ua or not oa:
            if ua and not oa:
                return WIN + 60_000 * (uss - ops)
            if oa and not ua:
                return -WIN + 60_000 * (uss - ops)
            if uss > ops:
                return WIN // 2 + 90_000 * (uss - ops)
            if uss < ops:
                return -WIN // 2 + 90_000 * (uss - ops)
            return 0
        if uss >= self.target or ops >= self.target or turn >= self.max_turns:
            if uss > ops:
                return SCORE_WIN + 100_000 * (uss - ops)
            if uss < ops:
                return -SCORE_WIN + 100_000 * (uss - ops)
            return 0
        return None

    def body_after(self, body, move, apples):
        nh = add(body[0], DELTA[move])
        ate = nh in apples
        nb = (nh,) + body if ate else (nh,) + body[:-1]
        return nh, ate, nb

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

        udead = not self.inside(uh)
        odead = not self.inside(oh)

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
        if not self.inside(start) or start in blocked:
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

    def static_ok(self, body, other, apples_t, move):
        apples = set(apples_t)
        nh, ate, nb = self.body_after(body, move, apples)
        if not self.inside(nh):
            return False
        if nh in nb[1:]:
            return False
        # Opponent tail may vacate; exact eating/tail-stays is handled by step.
        if len(other) > 1:
            if nh in other[:-1]:
                return False
        elif nh == other[0]:
            return False
        return True

    def legalish(self, body, other, apples_t):
        out = [m for m in DIRS if self.static_ok(body, other, apples_t, m)]
        return out

    def flood_after(self, body, other, apples_t, move, strict=True):
        apples = set(apples_t)
        nh, ate, nb = self.body_after(body, move, apples)
        if not self.inside(nh):
            return 0, {}, nb
        blocked = set(nb[1:])
        if strict:
            blocked |= set(other)
        else:
            blocked |= set(other[:-1] if len(other) > 1 else other)
        if not ate and len(body) > 1:
            blocked.discard(body[-1])
        if len(other) > 1:
            blocked.discard(other[-1])
        dm = self.bfs(nh, blocked)
        return len(dm), dm, nb

    def dist_maps(self, st):
        us, op, apples, *_ = st
        bu = set(us[1:-1]) | set(op[:-1])
        bo = set(op[1:-1]) | set(us[:-1])
        return self.bfs(us[0], bu), self.bfs(op[0], bo)

    def route_potential(self, head, apples):
        rem = list(apples)
        cur = head
        total = 0
        val = 0.0
        disc = 1.0
        for _ in range(min(5, len(rem))):
            bi = 0
            bd = 999
            for i, a in enumerate(rem):
                d = md(cur, a)
                if d < bd:
                    bd = d
                    bi = i
            a = rem.pop(bi)
            total += bd
            val += disc / (total + 1)
            disc *= 0.68
            cur = a
        return val

    def opponent_raw(self, st, m):
        us, op, apples, uss, ops, turn, *_ = st
        if not self.static_ok(op, us, apples, m):
            return -1e15
        nh, ate, nb = self.body_after(op, m, set(apples))
        val = 0.0
        if ate:
            val += 1_400_000
        if apples:
            val -= 70_000 * min(md(nh, a) for a in apples)
            du, do = self.dist_maps(st)
            for a in apples:
                da = md(nh, a)
                db = du.get(a, md(us[0], a) + 3)
                val += 260_000 / (da + 1)
                if da < db:
                    val += 130_000 + 20_000 * min(8, db - da)
                elif da == db:
                    val += 35_000
        sp, _, _ = self.flood_after(op, us, apples, m, strict=False)
        val += 5_000 * sp
        if sp < len(nb) + 2:
            val -= 450_000 * (len(nb) + 2 - sp)
        if md(us[0], op[0]) <= 5:
            for mm in self.legalish(us, op, apples) or DIRS:
                if add(us[0], DELTA[mm]) == nh:
                    val += 160_000 if ops >= uss else -40_000
        val += 5_000 * min(nh[0], self.W - 1 - nh[0], nh[1], self.H - 1 - nh[1])
        return val

    def ordered_op(self, st):
        us, op, apples, *_ = st
        moves = self.legalish(op, us, apples) or list(DIRS)
        moves.sort(key=lambda m: self.opponent_raw(st, m), reverse=True)
        return moves

    def immediate_safe(self, st, m, hard=False):
        us, op, apples, uss, ops, turn, *_ = st
        if not self.static_ok(us, op, apples, m):
            return False
        nh = add(us[0], DELTA[m])
        hdist = md(us[0], op[0])
        op_moves = self.legalish(op, us, apples) or list(DIRS)

        for om in op_moves:
            oh = add(op[0], DELTA[om])
            if nh == oh and uss <= ops:
                return False
            if hard or hdist <= 6:
                ns = self.step(st, m, om)
                if not ns[6] and ns[7]:
                    return False
                if not ns[6] and not ns[7] and uss <= ops:
                    return False
        return True

    def one_features(self, st, m):
        us, op, apples, uss, ops, turn, *_ = st
        if not self.static_ok(us, op, apples, m):
            return -1e18

        score_diff = uss - ops
        remaining = self.max_turns - turn
        nh, ate, nb = self.body_after(us, m, set(apples))
        val = self.bias(st, m)

        if ate:
            val += 2_400_000
            if score_diff <= 0:
                val += 800_000 + 200_000 * min(4, -score_diff)
            if remaining <= 35:
                val += 600_000

        strict_space, strict_dm, _ = self.flood_after(us, op, apples, m, strict=True)
        loose_space, loose_dm, _ = self.flood_after(us, op, apples, m, strict=False)
        need = len(nb) + 3
        val += 7_000 * strict_space + 1_500 * loose_space
        if strict_space < need:
            val -= 850_000 * (need - strict_space)
        elif strict_space < need + 5:
            val -= 95_000 * (need + 5 - strict_space)
        if nb[-1] in strict_dm or nb[-1] in loose_dm:
            val += 190_000
        elif strict_space < len(nb) + 10:
            val -= 300_000

        exits = 0
        blocked = set(nb[1:]) | set(op)
        if not ate and len(us) > 1:
            blocked.discard(us[-1])
        if len(op) > 1:
            blocked.discard(op[-1])
        for d in DELTA.values():
            np = add(nh, d)
            if self.inside(np) and np not in blocked:
                exits += 1
        if exits <= 1 and strict_space < 24:
            val -= 280_000
        elif exits >= 3:
            val += 55_000

        if apples:
            du, do = self.dist_maps(st)
            nearest_before = min((du.get(a, 999) for a in apples), default=999)
            nearest_after = min((loose_dm.get(a, 999) for a in apples), default=999)
            if nearest_after + 1 <= nearest_before:
                val += 360_000
            else:
                val -= 100_000 * min(5, nearest_after + 1 - nearest_before)

            race_mult = 1.25
            if score_diff < 0:
                race_mult += min(0.85, 0.22 * (-score_diff))
            if remaining <= 45 and score_diff <= 0:
                race_mult += 0.55
            if md(us[0], op[0]) >= 6:
                race_mult += 0.25

            best_target = -1e15
            second = -1e15
            for a in apples:
                da = loose_dm.get(a)
                if da is None:
                    continue
                od = do.get(a)
                if od is None:
                    od = md(op[0], a) + 4
                our_arrival = da + 1
                margin = od - our_arrival
                tv = 720_000 / (da + 1) - 31_000 * da
                if margin >= 0:
                    tv += 360_000 + 70_000 * min(8, margin)
                    if score_diff <= 0:
                        tv += 180_000
                elif margin == -1:
                    tv += 35_000 if score_diff <= 0 else -30_000
                else:
                    tv -= 70_000 * min(8, -margin)
                if da <= 2:
                    tv += 190_000
                cluster = 0.0
                for b in apples:
                    if b != a:
                        cluster += 1.0 / (md(a, b) + 1)
                tv += 42_000 * cluster
                if tv > best_target:
                    second = best_target
                    best_target = tv
                elif tv > second:
                    second = tv
            if best_target > -1e14:
                val += race_mult * (best_target + 0.22 * max(-250_000, second))
            val += 170_000 * self.route_potential(nh, apples)

        op_moves = self.legalish(op, us, apples) or list(DIRS)
        op_next = {add(op[0], DELTA[om]) for om in op_moves}
        if nh in op_next:
            val -= 1_500_000 if score_diff <= 0 else 120_000

        hdist = md(us[0], op[0])
        new_hdist = md(nh, op[0])
        if hdist <= 5:
            if score_diff <= 0:
                val += 170_000 * (new_hdist - hdist)
                val -= 125_000 * max(0, 3 - new_hdist)
            else:
                val += 20_000 * (new_hdist - hdist)

        val += 7_000 * min(nh[0], self.W - 1 - nh[0], nh[1], self.H - 1 - nh[1])
        return val

    def eval(self, st):
        self.tick()
        tv = self.terminal(st)
        if tv is not None:
            return tv

        us, op, apples, uss, ops, turn, *_ = st
        score_diff = uss - ops
        remaining = self.max_turns - turn
        hdist = md(us[0], op[0])

        score_w = 280_000
        if remaining <= 50:
            score_w += 60_000
        if remaining <= 25:
            score_w += 110_000
        if remaining <= 10:
            score_w += 220_000
        val = score_w * score_diff

        du, do = self.dist_maps(st)
        u_space = len(du)
        o_space = len(do)
        u_mob = len(self.legalish(us, op, apples))
        o_mob = len(self.legalish(op, us, apples))

        val += 4_000 * (u_space - o_space)
        val += 28_000 * (u_mob - o_mob)
        if u_space < len(us) + 3:
            val -= 320_000 * (len(us) + 3 - u_space)
        if o_space < len(op) + 3:
            val += 210_000 * (len(op) + 3 - o_space)

        if apples:
            race_mult = 1.0
            if hdist >= 5:
                race_mult += 0.45
            if score_diff < 0:
                race_mult += min(0.85, 0.20 * (-score_diff))
            if remaining <= 45 and score_diff <= 0:
                race_mult += 0.45

            cu = 999
            co = 999
            closer_u = 0
            closer_o = 0
            for a in apples:
                da = du.get(a)
                db = do.get(a)
                if da is not None:
                    cu = min(cu, da)
                    val += race_mult * 250_000 / (da + 1)
                else:
                    val -= 35_000
                if db is not None:
                    co = min(co, db)
                    val -= 175_000 / (db + 1)
                else:
                    val += 30_000

                if da is not None and (db is None or da < db):
                    closer_u += 1
                    margin = 8 if db is None else min(8, db - da)
                    val += race_mult * (120_000 + 22_000 * margin)
                elif db is not None and (da is None or db < da):
                    closer_o += 1
                    margin = 8 if da is None else min(8, da - db)
                    loss = 86_000 + 15_000 * margin
                    if score_diff < 0 and hdist >= 5:
                        loss *= 0.72
                    val -= loss
                elif da is not None:
                    val += 28_000 if score_diff <= 0 else 6_000

            if cu < 999 and co < 999:
                val += race_mult * 50_000 * (co - cu)
            val += race_mult * 70_000 * closer_u - 38_000 * closer_o
            val += 160_000 * (self.route_potential(us[0], apples) - self.route_potential(op[0], apples))

        if hdist <= 5:
            opn = {add(op[0], DELTA[m]) for m in (self.legalish(op, us, apples) or DIRS)}
            myn = {add(us[0], DELTA[m]) for m in (self.legalish(us, op, apples) or DIRS)}
            if score_diff <= 0:
                val -= 110_000 * max(0, 4 - hdist)
                val -= 95_000 * len(opn & myn)
            else:
                val -= 12_000 * len(opn & myn)

        return val

    def ordered_my(self, st):
        moves = list(DIRS)
        moves.sort(key=lambda m: self.one_features(st, m), reverse=True)
        return moves

    def combine_opponent(self, st, vals, op_moves):
        if not vals:
            return -1e18
        us, op, apples, uss, ops, turn, *_ = st
        hdist = md(us[0], op[0])
        score_diff = uss - ops
        worst = min(vals)

        if hdist <= 5:
            return worst

        raws = [self.opponent_raw(st, m) for m in op_moves]
        mx = max(raws) if raws else 0.0
        weights = [math.exp(max(-35.0, min(35.0, (r - mx) / 170_000.0))) for r in raws]
        sw = sum(weights)
        avg = sum(v * w for v, w in zip(vals, weights)) / sw if sw > 0 else sum(vals) / len(vals)

        ranked = sorted(range(len(vals)), key=lambda i: raws[i], reverse=True)
        likely_worst = min(vals[i] for i in ranked[: min(2, len(ranked))]) if ranked else worst

        lam = 0.76 if hdist >= 8 else 0.58
        if score_diff > 0:
            lam -= min(0.18, 0.045 * score_diff)
        elif score_diff < 0:
            lam += min(0.12, 0.035 * (-score_diff))
        lam = max(0.18, min(0.88, lam))

        if worst < -WIN // 2 and ranked and any(vals[i] < -WIN // 2 for i in ranked[:2]):
            return worst

        intent = 0.80 * avg + 0.20 * likely_worst
        return (1.0 - lam) * worst + lam * intent

    def search(self, st, depth, alpha=-1e18):
        self.tick()
        tv = self.terminal(st)
        if tv is not None:
            return tv
        if depth <= 0:
            return self.eval(st)

        key = (st, depth)
        if key in self.cache:
            return self.cache[key]

        us, op, apples, *_ = st
        hdist = md(us[0], op[0])
        op_all = self.ordered_op(st)
        op_moves = op_all[:3] if hdist >= 8 and depth >= 2 else op_all

        best = -1e18
        for mm in self.ordered_my(st):
            if time.perf_counter() > self.deadline:
                raise Timeout()
            vals = []
            used = []
            for om in op_moves:
                ns = self.step(st, mm, om)
                vals.append(self.search(ns, depth - 1, alpha))
                used.append(om)
                if hdist <= 5 and min(vals) <= alpha:
                    break
            eff = self.combine_opponent(st, vals, used)
            if eff > best:
                best = eff
            if best > alpha:
                alpha = best

        self.cache[key] = best
        return best

    def root_search(self, st, depth):
        us, op, apples, *_ = st
        hdist = md(us[0], op[0])
        op_all = self.ordered_op(st)
        op_moves = op_all[:3] if hdist >= 8 and depth >= 2 else op_all

        best_m = None
        best_v = -1e18
        best_b = -1e18
        for mm in self.ordered_my(st):
            if time.perf_counter() > self.deadline:
                raise Timeout()
            vals = []
            used = []
            for om in op_moves:
                ns = self.step(st, mm, om)
                vals.append(self.search(ns, depth - 1, best_v))
                used.append(om)
            eff = self.combine_opponent(st, vals, used)
            eff += 0.12 * self.one_features(st, mm)
            b = self.bias(st, mm)
            if eff > best_v + 40 or (abs(eff - best_v) <= 40 and b > best_b):
                best_v = eff
                best_m = mm
                best_b = b
        return best_m, best_v

    def race_move(self, st):
        us, op, apples, uss, ops, turn, *_ = st
        if not apples:
            return None

        hdist = md(us[0], op[0])
        score_diff = uss - ops
        remaining = self.max_turns - turn
        if hdist < 4 and not (score_diff < 0 and remaining <= 25):
            return None

        du, do = self.dist_maps(st)
        nearest_before = min((du.get(a, 999) for a in apples), default=999)

        best = None
        best_v = -1e18
        for m in DIRS:
            if not self.immediate_safe(st, m, hard=False):
                continue
            nh, ate, nb = self.body_after(us, m, set(apples))
            space, dm, _ = self.flood_after(us, op, apples, m, strict=False)
            if not dm:
                continue

            v = self.one_features(st, m)
            if ate:
                v += 2_200_000

            nearest_after = min((dm.get(a, 999) for a in apples), default=999)
            if nearest_after + 1 <= nearest_before:
                v += 520_000
            else:
                v -= 135_000 * min(6, nearest_after + 1 - nearest_before)

            target_v = -1e15
            for a in apples:
                da = dm.get(a)
                if da is None:
                    continue
                od = do.get(a, md(op[0], a) + 5)
                arr = da + 1
                margin = od - arr
                tv = 1_000_000 / (da + 1) - 38_000 * da
                if margin >= 0:
                    tv += 480_000 + 85_000 * min(8, margin)
                elif margin == -1:
                    tv += 80_000 if score_diff <= 0 else -20_000
                else:
                    tv -= 70_000 * min(8, -margin)
                if remaining <= 40 and score_diff <= 0:
                    tv += 260_000 / (da + 1)
                target_v = max(target_v, tv)
            v += target_v

            if space < len(nb) + 2:
                v -= 700_000 * (len(nb) + 2 - space)
            if nh[0] in (0, self.W - 1) or nh[1] in (0, self.H - 1):
                if nh not in apples and nearest_after + 1 > nearest_before:
                    v -= 70_000

            if v > best_v:
                best_v = v
                best = m

        return best

    def contact_move(self, st):
        us, op, apples, uss, ops, turn, *_ = st
        hdist = md(us[0], op[0])
        if hdist > 3:
            return None

        op_moves = self.legalish(op, us, apples) or list(DIRS)
        best = None
        best_v = -1e18

        for m in DIRS:
            if not self.static_ok(us, op, apples, m):
                continue
            vals = []
            for om in op_moves:
                ns = self.step(st, m, om)
                tv = self.terminal(ns)
                vals.append(tv if tv is not None else self.eval(ns))
            v = min(vals) + self.one_features(st, m)
            nh = add(us[0], DELTA[m])
            if uss <= ops:
                for om in op_moves:
                    if add(op[0], DELTA[om]) == nh:
                        v -= 1_000_000
            if v > best_v:
                best_v = v
                best = m
        return best

    def emergency(self, st):
        us, op, apples, uss, ops, turn, *_ = st
        best = None
        best_v = -1e18
        op_moves = self.legalish(op, us, apples) or list(DIRS)

        for m in DIRS:
            nh = add(us[0], DELTA[m])
            if not self.static_ok(us, op, apples, m):
                v = -2e18 if not self.inside(nh) else -1e18
            else:
                v = self.one_features(st, m)
                worst = 1e18
                for om in op_moves:
                    ns = self.step(st, m, om)
                    tv = self.terminal(ns)
                    if tv is None:
                        tv = self.eval(ns)
                    worst = min(worst, tv)
                if worst < -WIN // 2:
                    v -= 8_000_000
                else:
                    v += 0.35 * worst
            v += self.bias(st, m)
            if v > best_v:
                best_v = v
                best = m
        return best if best in DELTA else "UP"


def move(state: dict, ctx):
    bot = Bot(state)
    st = bot.norm(state)

    if not st[6]:
        return "UP"

    us, op, apples, uss, ops, turn, *_ = st
    hdist = md(us[0], op[0])
    remaining = bot.max_turns - turn
    total_len = len(us) + len(op)

    best = None

    try:
        # Very close contact is handled tactically first.
        cm = bot.contact_move(st)
        if cm in DELTA:
            best = cm
    except Timeout:
        pass
    except Exception:
        pass

    try:
        # If not in immediate knife-fight, race hard for apples.  This is
        # intentionally more aggressive than pure minimax because distant
        # worst-case play often overvalues loitering and draws.
        if best is None or (hdist >= 4 and (uss <= ops + 1 or remaining <= 55)):
            rm = bot.race_move(st)
            if rm in DELTA:
                best = rm
    except Timeout:
        pass
    except Exception:
        pass

    if best is None:
        try:
            best = bot.emergency(st)
        except Exception:
            best = "UP"

        max_depth = 3
        if hdist <= 5 and total_len <= 38:
            max_depth = 4
        if remaining <= 12 and total_len <= 48:
            max_depth = 4
        if total_len > 64:
            max_depth = 2

        try:
            for depth in range(1, max_depth + 1):
                if time.perf_counter() > bot.deadline:
                    break
                bot.cache.clear()
                bm, bv = bot.root_search(st, depth)
                if bm in DELTA:
                    best = bm
                if bv > WIN // 2:
                    break
        except Timeout:
            pass
        except Exception:
            try:
                best = bot.emergency(st)
            except Exception:
                best = "UP"

    try:
        # Late or tied/trailing: veto search passivity with a safe race move.
        if hdist >= 4 and (uss <= ops or remaining <= 45):
            rm = bot.race_move(st)
            if rm in DELTA:
                best = rm
    except Exception:
        pass

    try:
        if best not in DELTA or not bot.immediate_safe(st, best, hard=(hdist <= 6)):
            best = bot.emergency(st)
    except Exception:
        best = "UP"

    if best not in DELTA:
        best = "UP"

    return {"move": best, "revise": False}
