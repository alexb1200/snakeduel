# policy.py
# SnakeDuel policy, game 3 turn 34 revision.
# Deterministic tactical/minimax policy.  No ctx.llm calls during play.
# Revision focus: close-contact uses shallow tactical lookahead and explicit
# one-step/head-to-head/apple-bait trap avoidance when tied/trailing.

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
        self.deadline = self.start_time + 1.46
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
            except Exception:
                v = time.time_ns()
            try:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(str(v))
            except Exception:
                pass
            return v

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
            p -= 17_000_000
        if len(other) > 1:
            if nh in other[:-1]:
                p -= 16_000_000
            elif nh == other[-1]:
                p -= 55_000
        elif nh == other[0]:
            p -= 16_000_000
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

    def current_dist_maps(self, st):
        us, op, apples_t, *_ = st
        bu = set(us[1:-1]) | set(op[:-1])
        bo = set(op[1:-1]) | set(us[:-1])
        return self.bfs(us[0], bu), self.bfs(op[0], bo)

    def path_map_after_my_move(self, st, move, conservative_other=False):
        us, op, apples_t, *_ = st
        nh, ate, nb = self.body_after(us, move, apples_t)
        if not self.in_bounds(nh):
            return nh, ate, nb, {}
        blocked = set(nb[1:])
        if conservative_other:
            blocked |= set(op)
        else:
            blocked |= set(op[:-1])
        if not ate and len(us) > 1:
            blocked.discard(us[-1])
        return nh, ate, nb, self.bfs(nh, blocked)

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
        val = 1300 * space
        if space < need:
            val -= 300_000 * (need - space)
        elif space < need + 5:
            val -= 25_000 * (need + 5 - space)
        return val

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

    def opponent_raw(self, st, move):
        us, op, apples, uss, ops, turn, *_ = st
        nh = add(op[0], DELTA[move])
        k = self.static_penalty(op, us, apples, move)
        if k < -5_000_000:
            return k

        apples_set = set(apples)
        ate = nh in apples_set
        score_diff = uss - ops
        hdist = manhattan(us[0], op[0])
        separated = hdist >= 5

        if ate:
            k += 190_000
            if ops <= uss:
                k += 45_000

        if apples:
            dmin = min(manhattan(nh, a) for a in apples)
            k -= (100 if separated else 80) * dmin
            for a in apples:
                da = manhattan(nh, a)
                db = manhattan(us[0], a)
                if da < db:
                    k += max(0, 1200 - 130 * da) * 0.55
                elif da == db:
                    k += 90
            k += 36 * self.route_potential(nh, apples)

        k += 0.23 * self.chamber_after(op, us, apples, move)

        if hdist <= 5:
            for mm in DIRS:
                if add(us[0], DELTA[mm]) == nh:
                    # If opponent is ahead, expect it to avoid mutual death less only when
                    # it wins ties after score accounting; otherwise treat as pressure.
                    k += 27000 if ops >= uss else -43000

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
        if hdist >= 8 and depth <= 2:
            return moves[:3]
        if hdist >= 6 and depth >= 3:
            return moves[:3]
        return moves

    def immediate_safe(self, st, move):
        us, op, apples_t, uss, ops, turn, *_ = st
        if self.static_penalty(us, op, apples_t, move) < -5_000_000:
            return False

        hdist = manhattan(us[0], op[0])
        ops_to_check = self.plausible_moves(op, us, apples_t)
        if not ops_to_check:
            ops_to_check = list(DIRS)

        if hdist >= 6:
            ordered = self.ordered_op_moves(st)
            nh = add(us[0], DELTA[move])
            s = set(ordered[:3])
            for om in ops_to_check:
                if add(op[0], DELTA[om]) == nh:
                    s.add(om)
            ops_to_check = [m for m in ordered if m in s] or ordered[:3]

        for om in ops_to_check:
            ns = self.step(st, move, om)
            if not ns[6] and ns[7]:
                return False
            if not ns[6] and not ns[7] and uss <= ops:
                return False
        return True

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

        val = 0.0
        curd = hdist
        nd = manhattan(nh, op[0])

        op_plaus = self.plausible_moves(op, us, apples_t) or list(DIRS)
        op_next = {add(op[0], DELTA[om]) for om in op_plaus}

        if nh in op_next:
            val -= 920_000 if uss <= ops else 155_000

        if nd <= 1:
            val -= 520_000 if uss <= ops else 95_000
        elif nd == 2:
            val -= 100_000 if uss <= ops else 18_000

        val += 170_000 * (nd - curd)
        if nd >= 3 and curd <= 2:
            val += 230_000
        if nd >= 4 and curd <= 3:
            val += 100_000

        wall_dist = min(us[0][0], self.W - 1 - us[0][0], us[0][1], self.H - 1 - us[0][1])
        if wall_dist <= 1 and hdist <= 4:
            blocked = set(nb[1:]) | set(op)
            if not ate and len(us) > 1:
                blocked.discard(us[-1])
            if len(op) > 1:
                blocked.discard(op[-1])
            space = self.flood(nh, blocked)
            val += 5300 * space
            if space < len(nb) + 4:
                val -= 270_000 * (len(nb) + 4 - space)

            nwall = min(nh[0], self.W - 1 - nh[0], nh[1], self.H - 1 - nh[1])
            val += 58_000 * (nwall - wall_dist)

        return val

    def apple_path_value(self, st, move):
        us, op, apples_t, uss, ops, turn, *_ = st
        if not apples_t:
            return -10**18
        if not self.immediate_safe(st, move):
            return -10**18

        nh, ate, nb, du_after = self.path_map_after_my_move(st, move, conservative_other=False)
        if not du_after:
            return -10**18

        score_diff = uss - ops
        remaining = max(0, self.max_turns - turn)
        hdist = manhattan(us[0], op[0])
        trailing = score_diff < 0
        separated = hdist >= 5

        du_cur, do_cur = self.current_dist_maps(st)

        blocked_space = set(nb[1:]) | set(op[:-1])
        if not ate and len(us) > 1:
            blocked_space.discard(us[-1])
        space = self.flood(nh, blocked_space)
        need = len(nb) + 2

        val = 0.0

        if ate:
            val += 1_800_000
            if trailing:
                val += 620_000 + 160_000 * min(5, -score_diff)
            elif score_diff == 0:
                val += 220_000
            if remaining <= 35:
                val += 260_000

        if space < need:
            val -= 700_000 * (need - space)
        else:
            val += min(210_000, 3100 * space)

        best = -10**12
        second = -10**12
        for a in apples_t:
            da_after = du_after.get(a)
            if da_after is None:
                continue
            our_total = da_after + 1
            opp_d = do_cur.get(a)
            opp_d_eff = manhattan(op[0], a) + 3 if opp_d is None else opp_d
            margin = opp_d_eff - our_total
            da_before = du_cur.get(a)

            v = 0.0
            if da_after == 0:
                v += 1_250_000
            v += 460_000.0 / (da_after + 1)
            v -= 24_000 * da_after

            if da_before is not None:
                if our_total <= da_before:
                    v += 245_000
                if our_total < da_before:
                    v += 105_000
                else:
                    v -= 70_000 * min(4, our_total - da_before)

            if margin >= 0:
                v += 240_000 + 48_000 * min(8, margin)
                if trailing:
                    v += 230_000 + 35_000 * min(4, -score_diff)
                if separated:
                    v += 85_000
            elif margin == -1:
                if trailing:
                    v += 90_000
                else:
                    v -= 30_000
            else:
                penalty = 53_000 * min(8, -margin)
                if trailing and separated:
                    penalty *= 0.70
                v -= penalty

            if separated:
                v += 110_000.0 / (da_after + 1)
            if trailing:
                v += (210_000 + 68_000 * min(4, -score_diff)) / (da_after + 1)
            if remaining <= 30 and score_diff <= 0:
                v += 115_000.0 / (da_after + 1)

            v += 55 * self.route_potential(a, apples_t)

            if v > best:
                second = best
                best = v
            elif v > second:
                second = v

        if best < -10**11:
            val -= 350_000
        else:
            val += best + 0.26 * max(-250_000, second)

        nearest_after = min((du_after.get(a, 999) for a in apples_t), default=999)
        nearest_before = min((du_cur.get(a, 999) for a in apples_t), default=999)

        val -= 34_000 * nearest_after
        if trailing and separated:
            if nearest_after + 1 <= nearest_before:
                val += 330_000
            else:
                val -= 115_000 * min(4, nearest_after + 1 - nearest_before)
            if nearest_after <= 2:
                val += 240_000
            elif nearest_after <= 5:
                val += 80_000

        if separated:
            val += 100 * self.route_potential(nh, apples_t)
        else:
            val += 65 * self.route_potential(nh, apples_t)

        val += self.close_escape_value(st, move)
        val += self.bias(st, move)
        return val

    def apple_race_override(self, st, current_move=None, force=False):
        us, op, apples_t, uss, ops, turn, *_ = st
        if not apples_t:
            return None

        score_diff = uss - ops
        remaining = max(0, self.max_turns - turn)
        hdist = manhattan(us[0], op[0])
        trailing = score_diff < 0
        separated = hdist >= 5

        apples = set(apples_t)
        immediate = []
        for m in DIRS:
            nh = add(us[0], DELTA[m])
            if nh in apples and self.immediate_safe(st, m):
                immediate.append((self.apple_path_value(st, m), m))
        if immediate:
            immediate.sort(reverse=True)
            best_v, best_m = immediate[0]
            if hdist >= 4 or score_diff <= 0 or best_v > 850_000:
                return best_m

        if not force:
            if hdist < 5:
                return None
            if not (trailing or score_diff == 0 or remaining <= 55):
                return None

        best_m = None
        best_v = -10**18
        for m in DIRS:
            v = self.apple_path_value(st, m)
            if v > best_v:
                best_v = v
                best_m = m

        if best_m is None or best_v <= -10**17:
            return None

        nh, ate, nb = self.body_after(us, best_m, apples_t)
        if self.in_bounds(nh):
            blocked = set(nb[1:]) | set(op[:-1])
            if not ate and len(us) > 1:
                blocked.discard(us[-1])
            if self.flood(nh, blocked) < len(nb) + 1:
                return None

        if current_move is None:
            return best_m

        cur_v = self.apple_path_value(st, current_move) if current_move in DELTA else -10**18
        threshold = 45_000
        if trailing:
            threshold = 5_000
        if score_diff <= -2 or (separated and remaining <= 55 and score_diff <= 0):
            threshold = -20_000
        if best_v > cur_v + threshold:
            return best_m
        return None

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

        score_weight = 15000
        if remaining <= 40:
            score_weight += 1000
        if remaining <= 25:
            score_weight += 1200
        if remaining <= 15:
            score_weight += 1700
        if separated and trailing:
            score_weight += 2600
        if trailing and remaining <= 60:
            score_weight += 1200

        val = score_weight * score_diff
        if remaining <= 30:
            val += (30 - remaining) * 950 * score_diff

        val += 82 * (u_space - o_space)
        val += 450 * (u_mob - o_mob)

        if u_space < len(us) + 2:
            val -= 2300 * (len(us) + 2 - u_space)
        if o_space < len(op) + 2:
            val += 1650 * (len(op) + 2 - o_space)
        if u_space < len(us) + 8:
            val -= 170 * (len(us) + 8 - u_space)
        if o_space < len(op) + 8:
            val += 120 * (len(op) + 8 - o_space)

        center = ((self.W - 1) / 2.0, (self.H - 1) / 2.0)
        val -= 5.5 * (abs(us[0][0] - center[0]) + abs(us[0][1] - center[1]))
        val += 4.2 * (abs(op[0][0] - center[0]) + abs(op[0][1] - center[1]))

        if hdist <= 3:
            val += 780 * (u_mob - o_mob)
            if score_diff <= 0:
                val -= 980 * (4 - hdist)
            else:
                val += 120 * (4 - hdist)
        elif hdist <= 5:
            val += 210 * (u_mob - o_mob)

        if hdist <= 5:
            u_next = {add(us[0], DELTA[m]) for m in self.plausible_moves(us, op, apples_t)}
            o_next = {add(op[0], DELTA[m]) for m in self.plausible_moves(op, us, apples_t)}
            common = u_next & o_next
            if common:
                val += (-1050 if score_diff <= 0 else 80) * len(common)

        if apples_t:
            race = 1.55
            if separated:
                race += 1.05
            if trailing:
                race += min(1.65, 0.46 * (-score_diff))
            if separated and trailing:
                race += 0.95
            if remaining <= 35 and score_diff <= 0:
                race += 0.55

            apple_score = 0.0
            closest_u = None
            closest_o = None
            closer_u = 0
            closer_o = 0

            for a in apples_t:
                da = du.get(a)
                db = do.get(a)

                if da is not None:
                    closest_u = da if closest_u is None else min(closest_u, da)
                    apple_score += race * (2700.0 / (da + 1))
                    if separated and trailing and da <= 7:
                        apple_score += 1700.0 / (da + 1)
                else:
                    apple_score -= 180

                if db is not None:
                    closest_o = db if closest_o is None else min(closest_o, db)
                    apple_score -= (1200.0 / (db + 1)) * (1.08 if score_diff <= 0 else 0.92)
                else:
                    apple_score += 120

                if da is not None and (db is None or da < db):
                    closer_u += 1
                    margin = 8 if db is None else min(8, db - da)
                    apple_score += race * (1050 + 150 * margin)
                    if trailing:
                        apple_score += min(1800, 330 * (-score_diff)) / (da + 1)
                elif db is not None and (da is None or db < da):
                    closer_o += 1
                    margin = 8 if da is None else min(8, da - db)
                    loss = 430 + 65 * margin
                    if trailing and separated:
                        loss *= 0.82
                    apple_score -= loss
                    if trailing:
                        apple_score -= min(720, 115 * (-score_diff)) / (db + 1)
                else:
                    if da is not None:
                        apple_score += 300 if (score_diff <= 0 or separated) else 35

            if closest_u is not None and closest_o is not None:
                apple_score += race * 360 * (closest_o - closest_u)
                if trailing and separated:
                    apple_score += 260 * (closest_o - closest_u)

            apple_score += race * 650 * closer_u - 245 * closer_o
            apple_score += (210 + (165 if separated else 0) + (230 if trailing else 0)) * (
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
                k += 330_000
                if trailing:
                    k += 190_000 * min(5, -score_diff)
                elif score_diff == 0:
                    k += 75_000
                if remaining <= 35:
                    k += 80_000

            if apples:
                dmin = min(manhattan(nh, a) for a in apples)
                pull = 125 + (115 if separated else 0)
                if trailing:
                    pull += min(190, 55 * (-score_diff))
                elif score_diff == 0:
                    pull += 45
                k -= pull * dmin

                for a in apples:
                    da = manhattan(nh, a)
                    db = manhattan(op[0], a)
                    if da < db:
                        mult = 1.10 if trailing else (0.74 if separated else 0.54)
                        k += max(0, 1450 - 165 * da) * mult
                    elif da == db:
                        k += 320 if (trailing or separated) else 70
                    elif separated and trailing and da <= 6:
                        k += max(0, 1050 - 125 * da)

                k += (125 if trailing or separated else 42) * self.route_potential(nh, apples)

            k += 0.27 * self.chamber_after(us, op, apples, m)

            apv = self.apple_path_value(st, m)
            if apv > -10**17:
                if trailing and separated:
                    k += 1.18 * apv
                elif separated or trailing:
                    k += 0.70 * apv
                else:
                    k += 0.22 * apv

            if hdist <= 5:
                k += self.close_escape_value(st, m)
                for om in DIRS:
                    if add(op[0], DELTA[om]) == nh:
                        k -= 130_000 if uss > ops else 390_000

            k += min(nh[0], self.W - 1 - nh[0], nh[1], self.H - 1 - nh[1]) * 34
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
            return 0.48 if score_diff < 0 else 0.30

        lam = 0.91
        if hdist >= 8:
            lam += 0.04
        if score_diff < 0:
            lam += min(0.08, 0.035 * (-score_diff))
        elif score_diff > 0:
            lam -= min(0.20, 0.05 * score_diff)
        if remaining <= 12:
            lam -= 0.05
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
        intent = 0.80 * avg + 0.20 * plausible_worst
        return (1.0 - lam) * worst + lam * intent

    def search(self, st, depth, alpha=-math.inf, beta=math.inf):
        self.check_time()

        tv = self.terminal_value(st)
        if tv is not None:
            return tv
        if depth <= 0:
            return self.evaluate(st)

        key = (st, depth)
        cv = self.cache.get(key)
        if cv is not None:
            return cv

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
        us, op, apples_t, uss, ops, turn, ua, oa = st
        if not ua:
            return 0
        cnt = 0
        for m in DIRS:
            if self.immediate_safe(st, m):
                cnt += 1
        return cnt

    def tactical_contact_value(self, st, move):
        """Close-range root value for a candidate move.

        Unlike the older contact override, this does not just evaluate the
        position after one simultaneous move.  It:
        - rejects immediate deaths/head-on ties when not winning,
        - pessimizes opponent moves that create a forced next-turn apple bait,
        - uses 2-ply tactical search after each opponent response,
        - penalizes states with no robust reply.
        """
        us, op, apples_t, uss, ops, turn, *_ = st
        score_diff = uss - ops
        nh, ate, nb = self.body_after(us, move, apples_t)

        if self.static_penalty(us, op, apples_t, move) < -5_000_000:
            return -60_000_000
        if not self.immediate_safe(st, move):
            return -55_000_000

        op_plaus = self.plausible_moves(op, us, apples_t) or list(DIRS)
        op_next = {add(op[0], DELTA[om]) for om in op_plaus}

        pre_pen = 0.0
        if nh in op_next:
            pre_pen -= 1_500_000 if score_diff <= 0 else 180_000

        # Avoid grabbing or approaching an apple when the opponent can force the
        # same square on the next move and we lose/tie-bad on mutual death.
        if ate and score_diff <= 0:
            pre_pen -= 250_000

        if self.in_bounds(nh):
            blocked = set(nb[1:]) | set(op)
            if not ate and len(us) > 1:
                blocked.discard(us[-1])
            if len(op) > 1:
                blocked.discard(op[-1])
            space = self.flood(nh, blocked)
            pre_pen += 5200 * space
            if space < len(nb) + 4:
                pre_pen -= 420_000 * (len(nb) + 4 - space)

        worst = math.inf
        vals = []

        for om in op_plaus:
            ns = self.step(st, move, om)
            tv = self.terminal_value(ns)
            if tv is not None:
                v = tv
            else:
                nus, nop, napples, nuss, nops, nturn, nua, noa = ns
                v = 0.0

                # One-step trap detector: if every next move can be killed by a
                # plausible opponent reply, heavily discount this line.
                reply_cnt = self.safe_reply_count(ns)
                if reply_cnt <= 0:
                    v -= 8_000_000
                elif reply_cnt == 1 and nuss <= nops:
                    v -= 850_000
                else:
                    v += 120_000 * min(3, reply_cnt)

                # If an adjacent apple is a poisoned head-to-head when trailing,
                # do not let the heuristic overvalue it.
                if napples and nuss <= nops:
                    our_adj_apples = [a for a in napples if manhattan(nus[0], a) == 1]
                    opp_adj = {add(nop[0], DELTA[x]) for x in (self.plausible_moves(nop, nus, napples) or DIRS)}
                    for a in our_adj_apples:
                        if a in opp_adj:
                            v -= 720_000

                # Shallow tactical minimax.  In contact this is strict worst-case.
                try:
                    self.cache.clear()
                    v += self.search(ns, 2, -math.inf, math.inf)
                except SearchTimeout:
                    raise
                except Exception:
                    v += self.evaluate(ns)

            vals.append(v)
            if v < worst:
                worst = v

        if worst is math.inf:
            worst = -50_000_000

        # Blend strict worst with likely opponent only very lightly in contact;
        # being behind means a single head-on trap is fatal.
        if len(vals) > 1 and score_diff > 0:
            raws = [self.opponent_raw(st, om) for om in op_plaus]
            ranked = sorted(range(len(vals)), key=lambda i: raws[i], reverse=True)
            likely = min(vals[i] for i in ranked[: min(2, len(ranked))])
            worst = 0.80 * worst + 0.20 * likely

        return worst + pre_pen + self.close_escape_value(st, move) + self.bias(st, move)

    def close_contact_override(self, st):
        us, op, apples_t, uss, ops, turn, *_ = st
        hdist = manhattan(us[0], op[0])
        if hdist > 4:
            return None

        candidates = []
        for m in DIRS:
            if time.perf_counter() > self.deadline:
                break
            v = self.tactical_contact_value(st, m)
            if v > -50_000_000:
                candidates.append((v, m))

        if not candidates:
            return None

        candidates.sort(reverse=True)

        # If the best move is only barely legal but a less aggressive move creates
        # much more distance while preserving safety, prefer survival when behind.
        if uss <= ops and len(candidates) >= 2:
            best_v, best_m = candidates[0]
            best_head = add(us[0], DELTA[best_m])
            best_dist = manhattan(best_head, op[0])
            for v, m in candidates[1:]:
                nh = add(us[0], DELTA[m])
                nd = manhattan(nh, op[0])
                if nd > best_dist and best_v - v < 180_000:
                    return m

        return candidates[0][1]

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
                score += 820_000 + (360_000 if trailing else 70_000)

            if hdist <= 5:
                score += self.close_escape_value(st, m)
                for om in DIRS:
                    if add(op[0], DELTA[om]) == nh:
                        score -= 150_000 if uss > ops else 760_000

            if self.in_bounds(nh):
                blocked = set(nb[1:]) | set(op)
                if not ate and len(us) > 1:
                    blocked.discard(us[-1])
                if len(op) > 1:
                    blocked.discard(op[-1])
                space = self.flood(nh, blocked)
                score += 1550 * space
                if space < len(nb) + 2:
                    score -= 300_000 * (len(nb) + 2 - space)

            if apples:
                apv = self.apple_path_value(st, m)
                if apv > -10**17:
                    score += (1.05 if trailing and separated else 0.78) * apv
                pull = 235 if trailing or separated else 115
                score -= pull * min(manhattan(nh, a) for a in apples)
                score += (105 if trailing or separated else 30) * self.route_potential(nh, apples)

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

    try:
        close = eng.close_contact_override(st)
        if close in DELTA:
            return {"move": close, "revise": False}
    except SearchTimeout:
        pass
    except Exception:
        pass

    # When separated and not ahead, steer toward apples before minimax can
    # over-weight remote adversarial lines.
    try:
        forced_race = eng.apple_race_override(
            st,
            current_move=None,
            force=(hdist >= 5 and (score_diff < 0 or score_diff == 0 or remaining <= 55)),
        )
        if forced_race in DELTA:
            return {"move": forced_race, "revise": False}
    except Exception:
        pass

    best = eng.emergency_move(st)
    best_val = -math.inf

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

    try:
        race = eng.apple_race_override(st, current_move=best, force=False)
        if race in DELTA:
            best = race
    except Exception:
        pass

    # Final tactical veto in close quarters: if minimax/race picked a poisoned
    # contact move, defer to the close-contact chooser.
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
