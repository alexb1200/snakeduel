# policy.py
# SnakeDuel policy: deterministic, no LLM, no revisions.
# Focus: aggressive apple racing while retaining exact one-turn collision safety
# and strong anti-trap space checks.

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

INF = 10**18
WIN = 10**12


def add(p, d):
    return (p[0] + d[0], p[1] + d[1])


def md(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class SnakeBot:
    def __init__(self, state):
        self.state = state
        self.W = int(state.get("width", 10))
        self.H = int(state.get("height", 10))
        self.max_turns = int(state.get("max_turns", 100))
        self.target = int(state.get("apple_target", 50))
        self.deadline = time.perf_counter() + 1.65
        self.secret = self._secret()

    def _secret(self):
        path = "snake_duel_seed.txt"
        try:
            with open(path, "r", encoding="utf-8") as f:
                return int(f.read().strip() or "1")
        except Exception:
            v = time.time_ns()
            try:
                v ^= int.from_bytes(os.urandom(8), "little")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(str(v))
            except Exception:
                pass
            return v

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

    def inside(self, p):
        return 0 <= p[0] < self.W and 0 <= p[1] < self.H

    def jitter(self, st, move):
        us, op, apples, uss, ops, turn, *_ = st
        x = (
            self.secret
            ^ (turn * 0x9E3779B97F4A7C15)
            ^ (DIRS.index(move) * 1000003)
            ^ (us[0][0] * 9176 + us[0][1] * 7919)
            ^ (op[0][0] * 6151 + op[0][1] * 4447)
            ^ (uss * 31337 + ops * 27183)
        )
        for a in apples:
            x ^= (a[0] + 17 * a[1] + 43) * 10000019
            x = ((x << 13) ^ (x >> 7)) & ((1 << 64) - 1)
        return ((x % 20001) - 10000) / 10000.0

    def body_after(self, body, move, apples):
        nh = add(body[0], DELTA[move])
        ate = nh in apples
        nb = (nh,) + body if ate else (nh,) + body[:-1]
        return nh, ate, nb

    def terminal_value(self, st):
        us, op, apples, uss, ops, turn, ua, oa = st
        diff = uss - ops
        if not ua or not oa:
            if ua and not oa:
                return WIN + 10_000_000 * diff
            if oa and not ua:
                return -WIN + 10_000_000 * diff
            if diff > 0:
                return WIN // 2 + 10_000_000 * diff
            if diff < 0:
                return -WIN // 2 + 10_000_000 * diff
            return 0
        if uss >= self.target or ops >= self.target or turn >= self.max_turns:
            if diff > 0:
                return WIN // 3 + 10_000_000 * diff
            if diff < 0:
                return -WIN // 3 + 10_000_000 * diff
            return 0
        return None

    def step(self, st, my_move, op_move):
        us, op, apples_t, uss, ops, turn, ua, oa = st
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

        if ueat:
            apples.discard(uh)
        if oeat:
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

    def static_self_ok(self, body, move, apples):
        nh, ate, nb = self.body_after(body, move, apples)
        if not self.inside(nh):
            return False
        return nh not in nb[1:]

    def static_ok(self, body, other, move, apples):
        if not self.static_self_ok(body, move, apples):
            return False
        nh = add(body[0], DELTA[move])
        # Opponent's current head remains as body segment after it moves unless
        # length is one; normal games have length > 1, but handle both safely.
        if len(other) <= 1:
            return nh != other[0]
        return nh not in other[:-1]

    def legal_moves(self, body, other, apples):
        ms = [m for m in DIRS if self.static_ok(body, other, m, apples)]
        return ms if ms else list(DIRS)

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

    def dist_from(self, body, other, include_other_head=True):
        blocked = set(body[1:])
        if include_other_head:
            blocked |= set(other)
        else:
            blocked |= set(other[1:])
        if len(body) > 1:
            blocked.discard(body[-1])
        if len(other) > 1:
            blocked.discard(other[-1])
        return self.bfs(body[0], blocked)

    def dist_maps(self, st):
        us, op, apples, *_ = st
        du = self.dist_from(us, op, include_other_head=True)
        do = self.dist_from(op, us, include_other_head=True)
        return du, do

    def flood_after_my_move(self, st, move, strict=True):
        us, op, apples_t, *_ = st
        apples = set(apples_t)
        nh, ate, nb = self.body_after(us, move, apples)
        if not self.inside(nh):
            return 0, {}, nb
        blocked = set(nb[1:])
        if strict:
            blocked |= set(op)
        else:
            blocked |= set(op[1:] if len(op) > 1 else op)
        if not ate and len(us) > 1:
            blocked.discard(us[-1])
        if len(op) > 1:
            blocked.discard(op[-1])
        dm = self.bfs(nh, blocked)
        return len(dm), dm, nb

    def exits_from(self, head, body, other, ate=False):
        blocked = set(body[1:]) | set(other)
        if not ate and len(body) > 1:
            blocked.discard(body[-1])
        if len(other) > 1:
            blocked.discard(other[-1])
        n = 0
        for d in DELTA.values():
            p = add(head, d)
            if self.inside(p) and p not in blocked:
                n += 1
        return n

    def opponent_raw(self, st, move):
        us, op, apples_t, uss, ops, turn, *_ = st
        apples = set(apples_t)
        if not self.static_ok(op, us, move, apples):
            nh = add(op[0], DELTA[move])
            return -1e12 - (1e9 if not self.inside(nh) else 0)

        nh, ate, nb = self.body_after(op, move, apples)
        val = 0.0
        if ate:
            val += 4_000_000

        blocked = set(nb[1:]) | set(us)
        if not ate and len(op) > 1:
            blocked.discard(op[-1])
        if len(us) > 1:
            blocked.discard(us[-1])
        dm = self.bfs(nh, blocked)
        sp = len(dm)
        val += 11_000 * min(80, sp)
        if sp < len(nb) + 4:
            val -= 850_000 * (len(nb) + 4 - sp)

        du, _ = self.dist_maps(st)
        for a in apples_t:
            da = dm.get(a)
            if da is None:
                continue
            ours = du.get(a, md(us[0], a) + 5)
            val += 1_250_000 / (da + 1) - 28_000 * da
            if da < ours:
                val += 350_000 + 70_000 * min(8, ours - da)
            elif da == ours:
                val += 95_000

        # Many strong snake bots greedily avoid head risk unless behind.
        if md(us[0], op[0]) <= 4:
            my_nexts = {add(us[0], DELTA[m]) for m in self.legal_moves(us, op, apples)}
            if nh in my_nexts:
                val += 160_000 if ops >= uss else -120_000

        edge = min(nh[0], self.W - 1 - nh[0], nh[1], self.H - 1 - nh[1])
        val += 16_000 * edge
        return val

    def ordered_opponent_moves(self, st):
        us, op, apples, *_ = st
        ms = self.legal_moves(op, us, set(apples))
        ms.sort(key=lambda m: self.opponent_raw(st, m), reverse=True)
        return ms

    def eval_state(self, st):
        tv = self.terminal_value(st)
        if tv is not None:
            return tv

        us, op, apples, uss, ops, turn, ua, oa = st
        diff = uss - ops
        rem = max(0, self.max_turns - turn)
        hdist = md(us[0], op[0])

        # Score is decisive, especially near the horizon.  This bot is
        # intentionally more score-hungry than a pure survival policy.
        score_w = 850_000
        if rem <= 50:
            score_w += 220_000
        if rem <= 25:
            score_w += 450_000
        if rem <= 10:
            score_w += 900_000
        val = score_w * diff

        du, do = self.dist_maps(st)
        uspace = len(du)
        ospace = len(do)

        val += 8_500 * (min(uspace, 80) - min(ospace, 80))
        if uspace < len(us) + 3:
            val -= 2_300_000 * (len(us) + 3 - uspace)
        elif uspace < len(us) + 9:
            val -= 350_000 * (len(us) + 9 - uspace)
        if ospace < len(op) + 3:
            val += 850_000 * (len(op) + 3 - ospace)

        umob = len(self.legal_moves(us, op, set(apples)))
        omob = len(self.legal_moves(op, us, set(apples)))
        val += 60_000 * (umob - omob)

        if apples:
            race_mult = 1.25
            if diff < 0:
                race_mult += min(1.20, 0.28 * (-diff))
            if rem <= 45 and diff <= 0:
                race_mult += 0.85
            if diff > 0 and rem <= 22:
                race_mult -= 0.35

            closer_u = 0
            closer_o = 0
            best_u = 999
            best_o = 999
            route_u = 0.0
            route_o = 0.0

            for a in apples:
                da = du.get(a)
                db = do.get(a)

                if da is not None:
                    best_u = min(best_u, da)
                    route_u += 1.0 / (da + 1)
                    val += race_mult * (1_050_000 / (da + 1) - 22_000 * da)
                else:
                    val -= 160_000

                if db is not None:
                    best_o = min(best_o, db)
                    route_o += 1.0 / (db + 1)
                    val -= 620_000 / (db + 1)

                if da is not None and (db is None or da < db):
                    closer_u += 1
                    margin = 8 if db is None else min(8, db - da)
                    val += race_mult * (310_000 + 62_000 * margin)
                elif db is not None and (da is None or db < da):
                    closer_o += 1
                    margin = 8 if da is None else min(8, da - db)
                    loss = 225_000 + 48_000 * margin
                    # If far behind, do not over-penalize opponent-owned apples:
                    # taking our own path is usually better than shadowing.
                    if diff < 0 and hdist >= 6:
                        loss *= 0.72
                    val -= loss
                elif da is not None:
                    val += 85_000 if diff <= 0 else 35_000

            if best_u < 999 and best_o < 999:
                val += race_mult * 125_000 * (best_o - best_u)
            val += race_mult * 230_000 * closer_u - 125_000 * closer_o
            val += 280_000 * (route_u - 0.80 * route_o)

        # Head-contact management.
        if hdist <= 5:
            opn = {add(op[0], DELTA[m]) for m in self.legal_moves(op, us, set(apples))}
            myn = {add(us[0], DELTA[m]) for m in self.legal_moves(us, op, set(apples))}
            shared = len(opn & myn)
            if diff <= 0:
                val -= 210_000 * max(0, 5 - hdist)
                val -= 240_000 * shared
            else:
                val -= 70_000 * shared

        edge = min(us[0][0], self.W - 1 - us[0][0], us[0][1], self.H - 1 - us[0][1])
        val += 18_000 * edge
        return val

    def move_features(self, st, move):
        us, op, apples_t, uss, ops, turn, *_ = st
        apples = set(apples_t)
        if not self.static_ok(us, op, move, apples):
            nh = add(us[0], DELTA[move])
            return -INF - (10**9 if not self.inside(nh) else 0)

        nh, ate, nb = self.body_after(us, move, apples)
        diff = uss - ops
        rem = self.max_turns - turn

        val = self.jitter(st, move)
        strict_space, strict_dm, _ = self.flood_after_my_move(st, move, True)
        loose_space, loose_dm, _ = self.flood_after_my_move(st, move, False)
        exits = self.exits_from(nh, nb, op, ate)

        val += 15_000 * min(90, strict_space) + 4_000 * min(90, loose_space)
        if strict_space < len(nb) + 2:
            val -= 4_000_000 * (len(nb) + 2 - strict_space)
        elif strict_space < len(nb) + 8:
            val -= 850_000 * (len(nb) + 8 - strict_space)
        elif strict_space < len(nb) + 16:
            val -= 115_000 * (len(nb) + 16 - strict_space)

        if exits == 0:
            val -= 4_500_000
        elif exits == 1 and strict_space < 32:
            val -= 800_000
        elif exits >= 3:
            val += 125_000

        if ate:
            val += 5_200_000
            if diff <= 0:
                val += 1_000_000 + 230_000 * min(6, -diff)
            if rem <= 40:
                val += 900_000
            if strict_space < len(nb) + 7:
                val -= 700_000

        if apples_t:
            du, do = self.dist_maps(st)
            nearest_before = min((du.get(a, 999) for a in apples_t), default=999)
            nearest_after = min((loose_dm.get(a, 999) for a in apples_t), default=999)
            if nearest_after + 1 <= nearest_before:
                val += 850_000
            else:
                val -= 210_000 * min(7, nearest_after + 1 - nearest_before)

            best_target = -1e12
            for a in apples_t:
                da = loose_dm.get(a)
                if da is None:
                    continue
                od = do.get(a, md(op[0], a) + 5)
                arrival = da + 1
                margin = od - arrival
                tv = 2_100_000 / (da + 1) - 48_000 * da
                if margin >= 0:
                    tv += 850_000 + 130_000 * min(8, margin)
                elif margin == -1:
                    tv += 180_000 if diff <= 0 else 20_000
                else:
                    tv -= 110_000 * min(8, -margin)

                # Prefer apple clusters to avoid long deadhead travel.
                cluster = 0.0
                for b in apples_t:
                    if b != a:
                        cluster += 1.0 / (md(a, b) + 1)
                tv += 90_000 * cluster
                if tv > best_target:
                    best_target = tv

            if best_target > -1e11:
                race_mult = 1.20
                if diff < 0:
                    race_mult += min(1.10, 0.26 * (-diff))
                if rem <= 45 and diff <= 0:
                    race_mult += 0.75
                if diff > 0 and rem <= 22:
                    race_mult -= 0.30
                val += race_mult * best_target

        op_moves = self.legal_moves(op, us, apples)
        op_next = {add(op[0], DELTA[m]) for m in op_moves}
        if nh in op_next:
            val -= 2_600_000 if diff <= 0 else 450_000

        h0 = md(us[0], op[0])
        h1 = md(nh, op[0])
        if h0 <= 5:
            if diff <= 0:
                val += 270_000 * (h1 - h0)
                val -= 260_000 * max(0, 3 - h1)
            else:
                val += 55_000 * (h1 - h0)

        edge = min(nh[0], self.W - 1 - nh[0], nh[1], self.H - 1 - nh[1])
        val += 25_000 * edge
        if edge == 0 and not ate and strict_space < 36:
            val -= 115_000

        return val

    def candidate_value(self, st, move):
        us, op, apples_t, uss, ops, turn, *_ = st
        apples = set(apples_t)
        if not self.static_ok(us, op, move, apples):
            nh = add(us[0], DELTA[move])
            return -INF - (10**9 if not self.inside(nh) else 0)

        base = self.move_features(st, move)
        op_all = self.ordered_opponent_moves(st) or list(DIRS)
        hdist = md(us[0], op[0])

        # Far away: use likely opponent moves but keep a worst-case component.
        # Close: exact minimax over all static-legal opponent moves.
        if hdist >= 7 and len(op_all) > 3:
            op_considered = op_all[:3]
        else:
            op_considered = op_all

        vals = []
        raws = []
        worst = INF
        bad_death = False
        acceptable_sac = False

        for om in op_all:
            ns = self.step(st, move, om)
            tv = self.terminal_value(ns)
            if tv is None:
                tv = self.eval_state(ns)
            worst = min(worst, tv)

            if not ns[6]:
                if ns[7]:
                    bad_death = True
                else:
                    if ns[3] > ns[4]:
                        acceptable_sac = True
                    elif ns[3] <= ns[4]:
                        bad_death = True

        for om in op_considered:
            ns = self.step(st, move, om)
            tv = self.terminal_value(ns)
            if tv is None:
                tv = self.eval_state(ns)
            vals.append(tv)
            raws.append(self.opponent_raw(st, om))

        if not vals:
            return -INF

        if bad_death and not acceptable_sac:
            base -= 900_000_000

        if hdist <= 5:
            combined = min(vals)
        else:
            mx = max(raws) if raws else 0.0
            weights = [math.exp(max(-30.0, min(30.0, (r - mx) / 250_000.0))) for r in raws]
            sw = sum(weights) or 1.0
            avg = sum(v * w for v, w in zip(vals, weights)) / sw
            likely_worst = min(vals[: min(2, len(vals))])
            combined = 0.62 * avg + 0.25 * likely_worst + 0.13 * worst

        # Stronger base term than older conservative versions: this makes the
        # bot actually race apples instead of merely surviving to lose on score.
        return combined + 0.48 * base

    def choose(self, st):
        us, op, apples_t, uss, ops, turn, ua, oa = st
        if not ua:
            return "UP"

        apples = set(apples_t)
        legal = [m for m in DIRS if self.static_ok(us, op, m, apples)]
        if not legal:
            legal = [m for m in DIRS if self.inside(add(us[0], DELTA[m]))] or list(DIRS)

        scored = []
        for m in legal:
            try:
                scored.append((self.candidate_value(st, m), m))
            except Exception:
                scored.append((-INF, m))
        scored.sort(reverse=True)

        best = scored[0][1]
        hdist = md(us[0], op[0])
        op_moves = self.ordered_opponent_moves(st) or list(DIRS)

        safe_scored = []
        for val, m in scored:
            ok = True
            nh = add(us[0], DELTA[m])
            if not self.inside(nh):
                ok = False

            # Hard exact one-turn safety near opponent.  Far away, the same
            # checks are in the score but not an absolute veto, so we can race.
            if ok and hdist <= 6:
                for om in op_moves:
                    ns = self.step(st, m, om)
                    if not ns[6] and ns[7]:
                        ok = False
                        break
                    if not ns[6] and not ns[7] and ns[3] <= ns[4]:
                        ok = False
                        break

            if ok:
                strict_space, _, nb = self.flood_after_my_move(st, m, True)
                nh2, ate, _ = self.body_after(us, m, apples)
                rem = self.max_turns - turn
                # Do not step into a component too small for our body unless
                # desperate and scoring immediately.
                if strict_space < len(nb) + 2 and not (ate and uss <= ops and rem <= 30):
                    ok = False

            if ok:
                safe_scored.append((val, m))

        if safe_scored:
            best = safe_scored[0][1]
        else:
            # Fallback: maximize accessible space, then take apples.
            bv = -INF
            bm = best
            for m in legal:
                sp, dm, nb = self.flood_after_my_move(st, m, False)
                nh, ate, _ = self.body_after(us, m, apples)
                v = sp * 12_000 + self.exits_from(nh, nb, op, ate) * 85_000
                if ate:
                    v += 2_000_000
                if apples_t:
                    nearest = min((dm.get(a, 999) for a in apples_t), default=999)
                    v += 650_000 / (nearest + 1)
                if not self.inside(nh):
                    v -= 10**10
                v += self.jitter(st, m)
                if v > bv:
                    bv = v
                    bm = m
            best = bm

        return best if best in DELTA else "UP"


def move(state: dict, ctx):
    try:
        bot = SnakeBot(state)
        st = bot.norm(state)
        return {"move": bot.choose(st), "revise": False}
    except Exception:
        # Last-resort survival fallback.
        try:
            W = int(state.get("width", 10))
            H = int(state.get("height", 10))
            body = [tuple(x) for x in state["you"]["body"]]
            opp = [tuple(x) for x in state["opponent"]["body"]]
            head = body[0]
            occ = set(body[1:])
            if len(body) > 1:
                occ.discard(body[-1])
            occ |= set(opp[:-1] if len(opp) > 1 else opp)
            for m in DIRS:
                p = add(head, DELTA[m])
                if 0 <= p[0] < W and 0 <= p[1] < H and p not in occ:
                    return {"move": m, "revise": False}
        except Exception:
            pass
        return {"move": "UP", "revise": False}
