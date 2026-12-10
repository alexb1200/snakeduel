# policy.py
# SnakeDuel policy.
# Revision goals:
# - Stay tactically safe with exact simultaneous collision simulation.
# - Be more apple-aggressive when separated and/or trailing.
# - Predict opponent apple races instead of assuming every far-away move is a
#   perfect blocking move.
# - Blend paranoid minimax with an opponent-intent model when heads are far apart.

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

        # Old heads and non-vacated body segments remain collision targets.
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
        nh, ate, nb = self.body_after_own_move(body, move, apples_t)
        if not self.in_bounds(nh):
            return -9_000_000
        pen = 0
        if nh in nb[1:]:
            pen -= 8_000_000

        if len(other) > 1:
            if nh in other[:-1]:
                pen -= 7_000_000
            elif nh == other[-1]:
                pen -= 55_000
        elif nh == other[0]:
            pen -= 7_000_000

        for om in DIRS:
            if add(other[0], DELTA[om]) == nh:
                pen -= 230_000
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

    def plausible_safe_moves(self, body, other, apples_t):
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

    def separation_mode(self, st):
        us, op, apples_t, us_score, op_score, turn, *_ = st
        hdist = manhattan(us[0], op[0])
        remaining = max(0, self.max_turns - turn)
        score_diff = us_score - op_score

        if hdist <= 3:
            return 0.0
        if hdist == 4:
            return 0.18
        if hdist == 5:
            return 0.32

        # When far apart, the opponent usually races apples/space; paranoid
        # maximin over-credits bizarre long-distance blocking moves. If behind,
        # accept a little more apple-race risk.
        lam = 0.48
        if score_diff < 0:
            lam += min(0.22, 0.06 * (-score_diff))
        if remaining <= 15:
            lam -= 0.10
        if hdist >= 8:
            lam += 0.08
        return max(0.0, min(0.72, lam))

    def evaluate(self, st):
        tv = self.terminal_value(st)
        if tv is not None:
            return tv

        us, op, apples_t, us_score, op_score, turn, us_alive, op_alive = st
        apples = list(apples_t)
        score_diff = us_score - op_score
        remaining = max(0, self.max_turns - turn)
        hdist = manhattan(us[0], op[0])
        separated = hdist >= 6

        # Dynamic map: interiors blocked, tails/head origins treated as near-future
        # passable for macro territory and apple races.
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
        reachable_u = []
        reachable_o = []

        # Aggression rises if behind and separated; this is exactly where waiting
        # loses on score and head danger is low.
        trail = max(0, -score_diff)
        lead = max(0, score_diff)
        race_aggr = 1.0
        if separated:
            race_aggr += 0.18
        if trail:
            race_aggr += min(0.50, 0.14 * trail)
        if remaining <= 25 and score_diff < 0:
            race_aggr += 0.20
        if remaining <= 12 and score_diff < 0:
            race_aggr += 0.25

        if apples:
            for a in apples:
                da = du.get(a)
                db = do.get(a)

                if da is not None:
                    reachable_u.append((da, a))
                    apple_score += race_aggr * (1280.0 / (da + 1))
                    closest_u = da if closest_u is None else min(closest_u, da)
                else:
                    apple_score -= 150

                if db is not None:
                    reachable_o.append((db, a))
                    apple_score -= 1060.0 / (db + 1)
                    closest_o = db if closest_o is None else min(closest_o, db)
                else:
                    apple_score += 90

                if da is not None and (db is None or da < db):
                    apples_closer_u += 1
                    margin = 8 if db is None else min(8, db - da)
                    apple_score += race_aggr * (455 + 58 * margin)
                    if trail:
                        apple_score += min(380, 75 * trail) / (da + 1)
                elif db is not None and (da is None or db < da):
                    apples_closer_o += 1
                    margin = 8 if da is None else min(8, da - db)
                    apple_score -= 390 + 50 * margin
                    # If opponent is ahead and closer to an apple, penalize more:
                    # letting it snowball is usually worse than accepting a route.
                    if score_diff < 0:
                        apple_score -= min(520, 95 * trail) / (db + 1)
                else:
                    # Tied races are only good when ahead or when separated and
                    # desperate enough to contest.
                    if da is not None:
                        if score_diff > 0:
                            apple_score += 25
                        elif separated and trail >= 2:
                            apple_score += 30
                        else:
                            apple_score -= 80

            if closest_u is not None and closest_o is not None:
                apple_score += race_aggr * 120 * (closest_o - closest_u)

            apple_score += 250 * race_aggr * apples_closer_u - 215 * apples_closer_o

            # Explicit nearest-apple urgency when trailing.
            if reachable_u:
                du0, au0 = min(reachable_u)
                apple_score += race_aggr * max(0, 760 - 82 * du0)
                if trail:
                    apple_score += min(1200, 260 * trail) / (du0 + 1)
            if reachable_o and score_diff <= 0:
                do0, ao0 = min(reachable_o)
                our_to_their = du.get(ao0)
                if our_to_their is None or do0 + 1 < our_to_their:
                    apple_score -= 420 / (do0 + 1) + 95 * trail

        u_mob = self.mobility(us, op, apples_t)
        o_mob = self.mobility(op, us, apples_t)

        center = ((self.W - 1) / 2.0, (self.H - 1) / 2.0)
        center_term = -6.3 * (
            abs(us[0][0] - center[0]) + abs(us[0][1] - center[1])
        ) + 4.8 * (
            abs(op[0][0] - center[0]) + abs(op[0][1] - center[1])
        )

        head_term = 0
        if hdist <= 3:
            head_term += 255 * (u_mob - o_mob)
            if score_diff <= 0:
                head_term -= 175 * (4 - hdist)
            else:
                head_term += 75 * (4 - hdist)
        elif hdist <= 5:
            head_term += 80 * (u_mob - o_mob)

        u_next = {}
        o_next = {}
        for m in self.plausible_safe_moves(us, op, apples_t):
            u_next[add(us[0], DELTA[m])] = m
        for m in self.plausible_safe_moves(op, us, apples_t):
            o_next[add(op[0], DELTA[m])] = m
        common = set(u_next) & set(o_next)
        if common:
            if score_diff <= 0:
                head_term -= 300 * len(common)
            else:
                head_term += 90 * len(common)

        trap_term = 0
        if u_space < len(us) + 2:
            trap_term -= 1350 * (len(us) + 2 - u_space)
        if o_space < len(op) + 2:
            trap_term += 1080 * (len(op) + 2 - o_space)

        if u_space < len(us) + 8:
            trap_term -= 150 * (len(us) + 8 - u_space)
        if o_space < len(op) + 8:
            trap_term += 120 * (len(op) + 8 - o_space)

        tail_term = self.tail_distance_bonus(us, blocked) - self.tail_distance_bonus(op, blocked)

        endgame_score_term = 0
        if remaining <= 28:
            endgame_score_term += (28 - remaining) * 565 * score_diff
        if remaining <= 8 and score_diff > 0:
            trap_term *= 1.20
            head_term -= 160 * max(0, 2 - hdist)

        length_term = 7 * (len(us) - len(op))
        edge_term = -5.3 * edge_owned_u + 3.4 * edge_owned_o
        local_reach_term = 22 * (cut_u - cut_o)

        # Score is still king, but while behind and separated make the heuristic
        # value apple-seeking enough to take safe routes instead of maximizing
        # pretty territory.
        score_weight = 12750
        if remaining <= 20:
            score_weight += 350
        if separated and score_diff < 0:
            score_weight += 450

        return (
            score_weight * score_diff
            + endgame_score_term
            + 75 * (u_vor - o_vor)
            + 18 * (u_space - o_space)
            + 320 * (u_mob - o_mob)
            + apple_score
            + center_term
            + head_term
            + trap_term
            + 2.0 * (contested if u_space >= o_space else -contested)
            + 4.6 * tail_term
            + length_term
            + edge_term
            + local_reach_term
        )

    def ordered_my_moves(self, st):
        us, op, apples, us_score, op_score, turn, *_ = st
        apples_set = set(apples)
        moves = list(DIRS)
        score_diff = us_score - op_score
        hdist = manhattan(us[0], op[0])
        separated = hdist >= 6

        def key(m):
            nh = add(us[0], DELTA[m])
            k = self.static_move_penalty(us, op, apples, m)
            if k < -5_000_000:
                return k + self.small_bias(st, m)

            ate = nh in apples_set
            if ate:
                k += 102_000
                if score_diff < 0:
                    k += 34_000 * min(3, -score_diff)

            if apples:
                dmin = min(manhattan(nh, a) for a in apples)
                # Stronger apple pull when far/trailing.
                pull = 58
                if separated:
                    pull += 18
                if score_diff < 0:
                    pull += min(34, 10 * (-score_diff))
                k -= pull * dmin

                # Prefer moving toward apples we are likely to win.
                for a in apples:
                    da = manhattan(nh, a)
                    db = manhattan(op[0], a)
                    if da < db or separated:
                        k += max(0, 760 - 105 * da) * (0.24 if score_diff >= 0 else 0.36)

            k += 0.36 * self.chamber_score_after_move(us, op, apples, m)

            # Avoid/embrace head collision depending on score, but do not over-
            # fear it when very far and just racing.
            for om in DIRS:
                if add(op[0], DELTA[om]) == nh:
                    k -= 32_000 if us_score > op_score else 120_000

            k += min(nh[0], self.W - 1 - nh[0], nh[1], self.H - 1 - nh[1]) * 43
            k += self.small_bias(st, m)
            return k

        moves.sort(key=key, reverse=True)
        return moves

    def opponent_move_raw_score(self, st, m):
        """Intent model for opponent. Higher means opponent is more likely to
        choose this move for its own score/safety, not necessarily to minimize us.
        """
        us, op, apples, us_score, op_score, turn, *_ = st
        apples_set = set(apples)
        nh = add(op[0], DELTA[m])
        k = self.static_move_penalty(op, us, apples, m)
        if k < -5_000_000:
            return k

        ate = nh in apples_set
        if ate:
            k += 108_000
            if op_score <= us_score:
                k += 18_000

        if apples:
            dmin = min(manhattan(nh, a) for a in apples)
            k -= 64 * dmin
            for a in apples:
                da = manhattan(nh, a)
                db = manhattan(us[0], a)
                if da < db:
                    k += max(0, 720 - 95 * da) * 0.30
                elif da == db:
                    k += 45

        k += 0.32 * self.chamber_score_after_move(op, us, apples, m)

        for mm in DIRS:
            if add(us[0], DELTA[mm]) == nh:
                k += 24_000 if op_score >= us_score else -28_000

        k += min(nh[0], self.W - 1 - nh[0], nh[1], self.H - 1 - nh[1]) * 42
        return k

    def ordered_op_moves(self, st):
        moves = list(DIRS)
        moves.sort(key=lambda m: self.opponent_move_raw_score(st, m), reverse=True)
        return moves

    def combine_op_replies(self, st, child_vals, op_moves):
        """Return the effective value of a my-move after considering opponent
        replies. Near-head situations use strict minimax. Far/separated positions
        blend minimax with an opponent apple-race intent model.
        """
        if not child_vals:
            return -math.inf

        worst = min(child_vals)
        lam = self.separation_mode(st)
        if lam <= 0.001:
            return worst

        raw = [self.opponent_move_raw_score(st, m) for m in op_moves]
        mx = max(raw)
        # Softmax scale: scores are large; this keeps top intended moves dominant
        # without making the model deterministic.
        weights = []
        for r in raw:
            if r < -4_000_000:
                weights.append(0.0)
            else:
                weights.append(math.exp(max(-40.0, min(40.0, (r - mx) / 65000.0))))
        sw = sum(weights)
        if sw <= 0:
            return worst

        avg = sum(v * w for v, w in zip(child_vals, weights)) / sw

        # Also include the worst among the two most plausible opponent moves. This
        # catches apple races while ignoring very implausible detours.
        ranked = sorted(range(len(op_moves)), key=lambda i: raw[i], reverse=True)
        plausible_worst = min(child_vals[i] for i in ranked[: min(2, len(ranked))])
        intent_val = 0.65 * avg + 0.35 * plausible_worst

        return (1.0 - lam) * worst + lam * intent_val

    def search(self, st, depth, alpha=-math.inf, beta=math.inf):
        self.check_time()

        tv = self.terminal_value(st)
        if tv is not None:
            return tv
        if depth <= 0:
            return self.evaluate(st)

        key = (st, depth)
        entry = self.cache.get(key)
        if entry is not None:
            return entry

        best = -math.inf
        my_moves = self.ordered_my_moves(st)
        op_moves = self.ordered_op_moves(st)
        lam = self.separation_mode(st)

        for mm in my_moves:
            vals = []
            strict_worst = math.inf
            for om in op_moves:
                ns = self.step(st, mm, om)
                val = self.search(ns, depth - 1, alpha, beta)
                vals.append(val)
                if val < strict_worst:
                    strict_worst = val
                # Alpha pruning is sound only in strict mode. In mixed mode, still
                # allow a light cutoff on catastrophic strict-worst replies.
                if lam <= 0.001 and strict_worst <= alpha:
                    break
                if lam > 0.001 and strict_worst < alpha - 2_000_000:
                    break

            worst = self.combine_op_replies(st, vals, op_moves[: len(vals)])
            if worst > best:
                best = worst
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
        details = {}

        op_moves_all = self.ordered_op_moves(st)

        for mm in self.ordered_my_moves(st):
            vals = []
            for om in op_moves_all:
                ns = self.step(st, mm, om)
                val = self.search(ns, depth - 1, best_val, math.inf)
                vals.append(val)

            eff = self.combine_op_replies(st, vals, op_moves_all)
            worst_reply_idx = min(range(len(vals)), key=lambda i: vals[i]) if vals else 0
            details[mm] = (eff, op_moves_all[worst_reply_idx] if vals else None)

            b = self.small_bias(st, mm)
            if eff > best_val + 35 or (abs(eff - best_val) <= 35 and b > best_bias):
                best_val = eff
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
                score -= 70_000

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
                score += 190_000
                if us_score < op_score:
                    score += 35_000 * min(3, op_score - us_score)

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
                pull = 96 + (18 if us_score < op_score else 0)
                score -= pull * min(manhattan(nh, a) for a in apples)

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
    score_diff = int(state["you"].get("score", 0)) - int(state["opponent"].get("score", 0))
    hdist = manhattan(tuple(state["you"]["body"][0]), tuple(state["opponent"]["body"][0]))

    max_depth = 5
    if remaining <= 14:
        max_depth = 6
    elif total_len <= 24 and turn >= 8:
        max_depth = 6
    elif total_len > 56:
        max_depth = 4

    # If far and trailing, spend depth on apple-race lookahead if the board is not
    # too crowded. This revision intentionally becomes more proactive.
    if hdist >= 6 and score_diff < 0 and total_len <= 34 and remaining > 12:
        max_depth = max(max_depth, 6)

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
