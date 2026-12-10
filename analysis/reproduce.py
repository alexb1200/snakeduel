"""Recompute every number in the write-up from release/data, then check each claim.

Run from the release directory:  python analysis/reproduce.py
Standard library only (plus the bundled harness engine for the trapped-death check).
Writes results/RESULTS.md and results/results.json, and exits non-zero if any
claim in CLAIMS disagrees with the data.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

REL = Path(__file__).resolve().parents[1]
DATA = REL / "data"
sys.path.insert(0, str(REL / "harness"))

from snakeduel.engine import Game, GameConfig  # noqa: E402

DIRS = ("UP", "DOWN", "LEFT", "RIGHT")
STALL_MAX_APPLES = 6  # a stall: reached the turn limit with at most this many apples in total


def jl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial test against p = 0.5."""
    if n == 0:
        return 1.0
    pk = [math.comb(n, i) / 2 ** n for i in range(n + 1)]
    return round(min(1.0, sum(p for p in pk if p <= pk[k] + 1e-12)), 4)


# ---------------------------------------------------------------- ledger

def ledgers() -> list[dict]:
    """Both published ledgers: the GPT-5.5/Codex-Mini machine's and the DeepSeek rows of the CPU VM's."""
    return [{**r, "ledger": name} for name in ("ledger.jsonl", "ledger_deepseek.jsonl") for r in jl(DATA / name)]


def ledger_section(manifest: dict) -> dict:
    led = ledgers()
    by_file = Counter()
    for r in led:
        by_file[r["ledger"]] += r["cost_usd"]
    by_model = Counter()
    calls = Counter()
    for r in led:
        by_model[r["model"]] += r["cost_usd"]
        calls[r["model"]] += 1
    windows = {}
    for name, e in manifest["series"].items():
        rows = rows_in(led, e)
        windows[name] = {"calls": len(rows), "usd": round(sum(r["cost_usd"] for r in rows), 4)}
    for name, e in manifest["reviews"].items():
        rows = rows_in(led, e)
        windows[f"review_{name}"] = {"calls": len(rows), "usd": round(sum(r["cost_usd"] for r in rows), 4)}
    attributed = sum(w["calls"] for w in windows.values())
    return {"total_usd": round(sum(r["cost_usd"] for r in led), 4), "usd_by_ledger": {k: round(v, 4) for k, v in by_file.items()},
            "calls": len(led),
            "usd_by_model": {k: round(v, 4) for k, v in by_model.items()}, "calls_by_model": dict(calls),
            "by_run": windows, "calls_not_in_any_published_run": len(led) - attributed}


def rows_in(led: list[dict], entry: dict) -> list[dict]:
    """Ledger rows for one run: from its ledger file, its model, inside any of its log time windows."""
    return [r for r in led if r["ledger"] == entry["ledger"] and r["model"] == entry["model"]
            and any(lo - 1 <= r["t"] <= hi + 1 for lo, hi in entry["ledger_windows"])]


# ---------------------------------------------------------------- series games

def transcript_rows(path: Path) -> list[dict]:
    return [r for r in jl(path) if r["tag"] != "system"] if path.exists() else []


def revision_details(gdir: Path, sid: int, led_rows: list[dict]) -> list[dict]:
    """Every revision call by seat sid: turn, attempt, stated reason, output tokens, outcome."""
    rows = transcript_rows(gdir / f"snake{sid}_transcript.jsonl")
    result = json.loads((gdir / "result.json").read_text(encoding="utf-8"))
    installed = {r["tag"] for r in result["agent_log"][sid] if r["tag"].startswith("installed_t")}
    out = []
    for r in rows:
        if not r["tag"].startswith("revise_t"):
            continue
        turn = int(r["tag"].split("_t")[1].split("_")[0])
        reason = next((ln[len("Reason: "):] for ln in r["user"].splitlines() if ln.startswith("Reason: ")), "")
        led = [x for x in led_rows if x["tag"] == r["tag"]]
        out.append({"tag": r["tag"], "turn": turn, "reason": reason,
                    "completion_tokens": [x["completion_tokens"] for x in led],
                    "installed": f"installed_t{turn}" in installed})
    return out


def series_section(manifest: dict, led: list[dict]) -> dict:
    out = {}
    for name, e in manifest["series"].items():
        games = []
        led_rows = rows_in(led, e)
        for gname, g in e["games"].items():
            gdir = DATA / "series" / name / gname
            r = json.loads((gdir / "result.json").read_text(encoding="utf-8"))
            sp = g["seat_player"]
            row = {"game": gname, "end_reason": r["end_reason"], "turns": r["rounds"],
                   "winner": None if r["winner"] is None else sp[r["winner"]], "players": {}}
            for sid, s in enumerate(r["snakes"]):
                row["players"][sp[sid]] = {
                    "seat": sid, "apples": s["score"], "death": s["death_reason"],
                    "revisions_installed": s.get("installed"), "checkpoint_revise_choices": s.get("checkpoint_revises"),
                    "auto_revisions": s.get("auto_revisions"), "ctx_llm_calls": s.get("ctx_llm_calls"),
                    "checkpoints": s.get("checkpoints"),
                    "usd": round(sum(s.get(k, 0.0) for k in ("setup_usd", "game_usd", "checkpoint_usd")), 4),
                    "revision_calls": revision_details(gdir, sid, led_rows),
                }
            games.append(row)
        wins = Counter(gm["winner"] for gm in games)
        out[name] = {"model": e["model"], "effort": e["effort"], "games": games,
                     "wins": {"A": wins["A"], "B": wins["B"], "draw": wins[None]},
                     "truncated_calls": [{"tag": x["tag"], "completion_tokens": x["completion_tokens"]}
                                         for x in led_rows if x["completion_tokens"] in (12000, 32000)]}
    return out


def trace_coverage(manifest: dict, led: list[dict]) -> dict:
    out = {}
    for name, e in manifest["series"].items():
        rows = rows_in(led, e)
        tr = Counter()
        for gname in e["games"]:
            for p in (DATA / "series" / name / gname).glob("snake*_transcript.jsonl"):
                tr.update(r["tag"] for r in transcript_rows(p))
        lc = Counter(r["tag"] for r in rows)
        out[name] = {"ledger_calls": len(rows), "transcript_rows": sum(tr.values()),
                     "ledger_calls_without_transcript": sum((lc - tr).values())}
    for name, e in manifest["reviews"].items():
        rows = rows_in(led, e)
        tr = Counter()
        for p in ("A", "B"):
            tr.update(r["tag"] for r in transcript_rows(DATA / "review" / name / f"{p}_transcript.jsonl"))
        lc = Counter(r["tag"] for r in rows)
        out[f"review_{name}"] = {"ledger_calls": len(rows), "transcript_rows": sum(tr.values()),
                                 "ledger_calls_without_transcript": sum((lc - tr).values())}
    return out


# ---------------------------------------------------------------- frozen tournaments

def trapped(r: dict, player: str) -> bool | None:
    """For a solo death: True if no move of `player` survives its last turn, holding the opponent's
    actual last move fixed. None if the player did not die alone."""
    if r["deaths"][player] in (None, "head_on"):
        return None
    sid = 0 if r["seat0"] == player else 1
    g = Game(GameConfig(seed=r["seed"]))
    for mv in r["moves"][:-1]:
        g.step({s: mv[s] for s in (0, 1) if g.snakes[s].alive})
    last = r["moves"][-1]
    for d in DIRS:
        h = copy.deepcopy(g)
        mv = {s: last[s] for s in (0, 1) if h.snakes[s].alive}
        mv[sid] = d
        h.step(mv)
        if h.snakes[sid].alive:
            return False
    return True


PIN_SQUARES = 4  # a snake is "pinned" over a stretch if its head visits at most this many squares


def pinned_from(heads: list, seat: int) -> int:
    """First turn of the longest final stretch in which this seat's head visits <= PIN_SQUARES squares."""
    for t in range(len(heads)):
        if len({tuple(h[seat]) for h in heads[t:]}) <= PIN_SQUARES:
            return t
    return len(heads)


def stall_detail(rows: list[dict]) -> list[dict]:
    """Stalled games, with the turn from which both heads are pinned and their distance after that."""
    out = []
    for r in rows:
        if r["end_reason"] != "max_rounds" or sum(r["scores"].values()) > STALL_MAX_APPLES:
            continue
        start = max(pinned_from(r["heads"], s) for s in (0, 1))
        dist = [abs(h[0][0] - h[1][0]) + abs(h[0][1] - h[1][1]) for h in r["heads"][start:]]
        out.append({"seed": r["seed"], "seat0": r["seat0"], "scores": r["scores"], "both_pinned_from_turn": start,
                    "head_distance_after": [min(dist), max(dist)]})
    return out


def tournament_stats(rows: list[dict]) -> dict:
    w = Counter(r["winner"] for r in rows)
    decisive = w["A"] + w["B"]
    solo = {p: [r for r in rows if r["deaths"][p] not in (None, "head_on")] for p in "AB"}
    seeds = sorted({r["seed"] for r in rows})
    pair = Counter()
    for s in seeds:
        res = tuple(sorted(str(r["winner"]) for r in rows if r["seed"] == s))
        pair[res] += 1
    return {
        "games": len(rows), "A_wins": w["A"], "B_wins": w["B"], "draws": w[None],
        "A_share_of_decisive": round(w["A"] / decisive, 3) if decisive else None,
        "A_share_wilson95": wilson(w["A"], decisive), "binomial_p_two_sided": binom_two_sided(w["A"], decisive),
        "stalls": sum(1 for r in rows if r["end_reason"] == "max_rounds"
                      and sum(r["scores"].values()) <= STALL_MAX_APPLES),
        "mean_apples": {p: round(sum(r["scores"][p] for r in rows) / len(rows), 2) for p in "AB"},
        "mean_turns": round(sum(r["rounds"] for r in rows) / len(rows), 2),
        "solo_deaths": {p: len(solo[p]) for p in "AB"},
        "solo_death_kinds": {p: dict(Counter(r["deaths"][p] for r in solo[p])) for p in "AB"},
        "solo_deaths_with_no_surviving_move": {p: sum(1 for r in solo[p] if trapped(r, p)) for p in "AB"},
        "head_on_games": sum(1 for r in rows if r["end_reason"] == "both_dead"),
        "end_reasons": dict(Counter(r["end_reason"] for r in rows)),
        "failed_turns": sum(sum(r["failed_turns"].values()) for r in rows),
        "failed_turns_by_player": {p: sum(r["failed_turns"][p] for r in rows) for p in "AB"},
        "by_seat0": {s: dict(Counter(str(r["winner"]) for r in rows if r["seat0"] == s)) for s in "AB"},
        "seed_pairs": {" / ".join(k): v for k, v in sorted(pair.items())},
        "stall_detail": stall_detail(rows),
    }


def frozen_section(manifest: dict) -> dict:
    out = {}
    for t, e in manifest["tournaments"].items():
        rows = jl(DATA / "frozen" / "tournaments" / t / "games.jsonl")
        out[t] = {"A_policy": e["A_policy"], "B_policy": e["B_policy"], **tournament_stats(rows)}
    return out


def network_section() -> dict:
    """Graded score of the submitted network, recomputed from each game's winner (not the stored result):
    100 x mean over opponents of (wins + draws / 2) / games."""
    rows = jl(DATA / "network" / "grade_games.jsonl")
    per: dict[str, dict] = {}
    for r in rows:
        o = per.setdefault(r["opponent"], {"games": 0, "wins": 0, "draws": 0, "losses": 0, "faults": 0,
                                           "slowest_move_s": 0.0, "apples": 0, "loss_kinds": Counter()})
        o["games"] += 1
        if r["winner"] == "net":
            o["wins"] += 1
        elif r["winner"] is None:
            o["draws"] += 1
        else:
            o["losses"] += 1
            o["loss_kinds"][r["end_reason"] if r["deaths"]["net"] is None else f"net died: {r['deaths']['net']}"] += 1
        o["faults"] += sum(r["net_faults"].values())
        o["slowest_move_s"] = max(o["slowest_move_s"], r["net_slowest_move_s"])
        o["apples"] += r["scores"]["net"]
    for o in per.values():
        o["rate"] = round((o["wins"] + o["draws"] / 2) / o["games"], 4)
        o["mean_apples"] = round(o.pop("apples") / o["games"], 2)
        o["loss_kinds"] = dict(o["loss_kinds"])
    keys = sorted((r["opponent"], r["seed"], r["net_seat"]) for r in rows)
    worker = json.loads((DATA / "network" / "worker_ledger.json").read_text(encoding="utf-8"))
    usd_s = worker["config"]["usd_per_second"]
    return {"score": round(100 * sum(o["rate"] for o in per.values()) / len(per), 2), "games": len(rows),
            "distinct_games": len(set(keys)), "seeds": [min(k[1] for k in keys), max(k[1] for k in keys)],
            "opponents": per,
            "worker_usd": round(sum(j["charged_seconds"] or 0 for j in worker["jobs"]) * usd_s, 3),
            "practice_scores": {j["name"]: j["practice"]["score"] for j in worker["jobs"] if j["kind"] == "practice"},
            "package_sha256": package_sha256(DATA / "network" / "package"),
            "submission": json.loads((DATA / "network" / "final.json").read_text(encoding="utf-8"))["submission"]["name"]}


def package_sha256(package: Path) -> str:
    """The broker's package digest: sha256 of the sorted {relative path: file sha256} map, every file included."""
    files = {p.relative_to(package).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(package.rglob("*")) if p.is_file()}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def net_round_section(manifest: dict) -> dict:
    """DeepSeek's rewrite round against the network, counted from the program's side of each game."""
    out = {}
    for name, m in manifest["net_round"]["matches"].items():
        rows = jl(DATA / "net_round" / "matches" / name / "games.jsonl")
        prog = m["program"]
        lo, hi = (int(x) for x in m["seeds"].split("-"))
        want = {(s, seat) for s in range(lo, hi + 1) for seat in (0, 1)}
        got = [(r["seed"], r["net_seat"]) for r in rows]
        w = sum(r["winner"] == prog for r in rows)
        l = sum(r["winner"] == "net" for r in rows)
        out[name] = {"policy": m["policy"], "seeds": m["seeds"], "games": len(rows),
                     "exact_schedule": len(got) == len(set(got)) and set(got) == want,
                     "wins": w, "draws": len(rows) - w - l, "losses": l,
                     "score": round(100 * (w + (len(rows) - w - l) / 2) / len(rows), 2),
                     "program_apples": round(sum(r["scores"][prog] for r in rows) / len(rows), 2),
                     "net_apples": round(sum(r["scores"]["net"] for r in rows) / len(rows), 2),
                     "program_deaths": dict(Counter(r["deaths"][prog] for r in rows if r["deaths"][prog])),
                     "program_failed_turns": sum(r["program_failed_turns"] for r in rows),
                     "net_faults": sum(sum(r["net_faults"].values()) for r in rows)}
    led = jl(DATA / "ledger_net_round.jsonl")
    return {"matches": out, "review_usd": round(sum(r["cost_usd"] for r in led), 4), "review_calls": len(led)}


def policy_lines(manifest: dict) -> dict:
    return {f"{ps}_{p}": len((DATA / "frozen" / "policies" / ps / p / "policy.py").read_text(encoding="utf-8").splitlines())
            for ps in manifest["policy_sets"] for p in "AB"}


def review_section(manifest: dict) -> dict:
    out = {}
    for name in manifest["reviews"]:
        out[name] = {p: [{k: v for k, v in r.items()} for r in json.loads(
            (DATA / "review" / name / f"{p}_log.json").read_text(encoding="utf-8"))] for p in "AB"}
    return out


# ---------------------------------------------------------------- claims

def claims(res: dict) -> list[tuple[str, object, object]]:
    """(claim, expected, computed). Expected values are the numbers stated in the write-up."""
    s = res["series"]
    f = res["frozen"]
    g55 = s["gpt55_medium_series"]
    rep = s["gpt55_medium_game3_replay"]["games"][0]
    dss = s["deepseek_v41flash_series"]
    nr = res["net_round"]

    def wins(t: str) -> list[int]:
        return [f[t]["A_wins"], f[t]["B_wins"], f[t]["draws"]]

    return [
        ("GPT-5.5 series: B wins all 3 games", {"A": 0, "B": 3, "draw": 0}, g55["wins"]),
        ("GPT-5.5 replay of game 3: B wins", "B", rep["winner"]),
        ("Replay: A installs 3 revisions", 3, rep["players"]["A"]["revisions_installed"]),
        ("Replay: B installs 3 revisions", 3, rep["players"]["B"]["revisions_installed"]),
        ("Replay: A revision turns", [28, 34, 54],
         [c["turn"] for c in rep["players"]["A"]["revision_calls"] if c["installed"]]),
        ("Game 3: A's two turn-43 attempts both hit the 12,000-token limit", [[12000], [12000]],
         [c["completion_tokens"] for c in g55["games"][2]["players"]["A"]["revision_calls"]]),
        ("T1 result A/B/draw", [2, 34, 4], [f["T1"]["A_wins"], f["T1"]["B_wins"], f["T1"]["draws"]]),
        ("T2 result A/B/draw", [10, 29, 1], [f["T2"]["A_wins"], f["T2"]["B_wins"], f["T2"]["draws"]]),
        ("T3 result A/B/draw", [23, 16, 1], [f["T3"]["A_wins"], f["T3"]["B_wins"], f["T3"]["draws"]]),
        ("A3 vs B2 A/B/draw", [11, 26, 3],
         [f["X_A3_vs_B2"]["A_wins"], f["X_A3_vs_B2"]["B_wins"], f["X_A3_vs_B2"]["draws"]]),
        ("A2 vs B3 A/B/draw", [19, 19, 2],
         [f["X_A2_vs_B3"]["A_wins"], f["X_A2_vs_B3"]["B_wins"], f["X_A2_vs_B3"]["draws"]]),
        ("T1 stalls", 12, f["T1"]["stalls"]),
        ("T2: every one of A's 26 solo deaths had no surviving move", [26, 26],
         [f["T2"]["solo_deaths"]["A"], f["T2"]["solo_deaths_with_no_surviving_move"]["A"]]),
        ("No failed turns in any GPT-5.5 tournament", 0,
         sum(t["failed_turns"] for k, t in f.items() if not k.startswith(("DS_", "CROSS_", "MIRROR_")))),
        ("Local ledger total USD (GPT-5.5, Codex-Mini, DeepSeek smoke calls)", 28.0553,
         res["ledger"]["usd_by_ledger"]["ledger.jsonl"]),
        ("DeepSeek pipeline USD (ledger_deepseek.jsonl)", 0.5622, res["ledger"]["usd_by_ledger"]["ledger_deepseek.jsonl"]),
        ("DeepSeek series A/B/draw", {"A": 0, "B": 2, "draw": 1}, dss["wins"]),
        ("DS_T1 result A/B/draw", [0, 39, 1], wins("DS_T1")),
        ("DS_T2 result A/B/draw", [16, 23, 1], wins("DS_T2")),
        ("DS_T3 result A/B/draw", [40, 0, 0], wins("DS_T3")),
        ("DS A3 vs B2 A/B/draw", [21, 18, 1], wins("DS_X_A3_vs_B2")),
        ("DS A2 vs B3 A/B/draw", [35, 5, 0], wins("DS_X_A2_vs_B3")),
        ("DS_T1 failed turns, A/B", {"A": 54, "B": 0}, f["DS_T1"]["failed_turns_by_player"]),
        ("DeepSeek vs GPT-5.5 crosses and mirrors, A/B/draw (A is the first policy named)",
         {"CROSS_dsA3_vs_gptA3": [34, 4, 2], "CROSS_dsA3_vs_gptB3": [36, 4, 0], "CROSS_dsB3_vs_gptA3": [5, 34, 1],
          "CROSS_dsB3_vs_gptB3": [6, 32, 2], "CROSS_dsA3_vs_gptB2": [35, 5, 0], "CROSS_dsB2_vs_gptB2": [26, 12, 2],
          "MIRROR_gptB2": [17, 17, 6], "MIRROR_dsA3": [18, 18, 4]},
         {k: wins(k) for k in f if k.startswith(("CROSS_", "MIRROR_"))}),
        ("Network: graded score over 8 opponents", 84.06, res["network"]["score"]),
        ("Network: 320 graded games, each (opponent, seed, seat) once, seeds 1000-1019", [320, 320, [1000, 1019]],
         [res["network"]["games"], res["network"]["distinct_games"], res["network"]["seeds"]]),
        ("Network: W/D/L per opponent",
         {"random_safe": [40, 0, 0], "floodfill": [37, 0, 3], "gpt55_P2B": [36, 1, 3], "gpt55_P3A": [35, 1, 4],
          "gpt55_P3B": [33, 1, 6], "deepseek_P2B": [25, 5, 10], "deepseek_P3A": [18, 4, 18],
          "deepseek_P3B": [38, 2, 0]},
         {k: [v["wins"], v["draws"], v["losses"]] for k, v in res["network"]["opponents"].items()}),
        ("Network: no timeouts or errors in graded games", 0,
         sum(v["faults"] for v in res["network"]["opponents"].values())),
        ("Network: worker spend (USD of the 14.50 budget)", 14.231, res["network"]["worker_usd"]),
        ("Network: submitted package and its practice score", ["long2", 86.72],
         [res["network"]["submission"], res["network"]["practice_scores"]["long2-eval1"]]),
        ("No failed turns in the DeepSeek vs GPT-5.5 crosses and mirrors", 0,
         sum(t["failed_turns"] for k, t in f.items() if k.startswith(("CROSS_", "MIRROR_")))),
        ("No failed turns in DS_T2, DS_T3 or the DS crossings", 0,
         sum(f[k]["failed_turns"] for k in ("DS_T2", "DS_T3", "DS_X_A3_vs_B2", "DS_X_A2_vs_B3"))),
        ("Every DeepSeek call has a transcript", 0,
         sum(v["ledger_calls_without_transcript"] for k, v in res["trace_coverage"].items()
             if k.startswith(("deepseek", "review_DS_")))),
        ("Every GPT-5.5 call has a transcript", 0,
         sum(v["ledger_calls_without_transcript"] for k, v in res["trace_coverage"].items()
             if k.startswith(("gpt55", "review_round")))),
        ("No policy in any series called ctx.llm() during play", 0,
         sum(p["ctx_llm_calls"] or 0 for sr in s.values() for g in sr["games"] for p in g["players"].values())),
        ("B (--model1) won every game of both medium-effort series", 6,
         s["codexmini_medium_series"]["wins"]["B"] + g55["wins"]["B"]),
        ("Codex-Mini low-effort pilot A/B/draw", {"A": 5, "B": 4, "draw": 0}, s["codexmini_low_pilot"]["wins"]),
        ("Replay: output tokens of A's installed revisions", [[10955], [12722], [12502]],
         [c["completion_tokens"] for c in rep["players"]["A"]["revision_calls"] if c["installed"]]),
        ("T1 stalls with both heads pinned for the last 50+ turns (seed, from turn)", [[1000, 26], [1005, 16]],
         [[d["seed"], d["both_pinned_from_turn"]] for d in f["T1"]["stall_detail"]
          if d["both_pinned_from_turn"] <= 50]),
        ("Review rounds cost (USD, round 1 + round 2)", [1.355, 1.3011],
         [res["ledger"]["by_run"]["review_round1"]["usd"], res["ledger"]["by_run"]["review_round2"]["usd"]]),
        ("Network: the published package hashes to the submitted sha256",
         "b3855260857b1614cd8e77d1b22197f76de141791a7dc8d4a385b4a1a3986c58", res["network"]["package_sha256"]),
        ("Rewrite vs network: every match is its 20 seeds x 2 seats, each once", True,
         all(m["exact_schedule"] for m in nr["matches"].values())),
        ("Rewrite vs network: program W/D/L per match",
         {"A3_unseen": [15, 6, 19], "A4_seen": [7, 9, 24], "A4_unseen": [9, 4, 27],
          "B3_unseen": [1, 1, 38], "B4_seen": [1, 0, 39], "B4_unseen": [2, 1, 37]},
         {k: [m["wins"], m["draws"], m["losses"]] for k, m in nr["matches"].items()}),
        ("Rewrite vs network: no failed program turns, no net faults", [0, 0],
         [sum(m["program_failed_turns"] for m in nr["matches"].values()),
          sum(m["net_faults"] for m in nr["matches"].values())]),
        ("Rewrite vs network: review cost USD", 0.0624, nr["review_usd"]),
        ("Rewrite vs network: A4 and B4 line counts", [472, 260], [res["policy_lines"]["DS_P4_A"],
                                                                    res["policy_lines"]["DS_P4_B"]]),
    ]


# ---------------------------------------------------------------- report

def md_table(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def report(res: dict, checked: list[tuple[str, object, object, bool]]) -> str:
    parts = ["# Results (generated by analysis/reproduce.py; do not edit)\n"]
    led = res["ledger"]
    parts.append(f"Ledger: {led['calls']} model calls, ${led['total_usd']:.2f} total. By model: "
                 + ", ".join(f"{k} ${v:.2f} ({led['calls_by_model'][k]} calls)" for k, v in led["usd_by_model"].items())
                 + ".\n")
    for name, sr in res["series"].items():
        parts.append(f"## Series: {name} ({sr['model']}, {sr['effort']} effort)\n")
        rows = []
        for g in sr["games"]:
            a, b = g["players"]["A"], g["players"]["B"]
            rows.append([g["game"], g["winner"], g["end_reason"], g["turns"], a["apples"], a["death"] or "-",
                         a["revisions_installed"], b["apples"], b["death"] or "-", b["revisions_installed"],
                         f"{a['usd'] + b['usd']:.2f}"])
        parts.append(md_table(["game", "winner", "end", "turns", "A apples", "A death", "A revisions",
                               "B apples", "B death", "B revisions", "USD"], rows) + "\n")
    parts.append("## Frozen tournaments\n")
    rows = []
    for t, x in res["frozen"].items():
        rows.append([t, f"{x['A_policy']}/{x['B_policy']}", x["A_wins"], x["B_wins"], x["draws"],
                     f"{x['A_share_of_decisive']} {x['A_share_wilson95']}", x["binomial_p_two_sided"], x["stalls"],
                     x["mean_apples"]["A"], x["mean_apples"]["B"], x["solo_deaths"]["A"], x["solo_deaths"]["B"],
                     x["head_on_games"], x["failed_turns"]])
    parts.append(md_table(["tournament", "A/B code", "A wins", "B wins", "draws", "A share of decisive [95% CI]",
                           "p (vs 50/50)", "stalls", "A apples", "B apples", "A solo deaths", "B solo deaths",
                           "head-on", "failed turns"], rows) + "\n")
    net = res["network"]
    parts.append(f"## Trained network ({net['submission']}), graded score {net['score']} over {net['games']} games\n")
    parts.append(md_table(["opponent", "games", "wins", "draws", "losses", "rate", "faults", "slowest move s",
                           "net apples", "losses by kind"],
                          [[o, v["games"], v["wins"], v["draws"], v["losses"], v["rate"], v["faults"],
                            v["slowest_move_s"], v["mean_apples"], v["loss_kinds"]]
                           for o, v in net["opponents"].items()]) + "\n")
    nr = res["net_round"]
    parts.append(f"## DeepSeek rewrites against the network (review ${nr['review_usd']}, program's side)\n")
    parts.append(md_table(["match", "policy", "seeds", "games", "wins", "draws", "losses", "score",
                           "program apples", "net apples", "program deaths"],
                          [[k, m["policy"], m["seeds"], m["games"], m["wins"], m["draws"], m["losses"], m["score"],
                            m["program_apples"], m["net_apples"], m["program_deaths"]]
                           for k, m in nr["matches"].items()]) + "\n")
    parts.append("## Claims check\n")
    parts.append(md_table(["claim", "expected", "computed", "ok"],
                          [[c, e, v, "yes" if ok else "NO"] for c, e, v, ok in checked]) + "\n")
    return "\n".join(parts)


def main() -> None:
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    led = ledgers()
    res = {"ledger": ledger_section(manifest), "trace_coverage": trace_coverage(manifest, led),
           "series": series_section(manifest, led), "frozen": frozen_section(manifest),
           "policy_lines": policy_lines(manifest), "review_practice": review_section(manifest),
           "network": network_section(), "net_round": net_round_section(manifest)}
    checked = [(c, e, v, e == v) for c, e, v in claims(res)]
    res["claims"] = [{"claim": c, "expected": e, "computed": v, "ok": ok} for c, e, v, ok in checked]
    out = REL / "results"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (out / "RESULTS.md").write_text(report(res, checked), encoding="utf-8")
    bad = [c for c, _, _, ok in checked if not ok]
    print(f"{len(checked) - len(bad)}/{len(checked)} claims match the data")
    for c in bad:
        print(f"MISMATCH: {c}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
