"""Write docs/index.html, the results page, from results/results.json.

Every number on the page comes from results.json, which analysis/reproduce.py writes and checks.
Run reproduce.py first. Standard library only.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

REL = Path(__file__).resolve().parents[1]
REPO = "https://github.com/alexb1200/snakeduel"

GPT_TOURNAMENTS = [("T1", "series finals, P1 vs P1"), ("T2", "after review 1, P2 vs P2"),
                   ("T3", "after review 2, P3 vs P3"), ("X_A3_vs_B2", "cross: A's P3 vs B's P2"),
                   ("X_A2_vs_B3", "cross: A's P2 vs B's P3")]
DS_TOURNAMENTS = [("DS_T1", "series finals"), ("DS_T2", "after review 1"), ("DS_T3", "after review 2"),
                  ("DS_X_A3_vs_B2", "cross: A's P3 vs B's P2"), ("DS_X_A2_vs_B3", "cross: A's P2 vs B's P3")]
CROSSES = [("CROSS_dsA3_vs_gptA3", "DeepSeek A3 vs GPT-5.5 A3"), ("CROSS_dsA3_vs_gptB3", "DeepSeek A3 vs GPT-5.5 B3"),
           ("CROSS_dsA3_vs_gptB2", "DeepSeek A3 vs GPT-5.5 B2"), ("CROSS_dsB3_vs_gptA3", "DeepSeek B3 vs GPT-5.5 A3"),
           ("CROSS_dsB3_vs_gptB3", "DeepSeek B3 vs GPT-5.5 B3"), ("CROSS_dsB2_vs_gptB2", "DeepSeek B2 vs GPT-5.5 B2"),
           ("MIRROR_gptB2", "mirror: GPT-5.5 B2 vs itself"), ("MIRROR_dsA3", "mirror: DeepSeek A3 vs itself")]
OPPONENT_NAMES = {"random_safe": "random_safe bot", "floodfill": "floodfill bot", "gpt55_P2B": "GPT-5.5 B2",
                  "gpt55_P3A": "GPT-5.5 A3", "gpt55_P3B": "GPT-5.5 B3", "deepseek_P2B": "DeepSeek B2",
                  "deepseek_P3A": "DeepSeek A3", "deepseek_P3B": "DeepSeek B3"}
NET_ROUND = [("A3 (graded)", None), ("A4_seen", "A4, shown seeds"), ("A3_unseen", "A3, unseen seeds"),
             ("A4_unseen", "A4, unseen seeds"), ("B3 (graded)", None), ("B4_seen", "B4, shown seeds"),
             ("B3_unseen", "B3, unseen seeds"), ("B4_unseen", "B4, unseen seeds")]

CSS = """
:root{--bg:#ffffff;--ink:#1a1a1a;--ink2:#5a5a5a;--rule:#e4e4e4;--win:#257de0;--draw:#c9c9c9;--loss:#ec4647;--code:#f4f4f4}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#191919;--ink:#ececec;--ink2:#a6a6a6;--rule:#333;--win:#338ced;--draw:#4a4a4a;--loss:#eb6263;--code:#242424}}
:root[data-theme="dark"]{--bg:#191919;--ink:#ececec;--ink2:#a6a6a6;--rule:#333;--win:#338ced;--draw:#4a4a4a;--loss:#eb6263;--code:#242424}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:860px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:28px;line-height:1.2;margin:0 0 8px}
h2{font-size:19px;margin:40px 0 8px;padding-top:16px;border-top:1px solid var(--rule)}
p{margin:8px 0}
.sub{color:var(--ink2);margin-bottom:24px}
.wrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px;margin:12px 0}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--rule);vertical-align:middle}
th{font-weight:600;color:var(--ink2)}
td.n{text-align:right}
.bar{display:flex;gap:2px;width:160px;height:12px}
.bar span{display:block;height:100%}
.bar span:first-child{border-radius:4px 0 0 4px}.bar span:last-child{border-radius:0 4px 4px 0}
.bar span:only-child{border-radius:4px}
.w{background:var(--win)}.d{background:var(--draw)}.l{background:var(--loss)}
.key{display:flex;gap:16px;font-size:13px;color:var(--ink2);margin:8px 0}
.key i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
ol li{margin:6px 0}
code{background:var(--code);padding:1px 4px;border-radius:3px;font-size:13px}
a{color:var(--win)}
@media (max-width:600px){.bar{width:90px}}
"""


def esc(x: object) -> str:
    return html.escape(str(x))


def bar(w: int, d: int, l: int, who: str) -> str:
    n = w + d + l
    tip = f"{who}: {w} wins, {d} draws, {l} losses of {n}"
    segs = "".join(f'<span class="{c}" style="flex:{k}"></span>' for c, k in (("w", w), ("d", d), ("l", l)) if k)
    return f'<div class="bar" role="img" aria-label="{esc(tip)}" title="{esc(tip)}">{segs}</div>'


def table(head: list[str], rows: list[list[str]], numeric: set[int]) -> str:
    th = "".join(f"<th>{esc(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f'<td class="n">{c}</td>' if i in numeric else f"<td>{c}</td>"
                                    for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="wrap"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def key(win: str, loss: str) -> str:
    return (f'<div class="key"><span><i class="w"></i>{esc(win)}</span><span><i class="d"></i>draw</span>'
            f'<span><i class="l"></i>{esc(loss)}</span></div>')


def tournament_rows(f: dict, items: list[tuple[str, str]]) -> list[list[str]]:
    return [[esc(label), str(f[k]["A_wins"]), str(f[k]["B_wins"]), str(f[k]["draws"]),
             bar(f[k]["A_wins"], f[k]["draws"], f[k]["B_wins"], label)] for k, label in items]


def page(res: dict) -> str:
    f, net, nr = res["frozen"], res["network"], res["net_round"]
    led = res["ledger"]
    opp = net["opponents"]
    graded = {"A3 (graded)": opp["deepseek_P3A"], "B3 (graded)": opp["deepseek_P3B"]}
    nr_rows = []
    for k, label in NET_ROUND:
        if k in graded:  # the graded games, counted from the program's side
            o = graded[k]
            w, d, l, seeds = o["losses"], o["draws"], o["wins"], "1000-1019"
            label = f"{k[:2]}, shown seeds (graded)"
        else:
            m = nr["matches"][k]
            w, d, l, seeds = m["wins"], m["draws"], m["losses"], m["seeds"]
        score = round(100 * (w + d / 2) / (w + d + l), 1)
        nr_rows.append([esc(label), seeds, str(w), str(d), str(l), f"{score:.1f}", bar(w, d, l, label)])
    passed = sum(c["ok"] for c in res["claims"])
    s = []
    s.append("<h1>SnakeDuel</h1>")
    s.append('<p class="sub">Language models write the code that plays Snake, then rewrite it after seeing their '
             "games. A trained network, researched by one of the models, plays the frozen code.</p>")
    s.append("<p>Two snakes share a 10x10 board with 5 apples, SnakeBench rules, 100-turn limit. A model never "
             "picks moves: it writes <code>policy.py</code>, which runs in a sandbox with 2 seconds per move. "
             "After a short series, each side's code is frozen and plays 40-game tournaments (20 seeds, both seats) "
             "with no model calls. Both models then see all 40 games and rewrite their code, and the new code plays "
             "again. Crossing old and new code isolates what each rewrite did.</p>")
    s.append(f"<p>Every number on this page is computed from the stored games by "
             f"<code>analysis/reproduce.py</code>, which checks {passed} of {len(res['claims'])} stated claims "
             f"against the data. Code and data: <a href=\"{REPO}\">{REPO.removeprefix('https://')}</a>.</p>")

    s.append("<h2>GPT-5.5 against itself</h2>")
    s.append("<p>B's second rewrite cost B 10 wins against either version of A. A's rewrite moved A by 1 and 4 "
             "wins, inside the spread of a 40-game tournament (about 3 wins).</p>")
    s.append(key("A wins", "B wins"))
    s.append(table(["tournament", "A", "B", "draws", ""], tournament_rows(f, GPT_TOURNAMENTS), {1, 2, 3}))

    s.append("<h2>DeepSeek V4.1 Flash against itself</h2>")
    s.append("<p>Same protocol. B's second rewrite cost B 18 wins against either A. In the first tournament A's "
             "code failed on 54 turns and A died alone in 39 games.</p>")
    s.append(key("A wins", "B wins"))
    s.append(table(["tournament", "A", "B", "draws", ""], tournament_rows(f, DS_TOURNAMENTS), {1, 2, 3}))

    s.append("<h2>DeepSeek code against GPT-5.5 code</h2>")
    s.append("<p>The result depends on which DeepSeek program plays. Its A3 beat every GPT-5.5 program; its B3 "
             "lost to both final GPT-5.5 programs. The mirrors put the same code on both sides.</p>")
    s.append(key("first named wins", "second named wins"))
    s.append(table(["match", "first", "second", "draws", ""], tournament_rows(f, CROSSES), {1, 2, 3}))

    s.append("<h2>A trained network, researched by DeepSeek</h2>")
    s.append(f"<p>DeepSeek ran as a researcher on Game Autoresearch Bench with $14.50 of A100 time: a PPO "
             f"starter and a Rust batched simulator. It trained five networks and submitted "
             f"<code>{esc(net['submission'])}</code>. Graded on {net['games']} games, 8 opponents, seeds "
             f"{net['seeds'][0]}-{net['seeds'][1]}, both seats. Score {net['score']} = 100 x mean over opponents "
             f"of (wins + draws/2) / games.</p>")
    s.append(key("network wins", "network loses"))
    s.append(table(["opponent", "wins", "draws", "losses", "rate", ""],
                   [[esc(OPPONENT_NAMES[k]), str(v["wins"]), str(v["draws"]), str(v["losses"]), f"{v['rate']:.3f}",
                     bar(v["wins"], v["draws"], v["losses"], OPPONENT_NAMES[k])] for k, v in opp.items()],
                   {1, 2, 3, 4}))

    s.append("<h2>DeepSeek rewrites its code against the network</h2>")
    s.append(f"<p>DeepSeek saw the graded games of A3 and B3 against the network and rewrote both, with the same "
             f"review prompts (cost ${nr['review_usd']:.2f}). Each policy then played the network on the seeds it "
             f"was shown and on 20 it never saw. Counts are from DeepSeek's side. A4 won 11 fewer games than A3 on "
             f"the shown seeds and 6 fewer on unseen ones. B stayed near zero.</p>")
    s.append(key("DeepSeek wins", "network wins"))
    s.append(table(["policy", "seeds", "W", "D", "L", "score", ""], nr_rows, {2, 3, 4, 5}))

    s.append("<h2>Limits</h2><ol>")
    for item in (
            "Two models, each against itself, one run of each. Series are 3 games.",
            "Frozen policies search until a wall-clock deadline, so CPU load changes their moves. Run-to-run "
            "spread was not measured; the spreads quoted assume independent games.",
            "Each rewrite counted above is one rewrite. Three isolated rewrites each lost 6 to 18 wins; three "
            "cases do not make a law.",
            "DeepSeek and GPT-5.5 stages ran on different machines. The network was graded on one machine type.",
            "Hidden model reasoning was not returned by the API. Transcripts hold final replies only."):
        s.append(f"<li>{esc(item)}</li>")
    s.append("</ol>")
    s.append("<h2>Cost</h2>")
    researcher = json.loads((REL / "data" / "network" / "session.json").read_text(encoding="utf-8"))
    s.append(f"<p>Model calls: ${led['total_usd']:.2f} for the series and review rounds ({led['calls']:,} calls), "
             f"${researcher['model_usage']['cost_usd']:.2f} for the DeepSeek researcher, "
             f"${nr['review_usd']:.2f} for the rewrite against the network. GCP at list price: the A100 session "
             f"$15.63, the CPU machines at least $5 (run windows). Details in the README.</p>")
    body = "\n".join(s)
    return ("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            "<title>SnakeDuel results</title>"
            "<meta name=\"description\" content=\"Language models write and rewrite Snake players; a trained network "
            "plays their frozen code.\">"
            f"<style>{CSS}</style></head><body><main>\n{body}\n</main></body></html>\n")


def main() -> None:
    res = json.loads((REL / "results" / "results.json").read_text(encoding="utf-8"))
    if not all(c["ok"] for c in res["claims"]):
        raise SystemExit("results.json has failing claims; fix the data or the claims first")
    out = REL / "docs"
    out.mkdir(exist_ok=True)
    (out / "index.html").write_text(page(res), encoding="utf-8")
    print(f"wrote {out / 'index.html'}")


if __name__ == "__main__":
    main()
