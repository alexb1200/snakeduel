"""One FINDINGS.md row per tournament from its games.jsonl: wins, draws, stalls, apples, solo deaths, head-ons.

A stall is a game that reached max_rounds with 6 or fewer apples in total. A solo death is a death by
self, body or wall. Usage: tournament_table.py LABEL=PATH/games.jsonl ...
"""
import json
import sys
from pathlib import Path


def row(label: str, path: Path) -> str:
    games = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    n = len(games)
    wins = {p: sum(g["winner"] == p for g in games) for p in ("A", "B")}
    draws = sum(g["winner"] is None for g in games)
    stalls = sum(g["end_reason"] == "max_rounds" and sum(g["scores"].values()) <= 6 for g in games)
    apples = {p: sum(g["scores"][p] for g in games) / n for p in ("A", "B")}
    solo = {p: sum(g["deaths"][p] in ("self", "body", "wall") for g in games) for p in ("A", "B")}
    head_on = sum(g["deaths"]["A"] == "head_on" for g in games)
    failed = sum(sum(g["failed_turns"].values()) for g in games)
    return (f"| {label} | {n} | {wins['A']} | {wins['B']} | {draws} | {stalls} | {apples['A']:.1f} | {apples['B']:.1f} "
            f"| {solo['A']} | {solo['B']} | {head_on} | {failed} |")


if __name__ == "__main__":
    print("| run | games | A wins | B wins | draws | stalls | A apples | B apples | A solo deaths | B solo deaths | head-on | failed turns |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arg in sys.argv[1:]:
        label, path = arg.split("=", 1)
        print(row(label, Path(path)))
