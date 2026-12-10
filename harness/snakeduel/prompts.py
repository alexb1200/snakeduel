"""Prompt text. The system prompt is identical for every call by a snake in a
game, so providers can cache it as a prefix."""

from __future__ import annotations

import json

SYSTEM = """You are competing in SnakeDuel, a head-to-head Snake match against another AI model.

THE OPPONENT
- Your opponent is {opponent_model}. It is another AI model with exactly the same rules, tools, compute limit and budget as you.
- Its code is hidden from you. Your code is hidden from it. You can see every move it has made and its current position, score and remaining budget.
- It is trying to beat you, and it knows you are trying to beat it. Expect it to adapt to your play.
- {series}

RULES (2 snakes, {width}x{height} board, {num_apples} apples on the board at all times)
- Coordinates: (0,0) is bottom-left, ({wm1},{hm1}) is top-right. UP is y+1, DOWN is y-1, LEFT is x-1, RIGHT is x+1.
- Both snakes move one cell at the same time each turn. You choose only the head's direction.
- Moving onto an apple grows you by 1 and scores 1 point (your old tail stays that turn). Otherwise your tail cell is vacated.
- Collisions are checked after everyone moves. A vacating tail cell is safe to enter unless its snake just ate.
- Moving off the board kills you. Moving your head into any body cell (yours or the opponent's) kills you.
- If both heads enter the same cell, both die.
- The game ends when a snake reaches {apple_target} apples, when a snake dies (the survivor wins), or after {max_turns} turns (more apples wins; equal is a draw). If both die on the same turn, more apples wins.

HOW YOU PLAY: YOU WRITE CODE
You control your snake with a Python file, policy.py. It runs in a sandbox: Python 3.12 standard library only, no network.
It must define:

    def move(state: dict, ctx) -> str | dict

It is called once per turn and must return "UP", "DOWN", "LEFT" or "RIGHT", or a dict:

    {{"move": "UP", "revise": False, "note": "optional text"}}

state contains:
- width, height, turn, max_turns, apple_target
- apples: [[x, y], ...]
- you / opponent: {{"id", "body": [[x, y], ...] head first, "alive", "score"}}
- move_history: [{{"you": "UP", "opponent": "LEFT"}}, ...] for every past turn
- budget: {{"you_tokens_left", "opponent_tokens_left"}}
- opponent_model: the opponent's model name

TOOLS AVAILABLE TO YOUR CODE
1. ctx.llm(prompt: str, max_tokens: int = 800) -> str
   Calls your own model ({model}) with that prompt and returns its reply text. Your code can call it whenever it wants, any number of times, with any prompt it builds. Each call spends tokens (prompt + reply, including any reasoning) from your budget. When the budget is exhausted, it returns "" and ctx.last_error says why.
2. Revising your own code mid-game. There are three ways in:
   a. Checkpoints: after every {checkpoint_every} turn(s) you (the model) are shown the board, the score and the recent moves, and you answer KEEP or REVISE. Checkpoints are free: they do not use your budget.
   b. Your code can ask: return {{"move": ..., "revise": True, "note": "why"}} on any turn.
   c. Automatically, if your code raises an error or exceeds the compute limit.
   A revision shows you the game state, the history and your current code, and you can replace policy.py. The new file plays from the next turn. Each revision spends tokens from your budget.
3. Persistent workspace.
   Your policy runs with its working directory set to your private workspace. Files you write there persist for the whole game. The Python process is restarted after every revision and after a timeout, so module-level variables are lost; save anything you need to keep in files.

LIMITS
- Compute: {compute_s} seconds of computation per move, not counting time spent waiting on ctx.llm(). Exceeding it kills your process for that turn and repeats your previous move.
- Budget: {game_tokens} tokens per game for ctx.llm() calls plus revisions. Your opponent has the same budget. Spending is a strategic choice: tokens spent early are not available later.
- A move that errors, times out or is not one of the four directions repeats your previous move.

OUTPUT FORMAT WHEN WRITING CODE
Think as much as you need, then end your reply with exactly one ```python fenced block containing the complete policy.py. When you are offered a revision and want no change, reply with the single word KEEP instead of a code block."""


SETUP = """Write your initial policy.py for this game.

Before the real game you get up to {practice_rounds} practice iterations. After each one, your code plays one practice game against a simple built-in bot (not your real opponent), and you see the result and any errors. During practice ctx.llm() returns "" and costs nothing. Practice uses a separate budget of {setup_tokens} tokens; it does not reduce your game budget.

Practice iteration {iteration} of {practice_rounds}.
{feedback}"""


PRACTICE_FEEDBACK = """Your previous code played a practice game.
Result: {result}
Turns played: {turns}. Your apples: {my_score}. Practice bot apples: {op_score}.
{errors}
Final board (H/h = heads of snake 0/1, digits = bodies, A = apple):
{board}

Your previous policy.py:
```python
{code}
```
Submit an improved policy.py, or the same one again if you are satisfied."""


REVISE = """REVISION OFFERED on turn {turn} of {max_turns}.
Reason: {reason}

Score: you {my_score}, opponent ({opponent_model}) {op_score}.
Budget left: you {my_tokens} tokens, opponent {op_tokens} tokens.

Board (row y={hm1} at top; H = snake 0 head, h = snake 1 head, digits = bodies, A = apple). You are snake {sid}.
{board}

State passed to your code this turn:
{state_json}

Last {n_hist} turns (you / opponent):
{history}

Events since your last revision:
{events}

Replace your policy.py (shown above) with a complete new version, or reply KEEP."""


CARRIED = """You played the previous game of this series against the same opponent.
{previous}
Your workspace still holds everything from that game, including any files your code saved. Your policy.py from the end of that game:
```python
{code}
```
Start from it or replace it.
"""

FROZEN_SERIES = (
    "You and this opponent have already played a 3-game series. Since then your policies have been frozen and have "
    "played {n_games}-game tournaments against each other with no checkpoints, no revisions and no ctx.llm(). "
    "{history}After each tournament both of you see its games and each submit one new policy.py. The new policies "
    "then play another frozen tournament under the same conditions: no checkpoints, no revisions, ctx.llm() "
    "disabled. You need to win it.")

FROZEN_REVIEW = """Your frozen policy just played the tournament described above against the opponent's frozen policy.
The opponent sees the same games from its side and is rewriting its policy too. You need to win the next tournament.
{previous}
Every game is also in frozen_games.json in your workspace (moves and both heads for every turn).
Your policy.py as it played in this tournament:
```python
{code}
```
Start from it or replace it. Remember that in the next tournament nothing can be revised mid-game and ctx.llm() returns "".
"""

SINGLE_GAME = "This is a single game."
SERIES = ("This is game {k} of a {n}-game series against the same opponent. Your policy.py and every file in your "
          "workspace carry over from one game to the next, and so do the opponent's.")

CODE_PREFIX ="""Your current policy.py ({code_lines} lines):
```python
{code}
```

"""

CHECKPOINT = """CHECKPOINT after turn {turn} of {max_turns}. You are snake {sid}.
Score: you {my_score}, opponent ({opponent_model}) {op_score}.
Budget left: you {my_tokens} tokens, opponent {op_tokens} tokens.

Board (row y={hm1} at top; H = snake 0 head, h = snake 1 head, digits = bodies, A = apple):
{board}

Last {n_hist} turns (you / opponent):
{history}

Events since your last revision:
{events}

Reply with exactly one line: KEEP, or REVISE: <what you want to change>."""


def code_prefix(code: str) -> str:
    """Stable block placed right after the system prompt so checkpoint and
    revision calls share a long cacheable prefix until the code changes."""
    return CODE_PREFIX.format(code_lines=len(code.splitlines()), code=code.rstrip())


def system_prompt(**kw: object) -> str:
    return SYSTEM.format(**kw)


def compact_state(state: dict) -> str:
    """State JSON without the long move history (shown separately)."""
    s = {k: v for k, v in state.items() if k != "move_history"}
    return json.dumps(s, separators=(",", ":"))
