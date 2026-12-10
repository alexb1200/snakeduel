import random
from collections import deque
import math

DIRECTIONS = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}


def neighbors(pos, width, height):
    x, y = pos
    for move, (dx, dy) in DIRECTIONS.items():
        nx, ny = x + dx, y + dy
        if 0 <= nx < width and 0 <= ny < height:
            yield move, (nx, ny)


def flood_area(start, obstacles, width, height, limit=None):
    queue = deque([start])
    seen = {tuple(start)}
    count = 0
    while queue:
        current = queue.popleft()
        if limit is not None and count >= limit:
            break
        count += 1
        for _, nxt in neighbors(current, width, height):
            t_nxt = tuple(nxt)
            if t_nxt in seen or t_nxt in obstacles:
                continue
            seen.add(t_nxt)
            queue.append(nxt)
    return count


def bfs_shortest(start, targets, obstacles, width, height, limit=None):
    if not targets:
        return None
    queue = deque([(start, 0)])
    seen = {tuple(start)}
    target_set = {tuple(t) for t in targets}
    while queue:
        current, dist = queue.popleft()
        if tuple(current) in target_set:
            return dist
        if limit is not None and dist >= limit:
            continue
        for _, nxt in neighbors(current, width, height):
            t_nxt = tuple(nxt)
            if t_nxt in seen or t_nxt in obstacles:
                continue
            seen.add(t_nxt)
            queue.append((nxt, dist + 1))
    return None


def simulate_random_play(
    head,
    body,
    opp_head,
    opp_body,
    apples,
    width,
    height,
    max_depth=8,
    rng=random,
):
    apples = set(apples)
    my_body = deque(body)
    opp_body = deque(opp_body)
    my_head = tuple(head)
    opp_h = tuple(opp_head)
    my_score = 0
    opp_score = 0
    for _ in range(max_depth):
        my_options = []
        for move_name, nxt in neighbors(my_head, width, height):
            if nxt in set(my_body) or nxt in set(opp_body):
                continue
            my_options.append(nxt)
        opp_options = []
        for _, nxt in neighbors(opp_h, width, height):
            if nxt in set(my_body) or nxt in set(opp_body):
                continue
            opp_options.append(nxt)

        if not my_options or not opp_options:
            break

        my_head = rng.choice(my_options)
        opp_h = rng.choice(opp_options)

        # detect collision
        if my_head == opp_h:
            break

        my_body.appendleft(my_head)
        opp_body.appendleft(opp_h)

        ate_my = my_head in apples
        ate_opp = opp_h in apples
        if ate_my:
            apples.remove(my_head)
            my_score += 1
        else:
            my_body.pop()
        if ate_opp:
            if opp_h in apples:
                apples.remove(opp_h)
            opp_score += 1
        else:
            if opp_body:
                opp_body.pop()

    return my_score - opp_score


def evaluate_move(
    move_pos,
    my_head,
    my_body,
    opp_head,
    opp_body,
    apples,
    width,
    height,
    score_gap,
    simulate_rounds=12,
):
    apples = set(apples)
    obstacles = set(my_body + opp_body)
    obstacles.add(my_head)
    obstacles.add(move_pos)

    my_area = flood_area(move_pos, obstacles, width, height, limit=400)

    # opponent area estimate assumes they stay around head
    opp_obstacles = set(my_body + opp_body)
    opp_neighbors = set()
    for _, nxt in neighbors(opp_head, width, height):
        opp_neighbors.add(nxt)
    opp_area = flood_area(opp_head, opp_obstacles, width, height, limit=400)

    area_control = my_area - opp_area

    dist = bfs_shortest(move_pos, apples, obstacles, width, height, limit=width * height)
    if dist is None:
        apple_score = -1.5
    else:
        apple_score = 10 / (dist + 1) + (3.0 if dist <= 2 else 0)

    opponent_penalty = 0
    if move_pos == opp_head:
        opponent_penalty -= 4
    elif move_pos in opp_neighbors:
        opponent_penalty -= 1.5

    mc_score = 0
    for _ in range(simulate_rounds):
        mc_score += simulate_random_play(
            move_pos,
            [move_pos] + my_body,
            opp_head,
            opp_body,
            apples,
            width,
            height,
            max_depth=6,
        )
    if simulate_rounds:
        mc_score /= simulate_rounds

    engagement_bonus = 0
    if score_gap > 0:
        engagement_bonus += min(3, max(0, 3 - dist)) if dist is not None else 0
    else:
        engagement_bonus += 1.5 * area_control / 20

    total = (
        apple_score * 1.6
        + 0.8 * area_control
        + 0.9 * my_area
        + mc_score * 1.2
        + engagement_bonus
        + opponent_penalty
    )
    return total


def move(state, ctx):
    you = state["you"]
    opponent = state["opponent"]
    width = state["width"]
    height = state["height"]
    apples = [tuple(a) for a in state["apples"]]
    head = tuple(you["body"][0])
    own_body = [tuple(p) for p in you["body"]]
    opp_body = [tuple(p) for p in opponent["body"]]
    opp_head = tuple(opp_body[0])
    score_gap = opponent["score"] - you["score"]

    will_grow = head in apples
    occupied = set(own_body + opp_body)
    if not will_grow and own_body:
        occupied.discard(own_body[-1])

    valid_moves = []
    for move_name, nxt in neighbors(head, width, height):
        if nxt in occupied:
            continue
        valid_moves.append((move_name, nxt))

    if not valid_moves:
        return random.choice(list(DIRECTIONS.keys()))

    best_score = -math.inf
    best_moves = []
    for move_name, nxt in valid_moves:
        score = evaluate_move(
            nxt,
            head,
            own_body,
            opp_head,
            opp_body,
            apples,
            width,
            height,
            score_gap,
            simulate_rounds=6,
        )
        if score > best_score:
            best_score = score
            best_moves = [move_name]
        elif score == best_score:
            best_moves.append(move_name)

    return random.choice(best_moves) if best_moves else random.choice(valid_moves)[0]
