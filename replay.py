"""FIFO replay with four lanes shared between simultaneous requests."""
from heapq import heappop, heappush
from bisect import bisect_right

import numpy as np


def arrivals(n, spacing, pattern):
    if pattern == "steady":
        return np.arange(n) * spacing
    if pattern == "bursty":
        # Preserve mean offered load over blocks of 16 requests.
        return np.repeat(np.arange((n + 15) // 16) * 16 * spacing, 16)[:n]
    raise ValueError(pattern)


def replay(times, costs, policy, age_limit):
    """Costs map lane count to service ticks for each request, in arrival order."""
    if policy not in ("serial", "parallel", "depth", "age"):
        raise ValueError(policy)
    running = []
    free = 4
    now = 0
    rows = []
    for i, arrival in enumerate(times):
        now = max(now, arrival)
        while True:
            while running and running[0][0] <= now:
                _, lanes = heappop(running)
                free += lanes
            if free:
                break
            now = running[0][0]

        depth = bisect_right(times, now) - i
        wait = now - arrival
        if policy == "serial":
            lanes = 4
        elif policy == "parallel":
            lanes = 1
        else:
            # Under load, reserve lanes for other queries. If the oldest
            # request has waited too long, give it all four available lanes.
            urgent = policy == "age" and wait >= age_limit
            lanes = 4 if free == 4 and (depth < 4 or urgent) else 1
        finish = now + costs[lanes][i]
        free -= lanes
        heappush(running, (finish, lanes))
        rows.append((i, arrival, now, finish, lanes, depth, finish - arrival))
    return np.array(rows)
