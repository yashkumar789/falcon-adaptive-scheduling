"""Delayed-synchronization graph traversal with a bounded result heap."""
from collections import deque
from dataclasses import dataclass
from heapq import heappop, heappush, heapreplace
from math import ceil

import numpy as np


@dataclass(frozen=True)
class Config:
    groups: int
    width: int
    beam: int
    adaptive: bool = False


@dataclass
class Result:
    ids: list
    visits: int
    ticks: int
    trace: list


def search(graph, distances, start, config, lanes=1, k=10):
    """Read from a precomputed distance table only when a group retires."""
    if min(config.groups, config.width, lanes, k) < 1 or config.beam < k:
        raise ValueError("positive dimensions and beam >= k required")

    frontier = [(distances[start], start)]
    best = [(-distances[start], -start)]
    seen = {start}
    pending = deque()
    trace = []
    limit = config.groups
    now = ready = 0

    def eligible():
        return frontier and (len(best) < config.beam or frontier[0][0] <= -best[0][0])

    while pending or eligible():
        while len(pending) < limit and eligible():
            fresh = []
            for _ in range(config.width):
                if not eligible():
                    break
                _, node = heappop(frontier)
                for neighbor in graph[node]:
                    if neighbor not in seen:
                        seen.add(neighbor)
                        fresh.append(neighbor)

            # One issue port per query. Feedback arrives eight ticks after service.
            ready = max(ready, now) + 1 + ceil(len(fresh) / lanes)
            pending.append((ready + 8, fresh, limit))

        now, fresh, issued_limit = pending.popleft()
        accepted = 0
        for node in fresh:
            d = distances[node]
            if len(best) < config.beam:
                heappush(best, (-d, -node))
            elif (d, node) < (-best[0][0], -best[0][1]):
                heapreplace(best, (-d, -node))
            else:
                continue
            heappush(frontier, (d, node))
            accepted += 1

        if config.adaptive:
            # Count candidates that entered the retained beam on this completion.
            if accepted == 0:
                limit = max(1, limit - 1)
            elif accepted * 4 >= len(fresh):
                limit = min(config.groups, limit + 1)
        trace.append((now, len(fresh), accepted, issued_limit, limit))

    ranked = sorted((-d, -node) for d, node in best)
    return Result([node for _, node in ranked[:k]], len(seen), now, trace)


def squared_distances(left, right):
    return ((left * left).sum(1)[:, None] + (right * right).sum(1)
            - 2 * left @ right.T)


def build_index(base, degree=12):
    """Single-layer directed kNN graph with a fixed central entry point."""
    matrix = squared_distances(base, base)
    np.fill_diagonal(matrix, np.inf)
    graph = np.argsort(matrix, kind="stable")[:, :degree].tolist()
    # Four deterministic long-range edges in the shuffled index.
    for i, neighbors in enumerate(graph):
        for offset in (1, 37, 173, 557):
            target = (i + offset) % len(base)
            if target != i and target not in neighbors:
                neighbors.append(target)
    center = int(np.argmin(((base - base.mean(0)) ** 2).sum(1)))
    return graph, center

