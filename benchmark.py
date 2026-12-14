"""Run both experiments from a single reproducible split."""
import argparse
import csv
from pathlib import Path
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits

from replay import arrivals, replay
from traversal import Config, build_index, search, squared_distances


def save(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def evaluate(index, distances, truth, cfg, lanes):
    results = [search(index[0], row, index[1], cfg, lanes) for row in distances]
    hits = [len(set(r.ids).intersection(target)) for r, target in zip(results, truth)]
    work = [r.visits for r in results]
    ticks = [r.ticks for r in results]
    return np.mean(hits) / 10, np.mean(work), np.percentile(ticks, 95), results


def run(seed, out):
    out.mkdir(parents=True, exist_ok=True)
    vectors = load_digits().data
    order = np.random.default_rng(seed).permutation(len(vectors))
    base = vectors[order[:1200]]
    index = build_index(base)
    queries = vectors[order[1200:]]
    distances = squared_distances(queries, base)
    truth = np.argsort(distances, kind="stable")[:, :10]
    split = 197
    validation = []
    selected = {}
    for adaptive in (False, True):
        trials = []
        for groups, width, beam in product((1, 2, 4, 6), (1, 2), (10, 20, 40)):
            if adaptive and groups == 1:
                continue
            cfg = Config(groups, width, beam, adaptive)
            recall, work, p95, _ = evaluate(index, distances[:split], truth[:split], cfg, 4)
            validation.append((adaptive, groups, width, beam, recall, work, p95))
            trials.append((cfg, recall, work, p95))
        # Apply one quality floor to both policies before comparing latency.
        feasible = [t for t in trials if t[1] >= 0.95]
        if not feasible:
            raise ValueError("No setting reached 95% validation recall")
        selected["feedback" if adaptive else "fixed"] = min(feasible, key=lambda t: (t[3], t[2]))[0]
    save(out / "validation.csv", "adaptive groups width beam recall distances p95_ticks", validation)

    test = distances[split:]
    summary = []
    query_rows = []
    trace = []
    for name, cfg in selected.items():
        recall, work, p95, runs = evaluate(index, test, truth[split:], cfg, 4)
        summary.append((name, cfg.groups, cfg.width, cfg.beam, recall, work, p95))
        print(name, cfg, recall, work, p95)
        for i, result in enumerate(runs):
            hits = len(set(result.ids).intersection(truth[split + i]))
            query_rows.append((name, i, hits, result.visits, result.ticks))
            if i == 0:
                trace.extend((name, *row) for row in result.trace)
    save(out / "search.csv", "policy groups width beam recall distances p95_ticks", summary)
    save(out / "queries.csv", "policy query hits_at_10 distances ticks", query_rows)
    save(out / "first_query.csv", "policy tick fresh accepted issued_limit next_limit", trace)

    # Keep traversal identical across scheduling policies to isolate queue effects.
    costs = {}
    cfg = selected["fixed"]
    for lanes in (1, 4):
        costs[lanes] = np.array([search(index[0], row, index[1], cfg, lanes).ticks
                                 for row in distances])
    spacing = int(np.ceil(costs[1][:split].mean() / (4 * 0.75)))
    age_limit = int(np.median(costs[4][:split]))
    costs = {lanes: values[split:] for lanes, values in costs.items()}
    queue = []
    detail = []
    for pattern in ("steady", "bursty"):
        times = arrivals(len(test), spacing, pattern)
        for policy in ("serial", "parallel", "depth", "age"):
            events = replay(times, costs, policy, age_limit)
            rate = len(test) * 1000 / events[:, 3].max()
            latency = np.percentile(events[:, -1], 95)
            queue.append((pattern, policy, spacing, age_limit, latency, round(rate, 4)))
            detail.extend((pattern, policy, *row) for row in events)
            print(pattern, policy, latency, round(rate, 4))
    save(out / "queue.csv", "pattern policy spacing age_limit p95_ticks queries_per_1000_ticks", queue)
    save(out / "requests.csv", "pattern policy query arrival start end lanes depth latency", detail)
    plot(out, query_rows, queue)


def plot(out, rows, queue):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for name, color in zip(("fixed", "feedback"), ("#244e76", "#b7471c")):
        work = sorted(r[3] for r in rows if r[0] == name)
        axes[0].step(work, np.arange(1, len(work)+1) / len(work), label=name, color=color)
    axes[0].set(xlabel="Distances evaluated per query", ylabel="Fraction of queries",
                title="Search work (cumulative)")
    for i, pattern in enumerate(("steady", "bursty")):
        values = [r[4] for r in queue if r[0] == pattern]
        axes[1].bar(np.arange(4) + (i - .5) * .38, values, .38, label=pattern,
                    color=("#244e76", "#b7471c")[i])
    axes[1].set_xticks(range(4), ["serial", "parallel", "depth", "age"])
    axes[1].set(title="95th-percentile response time", ylabel="Simulated ticks")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.savefig(out / "benchmark.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(args.seed, args.out)
