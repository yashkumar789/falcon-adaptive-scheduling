# Scheduling graph search under changing load

When does it pay to stop issuing speculative work in graph search?
This repository models two decisions at different time scales. Within a query,
a controller changes how many groups of candidates can be in flight. Between
queries, a FIFO dispatcher decides whether to devote four lanes to one request
or let four requests share the machine.

The starting point is [Jiang, Hu, Hoefler and Alonso, PVLDB 2025](https://www.vldb.org/pvldb/vol18/p3797-jiang.pdf),
especially Algorithm 2 and Figure 7. This is an independent Python model.
The [authors' implementation](https://github.com/fpgasystems/Falcon-accelerate-graph-vector-search)
uses FPGA hardware. All timing here comes from a small discrete-event model.

## Run

From the repository root, with Python 3.11 and a virtual environment active:

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py
python benchmark.py --seed 7 --out scratch/seed7
```

The default run replaces the files in [results](results). The bundled example
used Python 3.11.9, NumPy 2.4.6, scikit-learn 1.9.1 and Matplotlib 3.11.2.
The digits dataset ships with scikit-learn. No download or accelerator is needed
after installation.

![Search work and tail latency for the default split](results/benchmark.png)

## Does feedback save work?

On seed 42 the controller saved **7.0% of distance calculations** on average.
It also lost 0.45 percentage points of recall and increased p95 latency by
about five ticks. Fewer calculations did not make the slowest queries faster.

| Policy | Recall@10 | Mean distances | p95 ticks |
|---|---:|---:|---:|
| Fixed | 97.975% | 235.96 | 123.05 |
| Feedback | 97.525% | 219.37 | 128.00 |

Both configurations won their validation sweep with a four-group limit,
two candidates per group and a beam of ten. On 392 of the 400 test queries
the two policies returned the same number of true neighbours. On that
subset, mean work fell from 236.36 to 220.16 distances. This is a descriptive
paired comparison. Excluding the other eight would hide the recall loss.

[traversal.py](traversal.py) issues groups from a nearest-first heap. A group
reserves unseen neighbours at issue time. Only when it retires do their
distances affect the search. Groups retire in order. Each costs one issue tick
plus the number of fresh vectors divided by the lane count, rounded up.
Feedback arrives eight ticks later. The next group can start during that delay.

The feedback policy counts insertions into the retained beam per completed
group. Zero insertions reduce the limit by one. An acceptance fraction of at
least one quarter raises it by one, up to the initial cap. Outstanding groups
always drain. [The first query trace](results/first_query.csv) records both
the limit at issue and the new limit at retirement.

A second split (seed 7) reduced mean work from 177.17 to 173.90 distances,
a smaller 1.85% saving. Its p95 rose from 115.10 to 125.05 ticks. The size
of the work saving depends on the graph and queries.

## Does prioritising old requests help?

[replay.py](replay.py) reuses the fixed traversal for every request, so all
four policies have identical search quality. The two workloads replay the same
400 requests in the same order. Steady arrivals are 90 ticks apart. Bursts
deliver 16 requests every 1,440 ticks.

| Dispatch policy | Steady p95 | Bursty p95 | Steady / bursty queries per 1,000 ticks |
|---|---:|---:|---:|
| Serial, all lanes per query | 3433.60 | 4330.50 | 10.12 / 10.13 |
| Parallel, one lane per query | 337.05 | 1141.05 | 11.06 / 11.20 |
| Queue depth | 339.15 | 1141.05 | 11.06 / 11.20 |
| Queue depth plus age | 3433.60 | 1141.05 | 10.12 / 11.20 |

The depth rule gives a query all four lanes only when all are free and
fewer than four requests are waiting, including the head. The age rule also
allows all four lanes when the head has waited 98 ticks. Under steady load,
that override can keep allocating every lane to one request as the queue
grows. Under bursts the one-lane policy already keeps the lanes busy.
The age rule failed to improve either workload. A follow-up would cap the
number of consecutive four-lane grants and sweep the arrival rate.

## Reproducing the comparison

- Shuffle scikit-learn's 1,797 digits with NumPy's default RNG. Use 1,200
  vectors for the index, 197 for validation and 400 for testing. Labels are unused.
- Build a directed graph with 12 nearest neighbours per vector and shortcuts
  at shuffled offsets 1, 37, 173 and 557 modulo index size. The initial local-only
  graph missed the validation recall target. The shortcuts connect clusters.
  The entry point is the vector closest to the index mean.
- Use exact squared Euclidean top-ten neighbours as ground truth. Precomputed
  distances stand in for a distance unit. Work counts distinct vectors,
  including the entry point. It excludes index construction.
- [Validation](results/validation.csv) sweeps group caps 1, 2, 4 and 6,
  widths 1 and 2, and beam sizes 10, 20 and 40. Feedback skips cap 1.
  Choose the lowest p95 above or at 95% recall, breaking ties by mean work.
  The threshold is shared. Test recall is free to differ.
- The arrival interval targets 75% utilisation using validation mean one-lane
  service time. The age threshold uses median four-lane service time.
  Throughput includes queue drain. Response time includes waiting and service.
- Inspect [per-query work](results/queries.csv) and [request events](results/requests.csv)
  to audit the summaries in [search.csv](results/search.csv) and [queue.csv](results/queue.csv).
  Query IDs index the shuffled test split, starting at zero.

The graph is single-layer and small. There is no model of DRAM contention,
clock frequency, finite memory ports or FPGA resource usage. These results
describe this workload and timing model only. A hardware comparison would
need calibrated costs and a larger index such as those in the paper.
