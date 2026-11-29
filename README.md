# Predictive Cache & Memory Access Simulator

A Python simulator that predicts which web page will be requested next and
shows how much that prediction improves a cache. It processes request streams
through a custom hash map and max heap, compares several prediction policies,
understands full URLs including domain names, and runs a size-limited cache
(LRU, LFU and a predictive cache that prefetches).

Everything central is implemented from scratch: the hash map (FNV-1a hashing,
separate chaining, automatic resizing), the max heap, and the cache data
structures.

## Features

- **Custom hash map and max heap** that rank pages by access frequency, then recency.
- **Three prediction policies**
  - *frequency/recency*: predict the heap root (most frequent, then most recent page)
  - *transition*: predict the most frequent successor of the previous page
  - *hierarchical*: domain-aware, blends page-to-page, domain-to-domain and global popularity into one probability per candidate page, and returns the top *k* guesses
- **Domain-aware URLs**: `HTTPS://www.GitHub.com:443/a/b/?x=1#top` and `github.com/a/b` are recognised as the same page.
- **A real cache**: LRU, LFU, a predictive cache that prefetches the pages it expects next, and Belady's offline optimum (OPT) as a reference line.
- **Evaluation**: top-1 and top-k accuracy, mean reciprocal rank, domain accuracy, learning curves, prefetch precision.
- **Workloads**: random, looping, Zipfian, multi-domain browsing sessions, cross-domain loops, and a real access-log dataset.
- **CSV output and charts** written by one command.

## How a simulation works

```text
warm up with the first valid request
for each later request:
    1. predict the next page from past requests only
    2. reveal the real request and score the prediction
    3. learn from the request (frequency, recency, transitions)
```

A prediction is always made *before* its request is seen, so no policy can use
the answer it is being scored on. A stream of N valid requests therefore gives
N-1 scored predictions.

For the cache experiments the same loop runs with a cache: serve the request
(hit or miss), learn from it, then ask the predictor for the pages likely to
come next and prefetch them.

```mermaid
flowchart LR
    W["workloads<br/>synthetic traffic or access logs"] --> P["url_parser<br/>canonical domain + path key"]
    P --> E["cache_simulator<br/>experiments"]
    E --> H["domain_predictor<br/>hierarchical predictor"]
    H --> D["CustomHashMap + MaxHeap"]
    E --> C["cache_policies<br/>LRU / LFU / Predictive / OPT"]
    E --> M["metrics<br/>accuracy, top-k, hit ratio"]
    M --> O["CSV files and charts"]
```

## Data structures and algorithms

**Hash map** (`cache_map.py`). Separate chaining with 32-bit FNV-1a hashing.
It starts with 1024 buckets and doubles and re-hashes everything when the load
factor passes 0.75, so chains stay short and a lookup costs about one
comparison. `removable_map.py` adds `remove()`, which the cache needs for eviction.

**Max heap** (`priority_heap.py`). Array-based. Pages are ranked by higher
frequency, then newer last access, then lexicographically smaller URL, so runs
are deterministic. Every node remembers its `heap_index`, so after the hash map
finds a node, the heap is repaired from that position directly.

```text
ACCESS(item, sequence):
    node = hash_table.find(item)
    if node is absent:
        node = hash_table.insert(item, frequency=0)
        heap.append(node)
    node.frequency += 1
    node.last_access = sequence
    heap.sift_up(node.heap_index)
```

Frequency and recency only ever increase, so a node can only move up and
`sift_up` alone keeps the heap valid. The best page is always `heap[0]`, which
makes the frequency/recency prediction O(1).

**Top-K extraction** (`metrics.py`). Returns the K best pages without modifying
the heap. The next-best node is always a child of one already chosen, so a
small temporary priority queue starts with the root and, after each removal,
receives that node's two children.

```text
TOP_K(k):
    candidates = temporary max-priority queue containing heap.root
    repeat min(k, number of heap items) times:
        best = candidates.remove_max()
        output best
        add best's existing heap children to candidates
```

**Transition policy** (`transition_predictor.py`). Nested hash maps
`previous page -> successor -> count`. It predicts the most frequent observed
successor of the previous page (ties broken alphabetically) and falls back to
the heap root when the previous page has no history.

**Hierarchical predictor** (`domain_predictor.py`). Every candidate page gets one
probability, built by backing off from specific to general evidence:

```text
B(x)  = P(next domain) * P(x | that domain)               domain + global level
P1(x) = (count[last -> x]       + L * B(x))  / (n1 + L)   page level
P2(x) = (count[last2,last -> x] + L * P1(x)) / (n2 + L)   order-2 level (optional)
```

`n` is how often a context has been seen and `L` is the smoothing strength
(default 10). A context seen once is trusted much less than one seen hundreds
of times. Order-2 context (the previous two pages) is off by default: it helps
when the next page truly depends on two earlier pages, and adds noise
otherwise.

**Caches** (`cache_policies.py`).

| Cache | Structure | Evicts |
|---|---|---|
| LRU | hash map + doubly linked list | least recently used page |
| LFU | hash map + lazy-deletion min-heap | least frequently used page (ties: oldest) |
| Predictive | any of the above + the hierarchical predictor | same rule, but also prefetches the predicted pages |
| OPT | offline, uses the future | page used farthest in the future (reference only) |

Prefetched pages never evict the page just requested, do not count as hits or
misses, and are tracked as *useful* (requested later) or *wasted* (evicted
unused).

## Project structure

```text
src/
  cache_map.py             hash map, FNV-1a, URL normalisation
  removable_map.py         hash map with remove()
  priority_heap.py         CacheNode and MaxHeap
  ingestion.py             request pipeline: normalise, update map and heap
  predictor.py             frequency/recency prediction
  transition_predictor.py  transition prediction (nested hash maps)
  url_parser.py            domain + path canonical keys
  domain_predictor.py      hierarchical predictor
  cache_policies.py        LRU, LFU, predictive cache, OPT
  cache_simulator.py       prediction and cache experiments
  metrics.py               hit/miss tracker, top-k extraction
  advanced_metrics.py      top-k accuracy, MRR, learning curves
  workloads.py             random, looping, Zipfian traffic, access-log loader
  advanced_workloads.py    multi-domain traffic generators
  visualize.py             charts (optional, needs matplotlib)
  main.py                  command-line tool: benchmarks and dataset runs
  advanced_main.py         command-line tool: domain-aware experiments
tests/                     pytest suite and a hash-map benchmark
docs/                      generated CSV results and charts
```

## Installation

```powershell
python -m pip install -r requirements.txt
```

`datasets` is only needed for the real access-log dataset; `matplotlib` only
for charts. The simulator runs without either.

## Usage

### Domain-aware experiments

```powershell
python src\advanced_main.py demo
python src\advanced_main.py predict --workload sessions --length 20000
python src\advanced_main.py cache --workload sessions --capacities 5 10 20 40
```

`demo` runs every workload and writes the CSV files and charts to `docs\`.
Workloads: `sessions`, `noisy`, `domain_loop`, `ambiguous_loop`, `multi_zipf`.
Useful options: `--length`, `--seed`, `--k`, `--csv`.

### Benchmark suite and real access logs

```powershell
python src\main.py --csv benchmark_results.csv
python src\main.py --compare-policies --csv docs\policy_comparison_results.csv
python src\main.py --dataset web-server-logs --csv web_server_logs_results.csv
python src\main.py --dataset web-server-logs --limit 1000
python tests\benchmark_cache_map.py --n 5000
```

- The default run covers random, looping and Zipfian traffic at 1,000, 50,000 and 500,000 requests.
- `--compare-policies` compares the frequency/recency and transition policies on identical seeded sequences at 1,000, 10,000 and 50,000 requests.
- `--policy transition` selects the transition policy for a single dataset run.
- `benchmark_cache_map.py` measures the hash map itself on the dataset (time, memory, chain lengths).

Output CSVs record request counts, hits, misses, accuracy, runtime, unique
pages and the three highest-priority pages. The benchmark CSV is replaced on
each run.

## Data source

The real request stream comes from the two configurations of
[`mindweave/web-server-logs`](https://huggingface.co/datasets/mindweave/web-server-logs):

- `access_logs`: each row contributes its `path` as a request.
- `servers`: server IDs are loaded and used to validate access-log references.

The public Hugging Face version is a synthetic free sample with 5,000
access-log rows and 3 server rows. Its dataset card declares CC BY-NC 4.0, so
observe the non-commercial terms.

## Workloads

| Workload | What it models | Tests |
|---|---|---|
| random | uniform choice from 50 pages | worst case, no pattern |
| looping | A, B, C, A, B, C ... | pure order pattern |
| Zipfian | a few pages get most clicks (exponent 1.35: top 20% of pages receive about 80% of clicks) | popularity skew |
| sessions | browsing: follow links inside a site, or move to another site along typical flows | realistic multi-domain behaviour |
| noisy | `sessions` with messy URL variants (`www.`, query strings, trailing slash, upper-case domain, http/https) | URL normalisation |
| domain_loop | a fixed cycle of pages on four domains | order across domains |
| ambiguous_loop | a cycle where one page appears twice | needs the previous two pages |
| multi_zipf | Zipf-skewed domains and pages, no order | no-pattern control |

All generators are seeded and reproducible.

The benchmark tool (`main.py`) trims and lower-cases each request. The
domain-aware tools use `url_parser`, which lower-cases the domain but keeps
the case of the path.

## Results

20,000 requests, seed 42. Full numbers are in `docs/`.

Top-1 prediction accuracy (%):

| Workload | frequency/recency | transition | hierarchical | hierarchical + order-2 |
|---|---:|---:|---:|---:|
| sessions | 5.8 | 26.7 | 26.9 (top-3: 55.0) | 25.8 |
| domain_loop | 0.0 | 100.0 | 100.0 | 100.0 |
| ambiguous_loop | 50.0 | 75.0 | 75.0 (top-3: 100.0) | **100.0** |
| multi_zipf | 17.4 | 16.6 | 17.1 | 15.5 |

Cache hit ratio (%):

| Workload, cache size | LRU | LFU | Predictive-LRU | Predictive-LFU | OPT |
|---|---:|---:|---:|---:|---:|
| sessions, 10 pages | 33.3 | 24.3 | **61.0** | 46.0 | 54.3 |
| domain_loop, 3 pages | 0.0 | 0.0 | **100.0** | 100.0 | 66.7 |

![Cache hit ratio vs cache size](docs/hit_ratio_sessions.png)
![Prediction accuracy over time](docs/learning_curve.png)

### Reading the results

- A cache that only reacts cannot handle a loop larger than itself: LRU and LFU score 0% on `domain_loop` with 3 slots for 4 pages. Prefetching the predicted next page reaches about 100%.
- A predictive cache can exceed OPT. OPT is the best any demand-fetch cache can do; prefetching loads pages before they are requested, so OPT is a reference line, not a ceiling.
- Order-2 context fixes `ambiguous_loop` (75% to 100%) but slightly hurts first-order traffic, so it is off by default.
- On `sessions`, hierarchical top-1 only ties the transition policy. Its advantages are top-k accuracy (55% within three guesses), domain-level accuracy, and having several guesses to prefetch.
- With no order in the traffic (`multi_zipf`), nothing beats predicting the most popular page by much.
- `noisy` produces exactly the same results as `sessions`, which confirms that URL normalisation merges the variants correctly.
- All workloads except the access-log dataset are synthetic. They demonstrate the mechanisms and are not measurements of real browsing.

## Complexity

Let U be the number of unique pages, B the hash buckets, C the cache capacity,
k the number of requested guesses, E the number of distinct observed
transitions, d the number of distinct successors of the current page, and c
the number of candidate pages the hierarchical predictor scores. Hashing a URL
of length L costs O(L); the table below treats key operations as constant time.

| Operation | Average / amortised | Worst case | Space |
|---|---:|---:|---:|
| Hash lookup / insert | O(1) | O(U) from collisions | O(U + B) |
| Hash-table resize | n/a | O(U + B) | O(U + B) |
| Heap append / sift-up / sift-down | O(1) / O(log U) / O(log U) | same | O(U) |
| Heap peek / frequency prediction | O(1) | O(1) | O(1) |
| Access update (map + heap) | O(log U) amortised | O(U + log U) | O(1) extra |
| Top-K extraction | O(k log k) | O(k log k) | O(k) |
| Transition update / prediction | O(1) / O(d) | O(E) / O(d) | O(E) |
| Hierarchical prediction | O(c log k) | O(c log k) | O(c) |
| LRU hit / miss / eviction | O(1) | O(U) from collisions | O(C) |
| LFU hit / eviction | O(log C) amortised | O(C) | O(C) |
| OPT (offline) | O(N log C) | O(N log C) | O(N) |

A full pass over N requests costs O(N log U) for the frequency/recency policy.
The heap has no extract-maximum or bulk construction, so no complexity is
claimed for them.

## Tests

```powershell
python -m pytest -q
```

172 tests cover the hash map (collisions, resizing, FNV-1a test vectors), the
heap and ingestion pipeline, URL parsing, all prediction policies, the cache
policies (including a textbook OPT example), the metrics, the workloads, and
the command-line tools. The dataset-loader tests use an in-memory fixture, so
no network access is needed. A GitHub Actions workflow runs the suite on every
push.

## Team

- Priyanshi Chauhan
- Priyanshi Saini
- Gauri Sharma
- Shivangi Patel
- Anushka Shrotriya
