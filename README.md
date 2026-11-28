# Predictive Cache & Memory Access Simulator, v2

A Python simulator that predicts the next web request and uses that prediction
to drive a real, size-limited cache. Everything is built on a custom hash map
and max heap (v1), and v2 extends it from "pages on one site" to **whole URLs
with domain names**.

## What is new in v2

| Feature | Module | Idea |
|---|---|---|
| Domain-aware URLs | `url_parser.py` | `HTTPS://www.GitHub.com:443/a/b/?x=1#top` and `github.com/a/b` become the same canonical key (`domain + path`) |
| Hierarchical predictor | `domain_predictor.py` | Predicts next page, next *domain*, and falls back to popular pages, blended into one probability per candidate page (order-2 context optional) |
| Real cache with eviction | `cache_policies.py` | LRU (hash map + doubly linked list), LFU (hash map + lazy min-heap) |
| Predictive prefetching | `cache_policies.py` | Loads the pages the predictor expects next, and counts useful vs wasted prefetches |
| Offline optimum | `cache_policies.py` | Belady's OPT, as a reference line for demand-fetch caches |
| Top-k metrics | `advanced_metrics.py` | top-1 / top-k accuracy, MRR, domain accuracy, learning curves |
| Multi-domain traffic | `advanced_workloads.py` | browsing sessions, domain loop, ambiguous loop, multi-domain Zipf, noisy URLs |
| Charts and CSVs | `visualize.py`, `advanced_main.py` | one command writes everything to `docs/` |

The v1 modules (`cache_map.py`, `priority_heap.py`, `ingestion.py`,
`predictor.py`, `transition_predictor.py`, `workloads.py`, `metrics.py`,
`main.py`) are unchanged. `removable_map.py` only adds a `remove()` method on
top of `CustomHashMap`, which a cache needs for eviction.

```mermaid
flowchart LR
    W["advanced_workloads.py<br/>multi-domain traffic"] --> P["url_parser.py<br/>canonical domain+path key"]
    P --> E["cache_simulator.py<br/>experiments"]
    E --> H["domain_predictor.py<br/>hierarchical predictor"]
    H --> V1["v1 core: CustomHashMap + MaxHeap"]
    E --> C["cache_policies.py<br/>LRU / LFU / Predictive / OPT"]
    E --> M["advanced_metrics.py + metrics.py"]
    M --> O["docs/*.csv and charts"]
```

## Quick start

```powershell
python -m pip install -r requirements.txt
python -m pytest -q                                   # 172 tests
python src\advanced_main.py demo                      # everything, writes docs\
python src\advanced_main.py predict --workload sessions --length 20000
python src\advanced_main.py cache --workload sessions --capacities 5 10 20 40
```

(On Windows `py` works in place of `python`. On macOS/Linux use `/` in paths.)

Workloads: `sessions`, `noisy`, `domain_loop`, `ambiguous_loop`, `multi_zipf`.

## Results (20,000 requests, seed 42; see `docs/`)

Top-1 prediction accuracy (%). The first request is warm-up, never scored.

| Workload | frequency/recency | transition (v1) | hierarchical | hierarchical + order-2 |
|---|---:|---:|---:|---:|
| sessions | 5.8 | 26.7 | 26.9 (top-3: 55.0) | 25.8 |
| domain_loop | 0.0 | 100.0 | 100.0 | 100.0 |
| ambiguous_loop | 50.0 | 75.0 | 75.0 (top-3: 100.0) | **100.0** |
| multi_zipf | 17.4 | 16.6 | 17.1 | 15.5 |

Cache hit ratio (%):

| Workload, cache size | LRU | LFU | Predictive-LRU | Predictive-LFU | OPT (offline) |
|---|---:|---:|---:|---:|---:|
| sessions, 10 pages | 33.3 | 24.3 | **61.0** | 46.0 | 54.3 |
| domain_loop, 3 pages | 0.0 | 0.0 | **100.0** | 100.0 | 66.7 |

![Cache hit ratio vs size](docs/hit_ratio_sessions.png)
![Learning curve](docs/learning_curve.png)

### What the numbers say (and do not say)

- **A cache that only reacts cannot beat a loop bigger than itself**: LRU and
  LFU score 0% on `domain_loop` with 3 slots for 4 pages. Prefetching the
  predicted next page gets ~100%.
- **Predictive caches can exceed OPT.** OPT is the best any *demand-fetch*
  cache can do; prefetching loads pages before they are requested, so it is
  playing a different game. OPT is a reference line, not a ceiling.
- **Order-2 context is not free.** It fixes `ambiguous_loop` (75% to 100%) but
  slightly hurts first-order traffic, because sparse contexts add noise. It is
  therefore off by default.
- **On `sessions`, hierarchical top-1 only ties the v1 transition policy.**
  Its gains are in top-k (55% vs one guess), domain-level accuracy, and what
  prefetching can do with several guesses.
- **On traffic with no order (`multi_zipf`)** nothing beats "predict the most
  popular page" by much, as theory says.
- All workloads are synthetic. They demonstrate the mechanisms; they are not
  measurements of real browsing.
- `noisy` produces exactly the same results as `sessions`, which is the test
  that URL normalisation merges `www.`, query strings, trailing slashes,
  upper-case domains and `http`/`https` variants correctly.

## v2 files

```text
src/
  url_parser.py          canonical domain + path keys
  removable_map.py       CustomHashMap + remove()
  cache_policies.py      LRU, LFU, PredictiveCache, Belady OPT
  domain_predictor.py    FrequencyIndex + HierarchicalPredictor
  advanced_metrics.py    TopKTracker, WindowedAccuracy, LevelStats
  advanced_workloads.py  multi-domain traffic generators
  cache_simulator.py     prediction and cache experiments
  visualize.py           matplotlib charts (optional)
  advanced_main.py       command-line tool for v2
tests/
  test_url_parser.py  test_cache_policies.py  test_domain_predictor.py  test_advanced.py
```

---

# Core simulator (v1) documentation

A Python simulator that processes web request paths through a custom hash map,
max heap, and frequency/recency predictor. The simulator reports prediction
hits and misses, accuracy, unique paths, elapsed time, and the three highest
priority paths.

## Data source

The real request stream comes from the two configurations of
[`mindweave/web-server-logs`](https://huggingface.co/datasets/mindweave/web-server-logs):

- `access_logs`: each row contributes its `path` as a cache request.
- `servers`: server IDs are loaded and used to validate access-log references.

The public Hugging Face version is a synthetic free sample containing 5,000
access-log rows and 3 server rows. Its dataset card declares CC BY-NC 4.0, so
observe the non-commercial license terms. The full dataset is separately
distributed by its publisher.

Install the runtime dependency:

```powershell
python -m pip install -r requirements.txt
```

Run the access-log simulation (writes one detailed row to
`web_server_logs_results.csv`):

```powershell
python src\main.py --dataset web-server-logs --csv web_server_logs_results.csv
```

To process only the first 1,000 requests:

```powershell
python src\main.py --dataset web-server-logs --limit 1000
```

## Synthetic benchmarks

Running without `--dataset` retains the reproducible random, looping, and
Zipfian benchmarks at 1,000, 50,000, and 500,000 requests each:

```powershell
python src\main.py --csv benchmark_results.csv
```

The output CSV is replaced on each run and contains one row per workload,
including the request count, hit/miss counts, accuracy, latency, unique path
count, and top-three paths.

The historical [fresh benchmark CSV](docs/fresh_benchmark_results.csv) is kept
unchanged. It predates the warm-up correction below; new runs report only
evaluated next-access predictions.

Benchmark the hash map itself against the selected access-log data:

```powershell
python tests\benchmark_cache_map.py --n 5000
```

Compare the baseline and transition policies on identical, seeded sequences
for Random, Looping, and Zipfian workloads at 1,000, 10,000, and 50,000
accesses:

```powershell
python src\main.py --compare-policies --csv docs\policy_comparison_results.csv
```

The comparison CSV records input accesses, unique items, policy, evaluated
predictions, correct/incorrect predictions, hits, misses, accuracy, and
measured runtime. The first valid access is warm-up; each later access is
predicted before it is ingested. Thus an input of N valid accesses has N-1
evaluated predictions; no prediction is scored for an unobserved access after
the final item.

## Tests

```powershell
python -m pytest -q
```

The dataset-loader tests use a small in-memory fixture, so the ordinary test
suite does not require network access or download the Hugging Face dataset.

## Implementation

- `src/cache_map.py`: separate-chaining hash map with FNV-1a hashing.
- `src/priority_heap.py`: max heap ranked by request frequency and recency.
- `src/ingestion.py`: shared request normalization and metadata update pipeline.
- `src/predictor.py`: predicts the current highest-priority path.
- `src/workloads.py`: synthetic workloads and Hugging Face access-log loader.
- `src/main.py`: simulation, benchmark suite, and command-line interface.
- `src/metrics.py`: hit/miss tracking and top-k extraction.
- `src/transition_predictor.py`: separate transition-count prediction policy.

## Prediction algorithms

The **frequency/recency baseline** stores one node per item in the custom
hash table and max heap. Each node tracks its access count and last sequence
number. The heap orders by higher frequency, then newer access, then
lexicographically smaller item for a deterministic final tie-break. At each
prediction opportunity, the heap root is the predicted next item. Its
frequency and recency are updated only after scoring the actual access.

The **transition policy** stores `previous item -> successor -> count` in
nested hash maps. It predicts the most frequently observed successor of the
previous item, breaking ties lexicographically. If no transition is known, it
falls back to the same frequency/recency heap prediction. Both policies use
the same warm-up and scoring opportunities; neither sees the current access
before its prediction is scored.

```text
warm up with first valid access
for each subsequent actual item:
    predict using prior state
    score prediction against actual item
    update frequency/recency state
    record the previous-item -> actual-item transition
```

The core DSA operations follow this outline:

```text
ACCESS(item, sequence):
    node = hash_table.find(item)
    if node is absent:
        node = hash_table.insert(item, frequency=0)
        heap.append(node)
    node.frequency += 1
    node.last_access = sequence
    heap.sift_up(node.heap_index)

TOP_K(k):
    candidates = temporary max-priority queue containing heap.root
    repeat min(k, number of heap items) times:
        best = candidates.remove_max()
        output best
        add best's existing heap children to candidates
```

## Complexity

Let U be the number of unique items, B the number of hash buckets, k the
requested Top-K size, E the number of distinct observed transitions, and d
the number of distinct successors for the current item. Let k be
min(requested Top-K size, U). Complexity assumes constant-time key hashing
and comparison; hashing a URL itself takes O(L) for a URL of length L.

| Operation | Average / amortized time | Worst-case time | Space |
|---|---:|---:|---:|
| Custom hash lookup / insert | O(1) | O(U) from collisions | O(U + B) |
| Hash-table resize | — | O(U + B) | O(U + B) |
| Heap append / sift-up / sift-down | O(1) / O(log U) / O(log U) | O(1) / O(log U) / O(log U) | O(U) |
| Heap priority update (sift-up) | O(log U) | O(log U) | O(1) additional |
| Heap peek / baseline prediction | O(1) | O(1) | O(1) |
| Baseline access update (map + heap) | O(log U) amortized | O(U + log U) | O(1) additional |
| Top-K extraction | O(k log k) | O(k log k) | O(k) |
| Transition count update | O(1) expected | O(E) hash-table worst case | O(E) total |
| Transition prediction / fallback | O(d) / O(1) | O(d) / O(1) | O(1) additional |

The heap does not currently expose extract-maximum or bulk heap construction;
their complexities are therefore not claimed. A full baseline pass is
expected O(N log U), excluding input generation and treating key operations
as constant time. A transition pass adds O(sum(d)) successor-selection work.
Comparing policies buffers the shared input sequence (O(N)) so both receive
identical accesses. Measured processing time excludes workload generation and
Top-K report extraction.

## Team

- Priyanshi Chauhan
- Priyanshi Saini
- Gauri Sharma
- Shivangi Patel
- Anushka Shrotriya
