from typing import Dict, Iterable, List, Sequence

from advanced_metrics import LevelStats, TopKTracker, WindowedAccuracy
from cache_policies import LFUCache, LRUCache, PredictiveCache, simulate_optimal
from domain_predictor import FrequencyIndex, HierarchicalPredictor
from metrics import HitMissTracker
from predictor import CachePredictor
from transition_predictor import TransitionPredictor
from url_parser import canonical_key, domain_of

POLICY_FREQ = "frequency_recency"
POLICY_TRANSITION = "transition"
POLICY_HIER = "hierarchical"


def to_keys(stream: Iterable, keep_query: bool = False) -> List[str]:
    """Canonicalise raw URLs into keys; invalid requests are dropped."""
    keys = []
    for raw in stream:
        key = canonical_key(raw, keep_query)
        if key is not None:
            keys.append(key)
    return keys


# ---------------------------------------------------------------------------
# Experiment 1: prediction quality
# ---------------------------------------------------------------------------
POLICY_HIER_O2 = "hierarchical_order2"


def evaluate_predictor(keys: Sequence[str], k: int = 3, window: int = 1000,
                       workload: str = "custom", compare_order2: bool = True) -> dict:
    """Score every policy on the same stream (first request is warm-up only)."""
    freq_index = FrequencyIndex(256)
    freq_pred = CachePredictor(freq_index.heap)             # v1 baseline
    trans_pred = TransitionPredictor()                      # v1 transition policy
    hier = {POLICY_HIER: HierarchicalPredictor(use_order2=False)}
    if compare_order2:
        hier[POLICY_HIER_O2] = HierarchicalPredictor(use_order2=True)

    names = [POLICY_FREQ, POLICY_TRANSITION] + list(hier)
    track = {name: HitMissTracker() for name in names}
    domain_track = {name: HitMissTracker() for name in names}
    curves = {name: WindowedAccuracy(window) for name in names}
    topk = {name: TopKTracker(k) for name in hier}
    levels = LevelStats()

    previous = None
    tick = 0
    for key in keys:
        if previous is not None:                            # first request = warm-up
            guesses = {POLICY_FREQ: freq_pred.predict_next()}
            guesses[POLICY_TRANSITION] = trans_pred.predict_next(
                previous, fallback=guesses[POLICY_FREQ])
            ranked = {}
            for name, predictor in hier.items():
                ranked[name] = predictor.predict_with_levels(k)
                guesses[name] = ranked[name][0][0] if ranked[name] else None

            for name, guess in guesses.items():
                track[name].record(guess, key)
                curves[name].record(guess == key)
                if name in hier:
                    domain_track[name].record(hier[name].predict_domain(), domain_of(key))
                else:
                    domain_track[name].record(
                        domain_of(guess) if guess else None, domain_of(key))
            for name in hier:
                topk[name].record([page for page, _ in ranked[name]], key)
            main = ranked[POLICY_HIER]
            levels.record(main[0][1] if main else "none",
                          bool(main) and main[0][0] == key)

        # learn from the request that was just scored
        tick += 1
        freq_index.access(key, tick)
        if previous is not None:
            trans_pred.record_transition(previous, key)
        for predictor in hier.values():
            predictor.observe(key)
        previous = key

    rows = []
    for name in names:
        extra = topk[name].summary() if name in hier else None
        rows.append({
            "workload": workload,
            "policy": name,
            "input_accesses": len(keys),
            "unique_pages": len(freq_index),
            "unique_domains": len(hier[POLICY_HIER].domain_counts),
            "evaluated_predictions": track[name].total_steps,
            "top1_accuracy": round(track[name].accuracy, 2),
            "topk_accuracy": extra["topk_accuracy"] if extra else "",
            "mrr": extra["mrr"] if extra else "",
            "domain_accuracy": round(domain_track[name].accuracy, 2),
        })
    return {
        "rows": rows,
        "curves": {name: curves[name].curve() for name in names},
        "levels": levels.summary(),
        "k": k,
    }


# ---------------------------------------------------------------------------
# Experiment 2: caching
# ---------------------------------------------------------------------------
def build_caches(capacity: int, k: int = 2, use_order2: bool = False):
    return [
        LRUCache(capacity),
        LFUCache(capacity),
        PredictiveCache(LRUCache(capacity), HierarchicalPredictor(use_order2), k),
        PredictiveCache(LFUCache(capacity), HierarchicalPredictor(use_order2), k),
    ]


def run_cache_experiment(keys: Sequence[str], capacity: int, k: int = 2,
                         use_order2: bool = False, include_optimal: bool = True,
                         workload: str = "custom") -> List[dict]:
    caches = build_caches(capacity, k, use_order2)
    for key in keys:
        for cache in caches:
            cache.step(key)
    rows = [cache.summary() for cache in caches]
    if include_optimal:
        rows.append(simulate_optimal(list(keys), capacity))
    for row in rows:
        row["workload"] = workload
    return rows


def sweep_capacities(keys: Sequence[str], capacities: Sequence[int], k: int = 2,
                     use_order2: bool = False, workload: str = "custom") -> List[dict]:
    rows: List[dict] = []
    for capacity in capacities:
        rows.extend(run_cache_experiment(keys, capacity, k, use_order2,
                                         workload=workload))
    return rows
