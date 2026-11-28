"""Tests for the v2 metrics, workloads, experiment runner and command line."""
import csv
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import advanced_main  # noqa: E402
from advanced_metrics import LevelStats, TopKTracker, WindowedAccuracy  # noqa: E402
from advanced_workloads import (WORKLOAD_NAMES, generate_ambiguous_loop_traffic,  # noqa: E402
                                generate_browsing_sessions, generate_domain_loop_traffic,
                                generate_multi_domain_zipfian, generate_noisy_sessions,
                                make_workload)
from cache_simulator import (evaluate_predictor, run_cache_experiment,  # noqa: E402
                             sweep_capacities, to_keys)
from url_parser import canonical_key, domain_of  # noqa: E402


def rows_by_policy(result):
    return {row["policy"]: row for row in result["rows"]}


# ------------------------------------------------------------------ metrics
def test_topk_tracker_rank_arithmetic():
    t = TopKTracker(3)
    t.record(["a", "b", "c"], "b")           # rank 2
    t.record(["a", "b", "c"], "a")           # rank 1
    t.record(["a", "b", "c"], "z")           # miss
    s = t.summary()
    assert s["top1_accuracy"] == pytest.approx(33.33, abs=0.01)
    assert s["topk_accuracy"] == pytest.approx(66.67, abs=0.01)
    assert s["mrr"] == pytest.approx((0.5 + 1.0) / 3, abs=1e-4)


def test_topk_tracker_ignores_guesses_beyond_k_and_empty_state():
    t = TopKTracker(2)
    t.record(["a", "b", "c"], "c")
    assert t.summary()["topk_accuracy"] == 0.0
    assert TopKTracker(2).summary() == {"top1_accuracy": 0.0, "topk_accuracy": 0.0, "mrr": 0.0}
    with pytest.raises(ValueError):
        TopKTracker(0)


def test_windowed_accuracy_only_reports_complete_windows():
    w = WindowedAccuracy(2)
    for hit in (True, False, True, True, False):
        w.record(hit)
    assert w.curve() == [50.0, 100.0]
    with pytest.raises(ValueError):
        WindowedAccuracy(0)


def test_level_stats():
    s = LevelStats()
    s.record("path", True)
    s.record("path", False)
    s.record("global", False)
    assert s.summary()["path"] == {"used": 2, "correct": 1, "accuracy": 50.0}
    assert s.summary()["global"]["accuracy"] == 0.0


# ---------------------------------------------------------------- workloads
@pytest.mark.parametrize("name", WORKLOAD_NAMES)
def test_every_workload_is_reproducible_and_parseable(name):
    a, b = make_workload(name, 300, 5), make_workload(name, 300, 5)
    assert a == b and len(a) == 300
    assert all(canonical_key(url) is not None for url in a)


def test_different_seeds_differ():
    assert generate_browsing_sessions(200, seed=1) != generate_browsing_sessions(200, seed=2)
    assert generate_multi_domain_zipfian(200, seed=1) != generate_multi_domain_zipfian(200, seed=2)


def test_sessions_visit_several_domains():
    keys = to_keys(generate_browsing_sessions(3000, seed=1))
    assert len({domain_of(k) for k in keys}) >= 5


def test_noise_changes_the_text_but_not_the_canonical_keys():
    clean = generate_browsing_sessions(1500, seed=9)
    noisy = generate_noisy_sessions(1500, seed=9, noise=0.5)
    assert clean != noisy
    assert to_keys(clean) == to_keys(noisy)


def test_loop_workloads():
    assert len(set(generate_domain_loop_traffic(40))) == 4
    amb = generate_ambiguous_loop_traffic(8)
    assert amb[0] == amb[2] and amb[1] != amb[3]
    with pytest.raises(ValueError):
        generate_domain_loop_traffic(5, pattern=[])
    with pytest.raises(ValueError):
        make_workload("nope")


# ---------------------------------------------------------------- experiments
def test_to_keys_drops_invalid_requests():
    assert to_keys(["https://a.com/x", "", None, "bad url", 7, "A.com/x/"]) == ["a.com/x", "a.com/x"]


def test_domain_loop_prediction_accuracy():
    keys = to_keys(generate_domain_loop_traffic(2000))
    result = evaluate_predictor(keys, k=3, window=500, workload="loop")
    rows = rows_by_policy(result)
    assert rows["frequency_recency"]["top1_accuracy"] == 0.0
    assert rows["transition"]["top1_accuracy"] > 99
    assert rows["hierarchical"]["top1_accuracy"] > 99
    assert rows["hierarchical"]["domain_accuracy"] > 99
    assert all(r["evaluated_predictions"] == 1999 for r in result["rows"])
    assert len(result["curves"]["hierarchical"]) == 1999 // 500


def test_order2_variant_wins_on_ambiguous_loop():
    keys = to_keys(generate_ambiguous_loop_traffic(4000))
    rows = rows_by_policy(evaluate_predictor(keys, k=3))
    assert rows["transition"]["top1_accuracy"] < 80
    assert rows["hierarchical"]["top1_accuracy"] < 80
    assert rows["hierarchical_order2"]["top1_accuracy"] > 99


def test_messy_urls_give_identical_results_to_clean_urls():
    clean = to_keys(generate_browsing_sessions(2000, seed=4))
    noisy = to_keys(generate_noisy_sessions(2000, seed=4, noise=0.6))
    assert evaluate_predictor(clean)["rows"] == evaluate_predictor(noisy)["rows"]


def test_empty_and_single_request_streams():
    for keys in ([], ["a.com/x"]):
        result = evaluate_predictor(keys)
        assert all(r["evaluated_predictions"] == 0 and r["top1_accuracy"] == 0.0
                   for r in result["rows"])
    assert run_cache_experiment([], 5)[0]["hit_ratio"] == 0.0


def test_prefetching_rescues_a_loop_larger_than_the_cache():
    keys = to_keys(generate_domain_loop_traffic(3000))        # 4 pages, cache holds 3
    rows = {r["policy"]: r for r in run_cache_experiment(keys, 3, k=2)}
    assert rows["LRU"]["hit_ratio"] == 0.0 and rows["LFU"]["hit_ratio"] == 0.0
    assert rows["Predictive-LRU"]["hit_ratio"] > 95
    assert rows["Predictive-LRU"]["prefetch_precision"] > 95
    assert rows["OPT (offline bound)"]["hit_ratio"] < rows["Predictive-LRU"]["hit_ratio"]


def test_cache_experiment_bookkeeping():
    keys = to_keys(generate_browsing_sessions(3000, seed=2))
    for row in run_cache_experiment(keys, 10, k=2, workload="sessions"):
        assert row["requests"] == len(keys) == row["hits"] + row["misses"]
        assert row["workload"] == "sessions"
        assert row["prefetch_useful"] + row["prefetch_wasted"] <= row["prefetch_issued"]


def test_bigger_cache_never_hurts_lru():
    keys = to_keys(generate_browsing_sessions(4000, seed=3))
    rows = sweep_capacities(keys, [5, 10, 20, 40])
    lru = [r["hit_ratio"] for r in rows if r["policy"] == "LRU"]
    assert lru == sorted(lru) and len(rows) == 4 * 5


# ---------------------------------------------------------------- command line
def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_cli_predict_writes_csv(tmp_path):
    out = tmp_path / "p.csv"
    args = advanced_main.build_parser().parse_args(
        ["predict", "--workload", "domain_loop", "--length", "400", "--csv", str(out)])
    args.func(args)
    rows = read_csv(out)
    assert [r["policy"] for r in rows][:2] == ["frequency_recency", "transition"]
    assert float(rows[1]["top1_accuracy"]) > 90


def test_cli_cache_writes_csv(tmp_path):
    out = tmp_path / "c.csv"
    args = advanced_main.build_parser().parse_args(
        ["cache", "--workload", "sessions", "--length", "600",
         "--capacities", "5", "10", "--csv", str(out)])
    args.func(args)
    assert len(read_csv(out)) == 2 * 5


def test_cli_demo_writes_all_csvs(tmp_path):
    args = advanced_main.build_parser().parse_args(
        ["demo", "--length", "600", "--window", "100", "--out", str(tmp_path)])
    args.func(args)
    assert (tmp_path / "prediction_results.csv").exists()
    assert (tmp_path / "cache_results.csv").exists()


def test_cli_rejects_unknown_workload():
    with pytest.raises(SystemExit):
        advanced_main.build_parser().parse_args(["predict", "--workload", "bogus"])
