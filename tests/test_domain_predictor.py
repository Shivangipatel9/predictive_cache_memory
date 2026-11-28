"""Tests for src/domain_predictor.py (hierarchical predictor)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from domain_predictor import FrequencyIndex, HierarchicalPredictor  # noqa: E402


def train(predictor, keys):
    for key in keys:
        predictor.observe(key)
    return predictor


def test_frequency_index_ranks_by_frequency_then_recency():
    idx = FrequencyIndex()
    for tick, key in enumerate(["a/x", "b/x", "a/x", "c/x", "b/x"], start=1):
        idx.access(key, tick)
    assert [n.url for n in idx.top(3)] == ["b/x", "a/x", "c/x"]
    assert len(idx) == 3


def test_cold_start_returns_nothing():
    p = HierarchicalPredictor()
    assert p.predict_top_k(3) == [] and p.predict_next() is None
    assert p.predict_domain() is None and not p.has_history


def test_first_page_predicts_itself_via_global_popularity():
    p = train(HierarchicalPredictor(), ["a.com/x"])
    assert p.predict_with_levels(2) == [("a.com/x", "global")]


def test_learns_a_cross_domain_loop():
    cycle = ["x.com/a", "y.com/b", "z.com/c"]
    p = train(HierarchicalPredictor(), cycle * 10)          # ends after z.com/c
    assert p.predict_next() == "x.com/a"
    assert p.predict_top_k(1) == ["x.com/a"]
    assert p.predict_domain() == "x.com"


def test_unseen_page_falls_back_to_likely_next_domain():
    keys = ["g.com/home", "s.com/p1"] * 30 + ["g.com/new"]  # g.com/new has no history
    p = train(HierarchicalPredictor(), keys)
    page, level = p.predict_with_levels(1)[0]
    assert (page, level) == ("s.com/p1", "domain")
    assert p.predict_domain() == "s.com"


def test_order2_resolves_what_order1_cannot():
    loop = ["g.com/repo", "google.com/s", "g.com/repo", "so.com/q"]
    keys = loop * 40 + ["g.com/repo", "google.com/s", "g.com/repo"]   # truth: so.com/q next
    assert train(HierarchicalPredictor(use_order2=True), keys).predict_next() == "so.com/q"
    keys2 = loop * 40 + ["g.com/repo", "so.com/q", "g.com/repo"]       # truth: google.com/s next
    assert train(HierarchicalPredictor(use_order2=True), keys2).predict_next() == "google.com/s"


def test_prediction_does_not_mutate_state():
    p = train(HierarchicalPredictor(use_order2=True), ["a.com/1", "b.com/2", "a.com/1", "b.com/2"])
    before = (p._tick, dict(p.global_index.map.get("a.com/1").__dict__),
              {k: dict(v) for k, v in p.path_transitions.items()})
    for _ in range(3):
        p.predict_with_levels(3)
        p.predict_domain()
    after = (p._tick, dict(p.global_index.map.get("a.com/1").__dict__),
             {k: dict(v) for k, v in p.path_transitions.items()})
    assert before == after


def test_results_are_distinct_and_at_most_k():
    keys = ["a.com/1", "a.com/2", "b.com/1", "a.com/1", "c.com/9", "b.com/1"] * 5
    p = train(HierarchicalPredictor(use_order2=True), keys)
    for k in (1, 2, 3, 6, 50):
        pages = p.predict_top_k(k)
        assert len(pages) == len(set(pages)) <= k
    assert p.predict_top_k(0) == []


def test_frequent_page_wins_when_there_is_no_order():
    # next page is independent of the previous one; /hot is simply most popular
    keys = []
    for i in range(300):
        keys += ["a.com/hot", f"a.com/cold{i % 7}"]
    p = train(HierarchicalPredictor(), keys + ["a.com/cold3"])
    assert p.predict_next() == "a.com/hot"


def test_invalid_smoothing_rejected():
    for bad in (0, -1):
        with pytest.raises(ValueError):
            HierarchicalPredictor(smoothing=bad)
