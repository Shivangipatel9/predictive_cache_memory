"""Tests for src/removable_map.py and src/cache_policies.py."""
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from cache_policies import (LFUCache, LRUCache, PredictiveCache,  # noqa: E402
                            simulate_optimal)
from removable_map import RemovableHashMap  # noqa: E402


class StubPredictor:
    """Always predicts the same pages; lets us test prefetching in isolation."""
    def __init__(self, pages):
        self.pages = list(pages)
        self.seen = []

    def observe(self, key):
        self.seen.append(key)

    def predict_top_k(self, k):
        return self.pages[:k]


# ---------------------------------------------------------------- hash map
def test_remove_existing_and_missing():
    m = RemovableHashMap()
    node = m.insert("/a")
    m.insert("/b")
    assert m.remove("/a") is node
    assert len(m) == 1 and m.get("/a") is None and m.get("/b") is not None
    assert m.remove("/a") is None
    assert m.remove("") is None and m.remove(None) is None


def test_remove_inside_a_collision_chain():
    m = RemovableHashMap(1, max_load_factor=None)
    for url in ("/a", "/b", "/c"):
        m.insert(url)
    m.remove("/b")
    assert m.get("/a") is not None and m.get("/c") is not None and m.get("/b") is None
    assert m.bucket_lengths() == [2]


# -------------------------------------------------------------------- LRU/LFU
@pytest.mark.parametrize("bad", [0, -1, 2.5, "3", None, True])
def test_bad_capacity_rejected(bad):
    with pytest.raises(ValueError):
        LRUCache(bad)


def test_lru_evicts_least_recently_used():
    c = LRUCache(2)
    for key in ("a", "b", "a", "c"):
        c.step(key)
    assert "a" in c and "c" in c and "b" not in c


def test_lfu_evicts_least_frequently_used():
    c = LFUCache(2)
    for key in ("a", "a", "b", "c"):
        c.step(key)
    assert "a" in c and "c" in c and "b" not in c


def test_lfu_frequency_tie_evicts_oldest():
    c = LFUCache(2)
    for key in ("a", "b", "c"):
        c.step(key)
    assert "a" not in c and "b" in c and "c" in c


def test_hit_ratio_arithmetic():
    lru, lfu = LRUCache(2), LFUCache(2)
    for key in "ababcab":
        lru.step(key)
        lfu.step(key)
    assert (lru.hits, lru.misses) == (2, 5)
    assert (lfu.hits, lfu.misses) == (3, 4)
    assert lru.summary()["hit_ratio"] == 28.57


def test_cache_never_exceeds_capacity_and_counts_add_up():
    rng = random.Random(3)
    stream = [f"/p{rng.randint(0, 30)}" for _ in range(3000)]
    for cache in (LRUCache(7), LFUCache(7)):
        for key in stream:
            cache.step(key)
            assert len(cache) <= 7
        assert cache.hits + cache.misses == len(stream)
        assert cache.evictions == cache.misses - len(cache)


def test_lfu_heap_does_not_grow_without_bound():
    c = LFUCache(5)
    for i in range(20000):
        c.step(f"/p{i % 5}")
    assert len(c._heap) <= 8 * 5 + 64 + 1


# ---------------------------------------------------------------- prefetching
def test_prefetch_then_useful_hit():
    cache = PredictiveCache(LRUCache(3), StubPredictor(["b", "c"]), k=2)
    assert cache.step("a") is False          # cold miss, prefetches b and c
    assert "b" in cache.base and "c" in cache.base
    assert cache.step("b") is True           # served by the prefetch
    s = cache.summary()
    assert s["policy"] == "Predictive-LRU"
    assert s["prefetch_issued"] == 2 and s["prefetch_useful"] == 1
    assert s["hits"] == 1 and s["misses"] == 1


def test_prefetch_is_not_counted_as_hit_or_miss():
    cache = PredictiveCache(LRUCache(3), StubPredictor(["b", "c"]), k=2)
    cache.step("a")
    assert cache.base.hits + cache.base.misses == 1


def test_unused_prefetch_counted_as_wasted_when_evicted():
    c = LRUCache(2)
    c.prefetch("p", 1)
    c.request("x", 2)
    c.request("y", 3)
    assert "p" not in c
    assert c.prefetch_wasted == 1 and c.prefetch_useful == 0


def test_prefetch_never_evicts_the_protected_page():
    c = LFUCache(2)
    for _ in range(5):
        c.step("a")                          # a is very frequent
    c.step("b")                              # b is the least frequent page
    c.prefetch("p", 99, protect="b")
    assert "b" in c and "p" in c and "a" not in c


def test_prefetch_size_is_clamped_to_capacity():
    assert PredictiveCache(LRUCache(1), StubPredictor(["x"]), k=3).k == 0
    assert PredictiveCache(LRUCache(4), StubPredictor(["x"]), k=9).k == 3


def test_predictor_learns_after_serving_the_request():
    stub = StubPredictor([])
    cache = PredictiveCache(LRUCache(3), stub, k=2)
    for key in ("a", "b"):
        cache.step(key)
    assert stub.seen == ["a", "b"]


# ---------------------------------------------------------------- OPT bound
def test_optimal_matches_textbook_belady_example():
    refs = [str(x) for x in (1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5)]
    lru = LRUCache(3)
    for key in refs:
        lru.step(key)
    assert lru.misses == 10
    assert simulate_optimal(refs, 3)["misses"] == 7


def test_optimal_is_never_worse_than_lru_or_lfu():
    rng = random.Random(11)
    stream = [f"/p{min(int(rng.expovariate(0.3)), 40)}" for _ in range(4000)]
    best = simulate_optimal(stream, 8)["hits"]
    for cache in (LRUCache(8), LFUCache(8)):
        for key in stream:
            cache.step(key)
        assert best >= cache.hits


def test_optimal_with_room_for_everything_only_misses_once_per_page():
    stream = ["a", "b", "a", "c", "b", "a"]
    result = simulate_optimal(stream, 10)
    assert result["misses"] == 3 and result["hits"] == 3
