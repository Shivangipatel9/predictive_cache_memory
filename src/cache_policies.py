import heapq
from typing import List, Optional

from priority_heap import CacheNode
from removable_map import RemovableHashMap


# ---------------------------------------------------------------------------
# Shared behaviour
# ---------------------------------------------------------------------------
class BaseCache:
    name = "base"

    def __init__(self, capacity: int):
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 1:
            raise ValueError("capacity must be an integer >= 1")
        self.capacity = capacity
        self.map = RemovableHashMap(num_buckets=64)
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.prefetch_issued = 0     # pages loaded ahead of time
        self.prefetch_useful = 0     # ...that were later requested (a hit)
        self.prefetch_wasted = 0     # ...that were evicted before being used
        self._tick = 0

    # -- public API ---------------------------------------------------------
    def __len__(self) -> int:
        return len(self.map)

    def __contains__(self, key) -> bool:
        return key in self.map

    def step(self, key: str) -> bool:
        """Serve one request. Returns True on a cache hit."""
        self._tick += 1
        return self.request(key, self._tick)

    def request(self, key: str, tick: int) -> bool:
        node = self.map.get(key)
        if node is not None:
            self.hits += 1
            if node.prefetched:
                self.prefetch_useful += 1
                node.prefetched = False
            self._on_hit(node, tick)
            return True
        self.misses += 1
        self._admit(key, tick, prefetched=False, protect=None)
        return False

    def prefetch(self, key: str, tick: int, protect: Optional[str] = None) -> bool:
        """Load `key` without counting a hit or miss. `protect` is never evicted."""
        if key in self.map:
            return False
        if self._admit(key, tick, prefetched=True, protect=protect):
            self.prefetch_issued += 1
            return True
        return False

    def summary(self) -> dict:
        total = self.hits + self.misses
        issued = self.prefetch_issued
        return {
            "policy": self.name,
            "capacity": self.capacity,
            "requests": total,
            "hits": self.hits,
            "misses": self.misses,
            "hit_ratio": round(self.hits / total * 100, 2) if total else 0.0,
            "evictions": self.evictions,
            "prefetch_issued": issued,
            "prefetch_useful": self.prefetch_useful,
            "prefetch_wasted": self.prefetch_wasted,
            "prefetch_precision": round(self.prefetch_useful / issued * 100, 2) if issued else 0.0,
        }

    # -- internals ------------------------------------------------------------
    def _admit(self, key, tick, prefetched, protect) -> bool:
        if len(self.map) >= self.capacity:
            victim = self._pick_victim(protect)
            if victim is None:
                return False                      # nothing may be evicted
            self._evict(victim)
        node = self.map.insert(key)
        node.prefetched = prefetched
        node.last_accessed_timestamp = tick
        node.frequency = 0 if prefetched else 1
        self._on_admit(node)
        return True

    def _evict(self, node: CacheNode) -> None:
        self._on_remove(node)
        self.map.remove(node.url)
        self.evictions += 1
        if node.prefetched:
            self.prefetch_wasted += 1

    # hooks for the concrete policies
    def _on_admit(self, node): raise NotImplementedError
    def _on_hit(self, node, tick): raise NotImplementedError
    def _on_remove(self, node): raise NotImplementedError
    def _pick_victim(self, protect): raise NotImplementedError


# ---------------------------------------------------------------------------
# LRU: doubly linked list ordered from most to least recently used
# ---------------------------------------------------------------------------
class LRUCache(BaseCache):
    name = "LRU"

    def __init__(self, capacity: int):
        super().__init__(capacity)
        self._head = CacheNode("<head>", 0, 0, -1)     # sentinels: no edge cases
        self._tail = CacheNode("<tail>", 0, 0, -1)
        self._head.next = self._tail
        self._tail.prev = self._head

    def _link_front(self, node):
        node.prev = self._head
        node.next = self._head.next
        self._head.next.prev = node
        self._head.next = node

    @staticmethod
    def _unlink(node):
        node.prev.next = node.next
        node.next.prev = node.prev

    def _on_admit(self, node):
        self._link_front(node)

    def _on_hit(self, node, tick):
        self._unlink(node)
        self._link_front(node)
        node.frequency += 1
        node.last_accessed_timestamp = tick

    def _on_remove(self, node):
        self._unlink(node)

    def _pick_victim(self, protect):
        node = self._tail.prev
        while node is not self._head:
            if protect is None or node.url != protect:
                return node
            node = node.prev
        return None


# ---------------------------------------------------------------------------
# LFU: min-heap of (frequency, last_access, url); stale entries skipped lazily
# ---------------------------------------------------------------------------
class LFUCache(BaseCache):
    name = "LFU"

    def __init__(self, capacity: int):
        super().__init__(capacity)
        self._heap: List[tuple] = []

    def _push(self, node):
        heapq.heappush(
            self._heap, (node.frequency, node.last_accessed_timestamp, node.url)
        )
        if len(self._heap) > 8 * self.capacity + 64:      # drop stale entries
            self._heap = [
                (n.frequency, n.last_accessed_timestamp, n.url) for n in self.map.nodes()
            ]
            heapq.heapify(self._heap)

    def _on_admit(self, node):
        self._push(node)

    def _on_hit(self, node, tick):
        node.frequency += 1
        node.last_accessed_timestamp = tick
        self._push(node)

    def _on_remove(self, node):
        pass                                              # lazy deletion

    def _pick_victim(self, protect):
        held, victim = [], None
        while self._heap:
            entry = heapq.heappop(self._heap)
            freq, stamp, url = entry
            node = self.map.get(url)
            if node is None or node.frequency != freq or node.last_accessed_timestamp != stamp:
                continue                                  # stale entry
            if protect is not None and url == protect:
                held.append(entry)
                continue
            victim = node
            break
        for entry in held:
            heapq.heappush(self._heap, entry)
        return victim


# ---------------------------------------------------------------------------
# Predictive wrapper: demand caching + prefetching the predicted next pages
# ---------------------------------------------------------------------------
class PredictiveCache:
    def __init__(self, base: BaseCache, predictor, k: int = 2):
        self.base = base
        self.predictor = predictor
        # never prefetch more pages than fit next to the page just requested
        self.k = max(0, min(k, base.capacity - 1))
        self.name = f"Predictive-{base.name}"
        self._tick = 0

    def step(self, key: str) -> bool:
        self._tick += 1
        hit = self.base.request(key, self._tick)
        self.predictor.observe(key)                       # learn AFTER serving
        if self.k:
            predictions = self.predictor.predict_top_k(self.k)
            for page in reversed(predictions):            # best page ends up newest
                if page != key:
                    self.base.prefetch(page, self._tick, protect=key)
        return hit

    def summary(self) -> dict:
        result = self.base.summary()
        result["policy"] = self.name
        return result


# ---------------------------------------------------------------------------
# Belady's OPT (offline): evict the page whose next use is farthest away
# ---------------------------------------------------------------------------
def simulate_optimal(keys: List[str], capacity: int) -> dict:
    if capacity < 1:
        raise ValueError("capacity must be >= 1")
    n = len(keys)
    never = n + 1
    next_use = [never] * n
    last_seen = {}
    for i in range(n - 1, -1, -1):
        next_use[i] = last_seen.get(keys[i], never)
        last_seen[keys[i]] = i

    cached = {}                    # key -> index of its next use
    heap = []                      # (-next_use, key), lazily validated
    hits = misses = evictions = 0
    for i, key in enumerate(keys):
        if key in cached:
            hits += 1
        else:
            misses += 1
            if len(cached) >= capacity:
                while heap:
                    neg, victim = heapq.heappop(heap)
                    if cached.get(victim) == -neg:
                        del cached[victim]
                        evictions += 1
                        break
        cached[key] = next_use[i]
        heapq.heappush(heap, (-next_use[i], key))
    total = hits + misses
    return {
        "policy": "OPT (offline bound)",
        "capacity": capacity,
        "requests": total,
        "hits": hits,
        "misses": misses,
        "hit_ratio": round(hits / total * 100, 2) if total else 0.0,
        "evictions": evictions,
        "prefetch_issued": 0,
        "prefetch_useful": 0,
        "prefetch_wasted": 0,
        "prefetch_precision": 0.0,
    }
