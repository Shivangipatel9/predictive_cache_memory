import heapq
from typing import Dict, List, Optional, Tuple

from cache_map import CustomHashMap
from metrics import get_top_k
from priority_heap import MaxHeap
from url_parser import domain_of


class FrequencyIndex:
    """Hash map + max heap pair: the v1 ACCESS step packaged as one object."""

    def __init__(self, num_buckets: int = 64):
        self.map = CustomHashMap(num_buckets=num_buckets)
        self.heap = MaxHeap()

    def access(self, key: str, tick: int) -> None:
        node = self.map.insert(key)
        is_new = node.heap_index == -1
        self.map.update_access(key, tick)
        if is_new:
            self.heap.raw_insert(node)
        self.heap.sift_up(node.heap_index)

    def top(self, k: int):
        return get_top_k(self.heap, k)

    def __len__(self) -> int:
        return len(self.map)


def _bump(table: dict, outer, inner) -> None:
    row = table.setdefault(outer, {})
    row[inner] = row.get(inner, 0) + 1


def _ranked(counts: Dict, n: int) -> list:
    """Keys with the highest counts first; ties broken alphabetically."""
    return heapq.nsmallest(n, counts, key=lambda item: (-counts[item], item))


class HierarchicalPredictor:
    def __init__(self, use_order2: bool = False, smoothing: float = 10.0):
        if smoothing <= 0:
            raise ValueError("smoothing must be positive")
        self.use_order2 = use_order2
        self.smoothing = smoothing
        self.global_index = FrequencyIndex(256)
        self.domain_index: Dict[str, FrequencyIndex] = {}
        self.domain_counts: Dict[str, int] = {}
        self.domain_transitions: Dict[str, Dict[str, int]] = {}
        self.path_transitions: Dict[str, Dict[str, int]] = {}
        self.order2_transitions: Dict[Tuple[str, str], Dict[str, int]] = {}
        self._tick = 0
        self._last: Optional[str] = None
        self._last2: Optional[str] = None

    # -- learning -----------------------------------------------------------
    @property
    def has_history(self) -> bool:
        return self._last is not None

    def observe(self, key: str) -> None:
        """Learn from one request that has already been scored."""
        self._tick += 1
        domain = domain_of(key)
        self.global_index.access(key, self._tick)
        if domain not in self.domain_index:
            self.domain_index[domain] = FrequencyIndex()
        self.domain_index[domain].access(key, self._tick)
        self.domain_counts[domain] = self.domain_counts.get(domain, 0) + 1

        if self._last is not None:
            _bump(self.domain_transitions, domain_of(self._last), domain)
            _bump(self.path_transitions, self._last, key)
            if self.use_order2 and self._last2 is not None:
                _bump(self.order2_transitions, (self._last2, self._last), key)
        self._last2, self._last = self._last, key

    # -- predicting -----------------------------------------------------------
    def predict_with_levels(self, k: int) -> List[Tuple[str, str]]:
        """Up to k (page, level) pairs, best first. Never modifies any state.

        `level` names the most specific evidence behind a page:
        order2 / path (seen after this context), domain (its site is a likely
        next site) or global (popular overall).
        """
        if k <= 0:
            return []
        if self._last is None:
            return [(node.url, "global") for node in self.global_index.top(k)]

        lam = self.smoothing
        total = self._tick
        last_domain = domain_of(self._last)
        domain_succ = self.domain_transitions.get(last_domain, {})
        n_domain = sum(domain_succ.values())
        succ1 = self.path_transitions.get(self._last, {})
        n1 = sum(succ1.values())
        succ2: Dict[str, int] = {}
        if self.use_order2 and self._last2 is not None:
            succ2 = self.order2_transitions.get((self._last2, self._last), {})
        n2 = sum(succ2.values())

        def domain_prob(domain: str) -> float:
            popularity = self.domain_counts.get(domain, 0) / total
            return (domain_succ.get(domain, 0) + lam * popularity) / (n_domain + lam)

        def base_prob(page: str) -> float:
            domain = domain_of(page)
            node = self.domain_index[domain].map.get(page)
            return domain_prob(domain) * node.frequency / self.domain_counts[domain]

        def prob(page: str) -> float:
            p = (succ1.get(page, 0) + lam * base_prob(page)) / (n1 + lam)
            if succ2:
                p = (succ2.get(page, 0) + lam * p) / (n2 + lam)
            return p

        # candidate pages: seen after this context, popular on likely next
        # sites, or popular overall
        candidates = set(succ2) | set(succ1)
        likely_domains = set(domain_succ)
        likely_domains.update(heapq.nlargest(k, self.domain_counts,
                                             key=lambda d: (self.domain_counts[d], d)))
        for domain in likely_domains:
            for node in self.domain_index[domain].top(k):
                candidates.add(node.url)
        for node in self.global_index.top(k):
            candidates.add(node.url)

        scored = {page: prob(page) for page in candidates}
        best = heapq.nsmallest(k, scored, key=lambda page: (-scored[page], page))

        results = []
        for page in best:
            if page in succ2:
                level = "order2"
            elif page in succ1:
                level = "path"
            elif domain_of(page) in domain_succ:
                level = "domain"
            else:
                level = "global"
            results.append((page, level))
        return results

    def predict_top_k(self, k: int) -> List[str]:
        return [page for page, _ in self.predict_with_levels(k)]

    def predict_next(self) -> Optional[str]:
        pages = self.predict_top_k(1)
        return pages[0] if pages else None

    def predict_domain(self) -> Optional[str]:
        """Most likely domain of the next request."""
        if self._last is not None:
            successors = self.domain_transitions.get(domain_of(self._last))
            if successors:
                return _ranked(successors, 1)[0]
        if self.domain_counts:
            return _ranked(self.domain_counts, 1)[0]
        return None
