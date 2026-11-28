from typing import Dict, List, Sequence


class TopKTracker:
    """Scores a ranked list of guesses against the real next page."""

    def __init__(self, k: int):
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = k
        self.total = 0
        self.hits_at_1 = 0
        self.hits_at_k = 0
        self._reciprocal_sum = 0.0

    def record(self, predictions: Sequence[str], actual: str) -> None:
        self.total += 1
        for rank, page in enumerate(predictions[: self.k], start=1):
            if page == actual:
                if rank == 1:
                    self.hits_at_1 += 1
                self.hits_at_k += 1
                self._reciprocal_sum += 1.0 / rank
                break

    def summary(self) -> dict:
        if self.total == 0:
            return {"top1_accuracy": 0.0, "topk_accuracy": 0.0, "mrr": 0.0}
        return {
            "top1_accuracy": round(self.hits_at_1 / self.total * 100, 2),
            "topk_accuracy": round(self.hits_at_k / self.total * 100, 2),
            "mrr": round(self._reciprocal_sum / self.total, 4),
        }


class WindowedAccuracy:
    """Accuracy of every completed block of `window` predictions."""

    def __init__(self, window: int):
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self._hits = 0
        self._count = 0
        self._curve: List[float] = []

    def record(self, hit: bool) -> None:
        self._hits += 1 if hit else 0
        self._count += 1
        if self._count == self.window:
            self._curve.append(round(self._hits / self.window * 100, 2))
            self._hits = 0
            self._count = 0

    def curve(self) -> List[float]:
        return list(self._curve)


class LevelStats:
    """For each prediction level: how often it supplied the top-1 guess."""

    def __init__(self):
        self.used: Dict[str, int] = {}
        self.correct: Dict[str, int] = {}

    def record(self, level: str, hit: bool) -> None:
        self.used[level] = self.used.get(level, 0) + 1
        if hit:
            self.correct[level] = self.correct.get(level, 0) + 1

    def summary(self) -> Dict[str, dict]:
        return {
            level: {
                "used": used,
                "correct": self.correct.get(level, 0),
                "accuracy": round(self.correct.get(level, 0) / used * 100, 2),
            }
            for level, used in sorted(self.used.items())
        }
