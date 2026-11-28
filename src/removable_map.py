from typing import Optional

from cache_map import CustomHashMap
from priority_heap import CacheNode


class RemovableHashMap(CustomHashMap):
    def remove(self, url: str) -> Optional[CacheNode]:
        """Delete and return the node for `url` (None if it is not stored)."""
        if not self._is_valid_url(url):
            return None
        bucket = self.buckets[self._bucket_index(url)]
        for position, node in enumerate(bucket):
            if node.url == url:
                del bucket[position]
                self._size -= 1
                return node
        return None
