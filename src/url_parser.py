import re
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlsplit

DEFAULT_DOMAIN = "local"
_DEFAULT_PORTS = (80, 443)


@dataclass(frozen=True)
class ParsedURL:
    scheme: str
    domain: str
    path: str

    @property
    def key(self) -> str:
        """Canonical key used everywhere in the simulator: domain + path."""
        return f"{self.domain}{self.path}"


def _clean_path(path: str) -> str:
    path = re.sub(r"/{2,}", "/", path or "/")
    if not path.startswith("/"):
        path = "/" + path
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/") or "/"
    return path


def parse_url(raw, keep_query: bool = False) -> Optional[ParsedURL]:
    """Parse and canonicalise one request. Returns None for invalid input."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or any(ch.isspace() for ch in text):
        return None

    if text.startswith("/") and not text.startswith("//"):
        # legacy path-only request from the v1 workloads
        split = urlsplit(text)
        scheme, domain = "", DEFAULT_DOMAIN
    else:
        if "://" not in text and not text.startswith("//"):
            text = "//" + text                    # "github.com/x" -> has a host
        try:
            split = urlsplit(text)
            host = split.hostname                 # already lower-case, no port
            port = split.port
        except ValueError:
            return None
        if not host:
            return None
        scheme = split.scheme.lower()
        domain = host[4:] if host.startswith("www.") else host
        if not domain:
            return None
        if port is not None and port not in _DEFAULT_PORTS:
            domain = f"{domain}:{port}"

    path = _clean_path(split.path)
    if keep_query and split.query:
        path = f"{path}?{split.query}"
    return ParsedURL(scheme, domain, path)


def canonical_key(raw, keep_query: bool = False) -> Optional[str]:
    parsed = parse_url(raw, keep_query)
    return parsed.key if parsed else None


def domain_of(key: str) -> str:
    """Domain part of a canonical key ('github.com/a/b' -> 'github.com')."""
    return key.split("/", 1)[0]


def path_of(key: str) -> str:
    """Path part of a canonical key ('github.com/a/b' -> '/a/b')."""
    head, sep, tail = key.partition("/")
    return "/" + tail if sep else "/"
