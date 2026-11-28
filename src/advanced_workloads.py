import random

# Which sites users tend to visit after leaving a site (weights).
DOMAIN_FLOW = {
    "google.com":          {"github.com": 3, "stackoverflow.com": 3, "wikipedia.org": 2,
                            "youtube.com": 2, "news.example.com": 1},
    "github.com":          {"stackoverflow.com": 4, "google.com": 2, "wikipedia.org": 1},
    "stackoverflow.com":   {"github.com": 4, "google.com": 3, "youtube.com": 1},
    "youtube.com":         {"google.com": 3, "news.example.com": 2, "shop.example.com": 1},
    "wikipedia.org":       {"google.com": 3, "news.example.com": 2, "stackoverflow.com": 1},
    "news.example.com":    {"google.com": 3, "youtube.com": 2, "shop.example.com": 2},
    "shop.example.com":    {"mail.example.com": 3, "google.com": 2, "news.example.com": 1},
    "mail.example.com":    {"google.com": 4, "shop.example.com": 2, "github.com": 1},
}
SITE_DOMAINS = list(DOMAIN_FLOW)


def _site_pages(count):
    return ["/"] + [f"/section{i}" for i in range(1, count)]


def _zipf_weights(count, exponent=1.2):
    return [1.0 / (rank ** exponent) for rank in range(1, count + 1)]


def _build_links(rng, pages, fan_out=3):
    """For every page, a few pages it links to (the first link is the likeliest)."""
    links = {}
    for page in pages:
        others = [p for p in pages if p != page]
        targets = rng.sample(others, min(fan_out, len(others)))
        links[page] = (targets, [5, 3, 2][: len(targets)])
    return links


def _decorate(rng, scheme, domain, page, noise):
    """Optionally turn a clean URL into a messy-but-equivalent one."""
    if noise > 0 and rng.random() < noise:
        variant = rng.choice(["www", "query", "slash", "upper", "http"])
        if variant == "www":
            domain = "www." + domain
        elif variant == "query":
            page = page + "?utm_source=ad&session=" + str(rng.randint(1, 999))
        elif variant == "slash" and page != "/":
            page = page + "/"
        elif variant == "upper":
            domain = domain.upper()
        elif variant == "http":
            scheme = "http"
    return f"{scheme}://{domain}{page}"


def generate_browsing_sessions(length=10000, seed=42, pages_per_domain=12,
                               stay_prob=0.75, link_prob=0.7, noise=0.0):
    rng = random.Random(seed)
    noise_rng = random.Random(seed + 1)   # separate stream: noise never changes the walk
    pages = _site_pages(pages_per_domain)
    weights = _zipf_weights(pages_per_domain)
    links = {domain: _build_links(rng, pages) for domain in SITE_DOMAINS}

    domain = rng.choice(SITE_DOMAINS)
    page = rng.choices(pages, weights=weights)[0]
    urls = []
    for _ in range(length):
        urls.append(_decorate(noise_rng, "https", domain, page, noise))
        if rng.random() < stay_prob:
            if rng.random() < link_prob:
                targets, link_weights = links[domain][page]
                page = rng.choices(targets, weights=link_weights)[0]
            else:
                page = rng.choices(pages, weights=weights)[0]
        else:
            flow = DOMAIN_FLOW[domain]
            domain = rng.choices(list(flow), weights=list(flow.values()))[0]
            page = rng.choices(pages, weights=weights)[0]
    return urls


def generate_noisy_sessions(length=10000, seed=42, noise=0.4):
    return generate_browsing_sessions(length=length, seed=seed, noise=noise)


def generate_domain_loop_traffic(length=10000, pattern=None):
    if pattern is None:
        pattern = [
            "https://github.com/repo",
            "https://stackoverflow.com/questions",
            "https://google.com/search",
            "https://youtube.com/watch",
        ]
    if not pattern:
        raise ValueError("pattern must contain at least one URL")
    return [pattern[i % len(pattern)] for i in range(length)]


def generate_ambiguous_loop_traffic(length=10000):
    """A page that appears twice per cycle, so the previous page alone is
    ambiguous (repo -> search OR repo -> questions) but the previous TWO pages
    are not. This is the traffic where order-2 prediction pays off."""
    pattern = [
        "https://github.com/repo",
        "https://google.com/search",
        "https://github.com/repo",
        "https://stackoverflow.com/questions",
    ]
    return [pattern[i % len(pattern)] for i in range(length)]


def generate_multi_domain_zipfian(length=10000, seed=42, exponent=1.2,
                                  pages_per_domain=10):
    rng = random.Random(seed)
    pages = _site_pages(pages_per_domain)
    domain_weights = _zipf_weights(len(SITE_DOMAINS), exponent)
    page_weights = _zipf_weights(pages_per_domain, exponent)
    chosen_domains = rng.choices(SITE_DOMAINS, weights=domain_weights, k=length)
    chosen_pages = rng.choices(pages, weights=page_weights, k=length)
    return [f"https://{d}{p}" for d, p in zip(chosen_domains, chosen_pages)]


def make_workload(name, length=10000, seed=42):
    """Build a named workload; used by the command-line tool."""
    builders = {
        "sessions": lambda: generate_browsing_sessions(length, seed),
        "noisy": lambda: generate_noisy_sessions(length, seed),
        "domain_loop": lambda: generate_domain_loop_traffic(length),
        "ambiguous_loop": lambda: generate_ambiguous_loop_traffic(length),
        "multi_zipf": lambda: generate_multi_domain_zipfian(length, seed),
    }
    if name not in builders:
        raise ValueError(f"unknown workload {name!r}; choose from {sorted(builders)}")
    return builders[name]()


WORKLOAD_NAMES = ("sessions", "noisy", "domain_loop", "ambiguous_loop", "multi_zipf")
