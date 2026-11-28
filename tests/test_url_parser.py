"""Tests for src/url_parser.py (domain-aware canonicalisation)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from url_parser import (DEFAULT_DOMAIN, ParsedURL, canonical_key, domain_of,  # noqa: E402
                        parse_url, path_of)


@pytest.mark.parametrize("raw", [
    "https://github.com/user/repo",
    "HTTPS://www.GitHub.com:443/user/repo/?tab=issues#top",
    "http://github.com/user/repo/",
    "github.com/user/repo",
    "//www.github.com//user//repo",
    "  https://GITHUB.COM/user/repo  ",
])
def test_messy_variants_share_one_key(raw):
    assert canonical_key(raw) == "github.com/user/repo"


def test_path_stays_case_sensitive_but_domain_does_not():
    assert canonical_key("https://X.com/Abc") == "x.com/Abc"
    assert canonical_key("https://x.com/Abc") != canonical_key("https://x.com/abc")


def test_legacy_path_only_requests_get_default_domain():
    parsed = parse_url("/home")
    assert parsed == ParsedURL("", DEFAULT_DOMAIN, "/home")
    assert canonical_key("/page7") == "local/page7"


def test_root_and_bare_domain():
    assert canonical_key("https://google.com") == "google.com/"
    assert canonical_key("google.com") == "google.com/"
    assert canonical_key("https://google.com/") == "google.com/"


def test_ports():
    assert canonical_key("http://a.com:8080/x") == "a.com:8080/x"
    assert canonical_key("http://a.com:80/x") == "a.com/x"
    assert canonical_key("https://a.com:443/x") == "a.com/x"


def test_query_is_dropped_unless_requested():
    assert canonical_key("https://a.com/p?tab=1") == "a.com/p"
    assert canonical_key("https://a.com/p?tab=1", keep_query=True) == "a.com/p?tab=1"


@pytest.mark.parametrize("bad", [None, "", "   ", 42, 4.5, b"/home", ["/a"],
                                 "a b.com", "http://", "www.", "/a\tb"])
def test_invalid_input_returns_none(bad):
    assert parse_url(bad) is None
    assert canonical_key(bad) is None


def test_domain_and_path_helpers():
    assert domain_of("github.com/a/b") == "github.com"
    assert path_of("github.com/a/b") == "/a/b"
    assert path_of("github.com") == "/"
    assert domain_of("a.com:8080/x") == "a.com:8080"


def test_key_property_matches_helpers():
    parsed = parse_url("https://www.example.org/docs/intro/")
    assert parsed.key == "example.org/docs/intro"
    assert domain_of(parsed.key) == parsed.domain
    assert path_of(parsed.key) == parsed.path
