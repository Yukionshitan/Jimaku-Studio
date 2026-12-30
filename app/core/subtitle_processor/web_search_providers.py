"""Search returns links only. Fetch public pages separately, without API credentials."""
from __future__ import annotations

import codecs
import ipaddress
import json
import re
import socket
import time
from dataclasses import dataclass, field
from html.parser import HTMLParser
from urllib.parse import urlencode, urljoin, urlsplit

import certifi
import urllib3

MAX_BYTES = 1_048_576


@dataclass(frozen=True)
class SearchSettings:
    provider: str = "manual"
    endpoint: str = ""
    key: str = field(default="", repr=False)
    domains: tuple[str, ...] = ()
    automatic: bool = False

    @classmethod
    def configured(cls):
        from app.common.config import cfg
        provider = cfg.web_search_provider.value
        key = {"tavily": cfg.web_tavily_key.value, "brave": cfg.web_brave_key.value}.get(provider, "")
        domains = tuple(x.lower().rstrip(".") for x in re.split(r"[,，\s]+", cfg.web_official_domains.value) if x)
        return cls(provider, cfg.web_searxng_endpoint.value.strip(), key.strip(), domains,
                   bool(cfg.web_research_enabled.value))

    @property
    def searchable(self):
        return bool((self.provider == "searxng" and self.endpoint)
                    or (self.provider in ("brave", "tavily") and self.key))


@dataclass(frozen=True)
class Page:
    url: str
    title: str
    text: str


def http_url(url):
    try:
        parts = urlsplit(url)
        return bool(parts.scheme in ("http", "https") and parts.hostname and parts.username is None
                    and not any(c in url for c in "\r\n\t\\") and (parts.port or parts.port is None))
    except (TypeError, ValueError):
        return False


def _pool(url, timeout):
    if not http_url(url):
        raise ValueError("仅支持公开的 HTTP(S) 网页")
    parts = urlsplit(url)
    host = parts.hostname.encode("idna").decode("ascii").rstrip(".")
    tls = parts.scheme == "https"
    port = parts.port or (443 if tls else 80)
    if "%" in host or not host:
        raise ValueError("无效域名")
    ips = [ipaddress.ip_address(a[4][0]) for a in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]
    if not ips or any(not ip.is_global or ip.is_multicast or ip.is_reserved or
                      (ip.version == 6 and (ip.ipv4_mapped or ip.sixtofour or ip.teredo))
                      for ip in ips):
        raise ValueError("禁止访问本地或非公网地址")
    # Connect to a checked IP, preserving the hostname for SNI and certificate checks.
    address = str(min(ips, key=lambda ip: ip.version))
    name = f"[{host}]" if ":" in host else host
    authority = f"{name}:{port}" if parts.port else name
    opts = dict(timeout=urllib3.Timeout(total=timeout, connect=min(timeout, 4), read=min(timeout, 5)),
                retries=False)
    if tls:
        pool = urllib3.HTTPSConnectionPool(address, port, server_hostname=host, assert_hostname=host,
                                          cert_reqs="CERT_REQUIRED", ca_certs=certifi.where(), **opts)
    else:
        pool = urllib3.HTTPConnectionPool(address, port, **opts)
    return pool, authority


def _request(url, *, headers=None, payload=None, api=False, deadline=None):
    limit = min(deadline or float("inf"), time.monotonic() + 10)
    for _ in range(4):
        remaining = limit - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        pool, authority = _pool(url, remaining)
        with pool:
            parts = urlsplit(url)
            path = (parts.path or "/") + ("?" + parts.query if parts.query else "")
            req_headers = {"Host": authority, "User-Agent": "JimakuStudio/1.0",
                           "Accept-Encoding": "identity", **(headers or {})}
            with pool.urlopen("POST" if payload else "GET", path, headers=req_headers, body=payload,
                              redirect=False, preload_content=False, retries=False, decode_content=False) as resp:
                if not api and resp.status in (301, 302, 303, 307, 308) and resp.headers.get("Location"):
                    url = urljoin(url, resp.headers["Location"])
                    continue
                encoding_hdr = (resp.headers.get("Content-Encoding") or "identity").strip().lower()
                if resp.status != 200 or encoding_hdr != "identity":
                    raise ValueError(f"网页请求失败 HTTP {resp.status}")
                content_length = (resp.headers.get("Content-Length") or "").strip()
                if content_length and int(content_length) > MAX_BYTES:
                    raise ValueError("正文过大")
                raw = bytearray()
                for chunk in resp.stream(16384, decode_content=False):
                    if time.monotonic() >= limit:
                        raise TimeoutError
                    raw.extend(chunk)
                    if len(raw) > MAX_BYTES:
                        raise ValueError("正文过大")
                return url, resp.headers.get("Content-Type", ""), bytes(raw)
    raise ValueError("跳转过多")


def search_links(query: str, settings: SearchSettings, *, deadline=None):
    if not query.strip() or not settings.searchable:
        return []
    headers, payload = {}, None
    if settings.provider == "searxng":
        base = settings.endpoint.rstrip("/")
        if not base.endswith("/search"):
            base += "/search"
        url = base + "?" + urlencode({"q": query, "format": "json"})
    elif settings.provider == "tavily":
        url = "https://api.tavily.com/search"
        headers = {"Authorization": "Bearer " + settings.key, "Content-Type": "application/json"}
        payload = json.dumps({"query": query, "max_results": 5, "search_depth": "basic"}).encode()
    else:
        url = "https://api.search.brave.com/res/v1/web/search?" + urlencode({"q": query, "count": 5})
        headers = {"X-Subscription-Token": settings.key, "Accept": "application/json"}
    _, _, raw = _request(url, headers=headers, payload=payload, api=True, deadline=deadline)
    items = json.loads(raw)
    results = items.get("web", items).get("results", [])
    return list(dict.fromkeys(x["url"] for x in results if isinstance(x, dict) and http_url(x.get("url", ""))))[:5]


class _Article(HTMLParser):
    skip_tags = {"script", "style", "noscript", "svg", "nav", "footer", "iframe", "template"}
    blocks = {"article", "br", "div", "h1", "h2", "h3", "p", "li", "tr", "section", "dt", "dd"}

    def __init__(self):
        super().__init__()
        self.parts = []
        self.title = []
        self.hidden = 0
        self.in_title = False
        self.ruby_part = ""
        self.reading = []

    def handle_starttag(self, tag, attrs):
        if tag in self.skip_tags:
            self.hidden += 1
        if self.hidden:
            return
        if tag == "title":
            self.in_title = True
        # HTML permits omitted </rp> and </rt>. Keep the written name
        # contiguous even when each kanji has its own pronunciation.
        if tag in ("rp", "rt", "rb", "ruby"):
            self.ruby_part = tag
        if tag == "meta":
            a = dict(attrs)
            if a.get("name") == "description" or a.get("property") == "og:description":
                self.parts.extend([a.get("content") or "", "\n"])
        if tag in self.blocks:
            self.parts.append("\n")
        if tag in ("td", "th"):
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in self.skip_tags:
            self.hidden = max(0, self.hidden - 1)
        if tag == "title":
            self.in_title = False
        if not self.hidden and tag in ("rt", "rp", "ruby"):
            self.ruby_part = ""
            if tag == "ruby" and self.reading:
                self.parts.append("（" + "".join(self.reading) + "）")
                self.reading.clear()
        if tag in self.blocks and not self.hidden:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.hidden or self.ruby_part == "rp":
            return
        if self.ruby_part == "rt":
            self.reading.append(data.strip())
        else:
            (self.title if self.in_title else self.parts).append(re.sub(r"\s+", " ", data))


def fetch_page(url, *, deadline=None) -> Page:
    final, mime, raw = _request(url, deadline=deadline)
    if mime and mime.split(";")[0].lower().strip() not in ("text/html", "text/plain", "application/xhtml+xml"):
        raise ValueError("仅支持 HTML 或纯文本网页")
    charset = re.search(r"""charset\s*=\s*["']?([\w.-]+)""", mime + " " + raw[:2048].decode("ascii", "ignore"), re.I)
    try:
        encoding = codecs.lookup(charset[1] if charset else "utf-8").name
    except LookupError:
        encoding = "utf-8"
    if encoding not in ("utf-8", "cp932", "shift_jis", "euc_jp", "gbk", "gb18030", "big5", "iso8859-1"):
        encoding = "utf-8"
    parser = _Article()
    parser.feed(raw.decode(encoding, "replace"))
    parser.close()
    lines = dict.fromkeys(x.strip() for x in "".join(parser.parts).splitlines() if x.strip())
    return Page(final, "".join(parser.title).strip()[:180], "\n".join(lines)[:24000])
