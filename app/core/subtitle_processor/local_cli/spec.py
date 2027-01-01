"""URI and specification helpers for local CLI translation backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
from urllib.parse import parse_qs, urlencode, urlparse

LOCAL_CLI_SCHEME = "local-cli"
SUPPORTED_CLI_DRIVERS = ("agy", "codex", "claude")

DRIVER_LABELS = {
    "agy": "Antigravity CLI (agy)",
    "codex": "Codex CLI (codex)",
    "claude": "Claude Code CLI (claude)",
}


@dataclass(frozen=True)
class LocalCLISpec:
    driver: str
    executable: str = ""
    effort: str = ""

    @property
    def label(self) -> str:
        return DRIVER_LABELS.get(self.driver, self.driver)


def is_local_cli_url(url: Optional[str]) -> bool:
    raw = (url or "").strip().lower()
    return raw.startswith(f"{LOCAL_CLI_SCHEME}://")


def configured_model(base_url: str, model: Optional[str], fallback: str = "") -> str:
    """An omitted CLI model delegates to the driver's own default."""
    name = (model or "").strip()
    return name if is_local_cli_url(base_url) else name or fallback


def build_local_cli_url(
    driver: str,
    *,
    executable: str = "",
    effort: str = "",
) -> str:
    norm_driver = (driver or "").strip().lower()
    if norm_driver not in SUPPORTED_CLI_DRIVERS:
        raise ValueError(f"不支持的本地 CLI 驱动：{driver}（可选：{', '.join(SUPPORTED_CLI_DRIVERS)}）")
    params = {}
    exe = (executable or "").strip()
    eff = (effort or "").strip().lower()
    if exe:
        params["exe"] = exe
    if eff:
        params["effort"] = eff
    base = f"{LOCAL_CLI_SCHEME}://{norm_driver}"
    return f"{base}?{urlencode(params)}" if params else base


def parse_local_cli_url(url: str) -> LocalCLISpec:
    raw = (url or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme.lower() != LOCAL_CLI_SCHEME:
        raise ValueError(f"不是有效的本地 CLI 地址：{url}")
    driver = (parsed.hostname or "").strip().lower()
    if driver not in SUPPORTED_CLI_DRIVERS:
        raise ValueError(f"不支持的本地 CLI 驱动：{driver or '<empty>'}")
    query = parse_qs(parsed.query, keep_blank_values=False)
    executable = (query.get("exe", [""])[0] or "").strip()
    effort = (query.get("effort", [""])[0] or "").strip().lower()
    return LocalCLISpec(driver=driver, executable=executable, effort=effort)


def local_cli_provider_id(url: str) -> str:
    """Return a path-independent provider identity for cache & rate-limit isolation."""
    spec = parse_local_cli_url(url)
    if spec.effort:
        return f"{LOCAL_CLI_SCHEME}://{spec.driver}?effort={spec.effort}"
    return f"{LOCAL_CLI_SCHEME}://{spec.driver}"
