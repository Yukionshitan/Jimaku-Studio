"""Typed failure hierarchy for local CLI agent translation drivers."""

from __future__ import annotations

from typing import Optional


class LocalCLIError(RuntimeError):
    """Base error for local CLI translation backends."""

    def __init__(self, message: str, *, driver: str = "", detail: str = ""):
        super().__init__(message)
        self.driver = driver
        self.detail = detail


class LocalCLIUnavailableError(LocalCLIError):
    """Non-retryable setup error: missing binary, not logged in, or unsupported model."""


class LocalCLIQuotaError(LocalCLIError):
    """Non-retryable subscription quota / usage limit exhaustion."""

    def __init__(
        self,
        message: str,
        *,
        driver: str = "",
        detail: str = "",
        resets_at: Optional[str] = None,
    ):
        super().__init__(message, driver=driver, detail=detail)
        self.resets_at = resets_at


class LocalCLITimeoutError(LocalCLIError):
    """Retryable per-request wall-clock timeout."""


class LocalCLITransientError(LocalCLIError):
    """Retryable transient subprocess/network/parse error."""

    def __init__(
        self,
        message: str,
        *,
        driver: str = "",
        detail: str = "",
        status_code: Optional[int] = None,
    ):
        super().__init__(message, driver=driver, detail=detail)
        self.status_code = status_code
