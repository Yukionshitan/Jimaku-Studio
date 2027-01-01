"""Local AI CLI translation transport (`agy`, `codex`, `claude`).

Provides an isolated, non-interactive subprocess transport compatible with the
existing OpenAI/TranslationClient interface without altering HTTP API behavior.
"""

from .client import (
    LocalCLITranslationClient,
    list_local_cli_models,
    probe_local_cli,
    test_local_cli_connection,
)
from .drivers import CLIProbeResult, CLIResponse, get_cli_driver
from .errors import (
    LocalCLIError,
    LocalCLIQuotaError,
    LocalCLITimeoutError,
    LocalCLITransientError,
    LocalCLIUnavailableError,
)
from .spec import (
    LOCAL_CLI_SCHEME,
    SUPPORTED_CLI_DRIVERS,
    LocalCLISpec,
    build_local_cli_url,
    is_local_cli_url,
    local_cli_provider_id,
    parse_local_cli_url,
)

__all__ = [
    "CLIProbeResult",
    "CLIResponse",
    "LOCAL_CLI_SCHEME",
    "LocalCLIError",
    "LocalCLIQuotaError",
    "LocalCLISpec",
    "LocalCLITimeoutError",
    "LocalCLITransientError",
    "LocalCLITranslationClient",
    "LocalCLIUnavailableError",
    "SUPPORTED_CLI_DRIVERS",
    "build_local_cli_url",
    "get_cli_driver",
    "is_local_cli_url",
    "local_cli_provider_id",
    "parse_local_cli_url",
    "probe_local_cli",
    "test_local_cli_connection",
]
