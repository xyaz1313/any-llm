"""Unit tests for the gateway's Bearer-token extraction.

These tests exercise ``_extract_bearer_token`` directly — a pure function over
``Request.headers`` and ``Request.state`` — so they cover all precedence and
malformed-input branches without needing the full FastAPI stack or a database.
"""

import logging
from datetime import UTC, datetime

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from any_llm.gateway.api.deps import _extract_bearer_token, has_legacy_header
from any_llm.gateway.core.config import (
    API_KEY_HEADER,
    DEPRECATION_DATE,
    LEGACY_API_KEY_HEADER,
    GatewayConfig,
)


def _make_request(headers: dict[str, str]) -> Request:
    """Build a minimal ASGI ``Request`` with the provided headers."""
    scope: dict[str, object] = {
        "type": "http",
        "method": "POST",
        "path": "/",
        "query_string": b"",
        "headers": [(name.lower().encode("latin-1"), value.encode("latin-1")) for name, value in headers.items()],
        "state": {},
    }
    return Request(scope)


@pytest.fixture
def config() -> GatewayConfig:
    """A minimal config object; ``_extract_bearer_token`` does not read fields from it."""
    return GatewayConfig(master_key="test-master-key", auto_migrate=False)


def test_canonical_header_returns_token(config: GatewayConfig) -> None:
    request = _make_request({API_KEY_HEADER: "Bearer token-canonical"})

    token = _extract_bearer_token(request, config)

    assert token == "token-canonical"
    assert has_legacy_header(request) is False


def test_legacy_header_returns_token_and_sets_flag(
    config: GatewayConfig, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from any_llm.logging import logger as any_llm_logger

    monkeypatch.setattr(any_llm_logger, "propagate", True)

    request = _make_request({LEGACY_API_KEY_HEADER: "Bearer token-legacy"})

    with caplog.at_level(logging.WARNING, logger="any_llm"):
        token = _extract_bearer_token(request, config)

    assert token == "token-legacy"
    assert has_legacy_header(request) is True
    assert any(
        LEGACY_API_KEY_HEADER in record.message and "deprecated" in record.message.lower()
        for record in caplog.records
    )


def test_authorization_header_returns_token(config: GatewayConfig) -> None:
    request = _make_request({"Authorization": "Bearer token-auth"})

    token = _extract_bearer_token(request, config)

    assert token == "token-auth"
    assert has_legacy_header(request) is False


def test_x_api_key_returns_raw_key(config: GatewayConfig) -> None:
    request = _make_request({"x-api-key": "raw-anthropic-key"})

    token = _extract_bearer_token(request, config)

    assert token == "raw-anthropic-key"
    assert has_legacy_header(request) is False


def test_canonical_takes_precedence_over_legacy(config: GatewayConfig) -> None:
    request = _make_request(
        {
            API_KEY_HEADER: "Bearer canonical-wins",
            LEGACY_API_KEY_HEADER: "Bearer legacy-loses",
        }
    )

    token = _extract_bearer_token(request, config)

    assert token == "canonical-wins"
    assert has_legacy_header(request) is False


def test_legacy_takes_precedence_over_authorization(config: GatewayConfig) -> None:
    request = _make_request(
        {
            LEGACY_API_KEY_HEADER: "Bearer legacy-wins",
            "Authorization": "Bearer authorization-loses",
        }
    )

    token = _extract_bearer_token(request, config)

    assert token == "legacy-wins"
    assert has_legacy_header(request) is True


def test_authorization_takes_precedence_over_x_api_key(config: GatewayConfig) -> None:
    request = _make_request(
        {
            "Authorization": "Bearer authorization-wins",
            "x-api-key": "x-api-key-loses",
        }
    )

    token = _extract_bearer_token(request, config)

    assert token == "authorization-wins"


def test_canonical_takes_precedence_over_x_api_key(config: GatewayConfig) -> None:
    request = _make_request(
        {
            API_KEY_HEADER: "Bearer canonical-wins",
            "x-api-key": "x-api-key-loses",
        }
    )

    token = _extract_bearer_token(request, config)

    assert token == "canonical-wins"


def test_malformed_canonical_header_raises_401(config: GatewayConfig) -> None:
    request = _make_request({API_KEY_HEADER: "NotBearer token-bad"})

    with pytest.raises(HTTPException) as exc_info:
        _extract_bearer_token(request, config)

    assert exc_info.value.status_code == 401
    assert "Bearer" in exc_info.value.detail
    assert has_legacy_header(request) is False


def test_malformed_legacy_header_raises_401_but_still_flags_deprecation(
    config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Malformed legacy credentials still flag deprecation so clients on the old header see the sunset."""
    from any_llm.logging import logger as any_llm_logger

    monkeypatch.setattr(any_llm_logger, "propagate", True)

    request = _make_request({LEGACY_API_KEY_HEADER: "NotBearer token-bad"})

    with pytest.raises(HTTPException) as exc_info:
        _extract_bearer_token(request, config)

    assert exc_info.value.status_code == 401
    assert has_legacy_header(request) is True


def test_malformed_authorization_header_raises_401(config: GatewayConfig) -> None:
    request = _make_request({"Authorization": "Basic abc123"})

    with pytest.raises(HTTPException) as exc_info:
        _extract_bearer_token(request, config)

    assert exc_info.value.status_code == 401


def test_missing_credentials_raises_401(config: GatewayConfig) -> None:
    request = _make_request({})

    with pytest.raises(HTTPException) as exc_info:
        _extract_bearer_token(request, config)

    assert exc_info.value.status_code == 401
    assert API_KEY_HEADER in exc_info.value.detail


def test_deprecation_date_matches_documented_instant() -> None:
    """DEPRECATION_DATE must parse to 2026-04-14T00:00:00Z as documented in config.py."""
    assert DEPRECATION_DATE.startswith("@"), "RFC 9745 requires Structured Fields Date syntax ('@<epoch>')"
    epoch = int(DEPRECATION_DATE.removeprefix("@"))
    assert datetime.fromtimestamp(epoch, tz=UTC) == datetime(2026, 4, 14, 0, 0, 0, tzinfo=UTC)


def test_empty_canonical_header_falls_through_to_legacy(config: GatewayConfig) -> None:
    """An empty string in the canonical header is treated as absent."""
    request = _make_request(
        {
            API_KEY_HEADER: "",
            LEGACY_API_KEY_HEADER: "Bearer legacy-used",
        }
    )

    token = _extract_bearer_token(request, config)

    assert token == "legacy-used"
    assert has_legacy_header(request) is True
