"""End-to-end tests for the canonical ``AnyLLM-Key`` header and legacy deprecation.

Precedence and malformed-input branches are unit-tested in
``tests/unit/test_extract_bearer_token.py``; this module focuses on behaviour that
only emerges through the full middleware stack: response-header propagation, CORS
allow-listing, ``Vary`` caching hints, and the virtual-API-key auth path.
"""

import logging

import pytest
from fastapi.testclient import TestClient

from any_llm.gateway.core.config import (
    API_KEY_HEADER,
    DEPRECATION_DATE,
    DEPRECATION_SUNSET_DATE,
    LEGACY_API_KEY_HEADER,
    GatewayConfig,
)


def test_canonical_header_is_anyllm_key() -> None:
    """The canonical header constant must be the RFC 6648-compliant name."""
    assert API_KEY_HEADER == "AnyLLM-Key"
    assert LEGACY_API_KEY_HEADER == "X-AnyLLM-Key"


def test_canonical_header_accepted(client: TestClient, test_config: GatewayConfig) -> None:
    """Requests using the canonical header succeed and carry no deprecation signals."""
    response = client.post(
        "/v1/keys",
        json={"key_name": "canonical-header-test"},
        headers={API_KEY_HEADER: f"Bearer {test_config.master_key}"},
    )

    assert response.status_code == 200
    assert response.json()["key_name"] == "canonical-header-test"
    assert "Deprecation" not in response.headers
    assert "Sunset" not in response.headers


def test_legacy_header_emits_deprecation_and_sunset(client: TestClient, test_config: GatewayConfig) -> None:
    """Legacy header authenticates but triggers Deprecation/Sunset response headers."""
    response = client.post(
        "/v1/keys",
        json={"key_name": "legacy-signal-test"},
        headers={LEGACY_API_KEY_HEADER: f"Bearer {test_config.master_key}"},
    )

    assert response.status_code == 200
    assert response.headers.get("Deprecation") == DEPRECATION_DATE
    assert response.headers.get("Sunset") == DEPRECATION_SUNSET_DATE


def test_legacy_header_logs_deprecation_warning(
    client: TestClient,
    test_config: GatewayConfig,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Using the legacy header emits a deprecation warning to the gateway log."""
    from any_llm.logging import logger as any_llm_logger

    # The any_llm logger disables propagation by default; enable so caplog can observe records.
    monkeypatch.setattr(any_llm_logger, "propagate", True)

    with caplog.at_level(logging.WARNING, logger="any_llm"):
        response = client.post(
            "/v1/keys",
            json={"key_name": "legacy-log-test"},
            headers={LEGACY_API_KEY_HEADER: f"Bearer {test_config.master_key}"},
        )

    assert response.status_code == 200
    assert any(
        LEGACY_API_KEY_HEADER in record.message and "deprecated" in record.message.lower()
        for record in caplog.records
    )


def test_virtual_api_key_with_canonical_header(
    client: TestClient, api_key_header: dict[str, str]
) -> None:
    """A virtual API key authenticates on the canonical header without deprecation signals."""
    response = client.get("/v1/models", headers=api_key_header)

    assert response.status_code == 200
    assert "Deprecation" not in response.headers
    assert "Sunset" not in response.headers


def test_virtual_api_key_with_legacy_header_emits_deprecation(client: TestClient, api_key_obj: dict[str, str]) -> None:
    """Virtual API keys sent via the legacy header still authenticate but surface deprecation."""
    response = client.get(
        "/v1/models",
        headers={LEGACY_API_KEY_HEADER: f"Bearer {api_key_obj['key']}"},
    )

    assert response.status_code == 200
    assert response.headers.get("Deprecation") == DEPRECATION_DATE
    assert response.headers.get("Sunset") == DEPRECATION_SUNSET_DATE


def test_authenticated_response_vary_includes_new_headers(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    """Authenticated responses advertise Vary on both Authorization and the gateway headers."""
    response = client.get("/v1/keys", headers=master_key_header)

    assert response.status_code == 200
    vary = response.headers.get("Vary", "")
    assert "Authorization" in vary
    assert API_KEY_HEADER in vary
    assert LEGACY_API_KEY_HEADER in vary


def test_canonical_header_added_to_cors_allowlist(postgres_url: str) -> None:
    """The canonical AnyLLM-Key header must be included in the CORS allow-list."""
    from any_llm.gateway.main import create_app

    config = GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        host="127.0.0.1",
        port=8000,
        cors_allow_origins=["https://trusted.com"],
    )
    app = create_app(config)

    with TestClient(app) as test_client:
        response = test_client.options(
            "/v1/keys",
            headers={
                "Origin": "https://trusted.com",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": API_KEY_HEADER,
            },
        )
        assert response.status_code == 200
        allowed = response.headers.get("access-control-allow-headers", "").lower()
        assert API_KEY_HEADER.lower() in allowed
        assert LEGACY_API_KEY_HEADER.lower() in allowed
