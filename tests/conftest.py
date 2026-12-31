"""Pytest fixtures for smolagents-gmicloud offline tests."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def clean_gmi_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent ambient GMI_* environment variables from affecting offline tests."""
    for name in ("GMI_API_KEY", "GMI_ORG_ID", "GMI_BASE_URL", "GMI_ROUTER_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
