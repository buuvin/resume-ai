import pytest


@pytest.fixture(autouse=True)
def _no_openrouter_key(monkeypatch):
    """Fail-soft by default: no test may reach the network."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
