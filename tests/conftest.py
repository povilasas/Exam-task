import pytest
from src import config as C


@pytest.fixture(autouse=True)
def _tmp_results(tmp_path, monkeypatch):
    """Keep test logs out of the real results/ folder."""
    monkeypatch.setattr(C, "RESULTS", tmp_path)
