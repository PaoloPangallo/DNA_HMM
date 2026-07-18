from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).parents[1]
sys.path.insert(0, str(BACKEND_DIR / "src"))

from genomehmm.api import create_app  # noqa: E402
from genomehmm.data import DatasetRepository  # noqa: E402


DATA_DIR = Path(__file__).parents[2] / "data"


@pytest.fixture(scope="module")
def repository() -> DatasetRepository:
    return DatasetRepository(DATA_DIR)


@pytest.fixture(scope="module")
def api_client() -> Iterator[TestClient]:
    with TestClient(create_app(DATA_DIR)) as client:
        yield client
