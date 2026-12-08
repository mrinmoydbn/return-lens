"""Shared offline warehouse and model fixtures."""

import pytest

from return_lens.dataset import generate_database
from return_lens.scorer import train_scorer


@pytest.fixture(scope="session")
def warehouse(tmp_path_factory):
    return generate_database(tmp_path_factory.mktemp("warehouse") / "returns.db")


@pytest.fixture(scope="session")
def trained(warehouse):
    return train_scorer(warehouse)
