"""Shared offline warehouse and model fixtures."""

import pytest

from return_lens.dataset import generate_database, read_claim_context
from return_lens.scorer import train_scorer


@pytest.fixture(scope="session")
def warehouse(tmp_path_factory):
    return generate_database(tmp_path_factory.mktemp("warehouse") / "returns.db")


@pytest.fixture(scope="session")
def trained(warehouse):
    return train_scorer(warehouse)


@pytest.fixture
def ring_context(warehouse, trained):
    claim_id = "R03457"
    claim, evidence, policies = read_claim_context(warehouse, claim_id, include_policies=True)
    score = trained[0].score_claim(warehouse, claim_id)
    return claim, score, evidence, policies
