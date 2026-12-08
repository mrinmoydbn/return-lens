import shutil
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta

import pytest

from return_lens.features import FEATURE_COLUMNS, build_feature_frame, extract_claim_features


def test_batch_online_feature_parity(warehouse):
    batch = build_feature_frame(warehouse)
    assert tuple(batch.columns) == ("claim_id", "claim_timestamp", *FEATURE_COLUMNS)
    assert batch["claim_timestamp"].is_monotonic_increasing
    assert not batch.isna().any().any()
    for _, row in batch.iloc[::211].iterrows():
        online = extract_claim_features(warehouse, row["claim_id"])
        assert online == pytest.approx(row.loc[list(FEATURE_COLUMNS)].to_dict())
    with pytest.raises(KeyError, match="Unknown claim ID"):
        extract_claim_features(warehouse, "missing")


def test_strict_past_only_for_claims_orders_and_links(warehouse, tmp_path):
    copy = tmp_path / "history.db"
    shutil.copyfile(warehouse, copy)
    claim_id = "R01000"
    before = extract_claim_features(copy, claim_id)
    with closing(sqlite3.connect(copy)) as conn, conn:
        focal_order, when, customer = conn.execute("""
            SELECT order_id, claim_timestamp, customer_id FROM return_claims
            JOIN orders USING (order_id) WHERE claim_id = ?
        """, (claim_id,)).fetchone()
        conn.execute("INSERT INTO customers VALUES ('fixture', '2024-01-01 00:00:00', 0)")
        future = (datetime.fromisoformat(when) + timedelta(days=1)).isoformat(sep=" ")
        for suffix, timestamp, account in [
            ("future", future, customer), ("equal_claim", when, customer),
            ("equal_link", when, "fixture"),
        ]:
            conn.execute("""
                INSERT INTO orders
                SELECT ?, ?, product_id, category, ?, ?, order_value_inr, outbound_weight_g,
                       device_id, shipping_address_hash, payment_method
                FROM orders WHERE order_id = ?
            """, (suffix, account, timestamp, timestamp, focal_order))
            conn.execute(
                "INSERT INTO return_claims VALUES (?, ?, ?, 123456, 200, 'defective', 1, 'test', 0)",
                (suffix, suffix, timestamp),
            )
        conn.execute("UPDATE return_claims SET typology = 'secret', is_abuse = 1 WHERE claim_id = ?",
                     (claim_id,))
        conn.execute("UPDATE claim_evidence SET qc_note_text = 'secret' WHERE claim_id = ?",
                     (claim_id,))
    assert extract_claim_features(copy, claim_id) == before

    with closing(sqlite3.connect(copy)) as conn, conn:
        prior = (datetime.fromisoformat(when) - timedelta(days=1)).isoformat(sep=" ")
        conn.execute("UPDATE orders SET order_timestamp = ?, delivery_timestamp = ? WHERE order_id = 'future'",
                     (prior, prior))
        conn.execute("UPDATE return_claims SET claim_timestamp = ? WHERE claim_id = 'future'", (prior,))
        conn.execute("UPDATE orders SET order_timestamp = ? WHERE order_id = 'equal_link'", (prior,))
    after = extract_claim_features(copy, claim_id)
    assert after["cust_prior_order_count_90d"] == before["cust_prior_order_count_90d"] + 1
    assert after["cust_prior_return_count_90d"] == before["cust_prior_return_count_90d"] + 1
    assert after["cust_prior_refund_inr_90d"] == pytest.approx(before["cust_prior_refund_inr_90d"] + 123456)
    assert after["shared_address_account_count"] == before["shared_address_account_count"] + 1
    assert after["shared_device_account_count"] == before["shared_device_account_count"] + 1
