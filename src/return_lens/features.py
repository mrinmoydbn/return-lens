"""Shared point-in-time SQL for training and single-claim inference."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

FEATURE_COLUMNS = (
    "hours_delivery_to_claim",
    "days_since_account_signup",
    "is_near_return_deadline",
    "cust_prior_order_count_90d",
    "cust_prior_return_count_90d",
    "cust_prior_return_rate_90d",
    "cust_prior_refund_inr_90d",
    "days_since_last_return",
    "refund_to_order_ratio",
    "order_value_vs_cust_avg_ratio",
    "weight_diff_g",
    "weight_diff_ratio",
    "is_high_value_electronics",
    "is_apparel_or_beauty",
    "is_cod_payment",
    "shared_address_account_count",
    "shared_device_account_count",
)

_FEATURE_QUERY = """
WITH focal AS (
    SELECT r.claim_id, r.claim_timestamp, r.refund_requested_inr, r.returned_weight_g,
           o.*, c.signup_timestamp,
           datetime(r.claim_timestamp, '-90 days') AS cutoff,
           round((julianday(r.claim_timestamp) - julianday(o.delivery_timestamp)) * 86400)
               AS seconds_since_delivery
    FROM return_claims AS r
    JOIN orders AS o USING (order_id)
    JOIN customers AS c USING (customer_id)
    {where}
),
history AS MATERIALIZED (
    SELECT f.*,
        (SELECT count(*) FROM orders AS p
         WHERE p.customer_id = f.customer_id AND p.order_id <> f.order_id
           AND p.order_timestamp >= f.cutoff AND p.order_timestamp < f.claim_timestamp
        ) AS prior_orders,
        (SELECT avg(p.order_value_inr) FROM orders AS p
         WHERE p.customer_id = f.customer_id AND p.order_id <> f.order_id
           AND p.order_timestamp < f.claim_timestamp
        ) AS prior_avg_order_value,
        (SELECT count(*) FROM orders AS p JOIN return_claims AS r USING (order_id)
         WHERE p.customer_id = f.customer_id
           AND r.claim_timestamp >= f.cutoff AND r.claim_timestamp < f.claim_timestamp
        ) AS prior_returns,
        (SELECT sum(r.refund_requested_inr) FROM orders AS p JOIN return_claims AS r USING (order_id)
         WHERE p.customer_id = f.customer_id
           AND r.claim_timestamp >= f.cutoff AND r.claim_timestamp < f.claim_timestamp
        ) AS prior_refund,
        (SELECT max(r.claim_timestamp) FROM orders AS p JOIN return_claims AS r USING (order_id)
         WHERE p.customer_id = f.customer_id AND r.claim_timestamp < f.claim_timestamp
        ) AS last_return,
        (SELECT count(DISTINCT p.customer_id) FROM orders AS p
         WHERE p.shipping_address_hash = f.shipping_address_hash
           AND p.order_timestamp < f.claim_timestamp AND p.customer_id <> f.customer_id
        ) AS shared_address_account_count,
        (SELECT count(DISTINCT p.customer_id) FROM orders AS p
         WHERE p.device_id = f.device_id
           AND p.order_timestamp < f.claim_timestamp AND p.customer_id <> f.customer_id
        ) AS shared_device_account_count
    FROM focal AS f
)
SELECT claim_id, claim_timestamp,
       seconds_since_delivery / 3600.0 AS hours_delivery_to_claim,
       round((julianday(claim_timestamp) - julianday(signup_timestamp)) * 86400)
           / 86400.0 AS days_since_account_signup,
       seconds_since_delivery BETWEEN 12 * 86400 AND 14 * 86400 AS is_near_return_deadline,
       prior_orders AS cust_prior_order_count_90d,
       prior_returns AS cust_prior_return_count_90d,
       coalesce(1.0 * prior_returns / nullif(prior_orders, 0), 0.0) AS cust_prior_return_rate_90d,
       coalesce(prior_refund, 0.0) AS cust_prior_refund_inr_90d,
       coalesce(round((julianday(claim_timestamp) - julianday(last_return)) * 86400)
           / 86400.0, -1.0) AS days_since_last_return,
       coalesce(refund_requested_inr / nullif(order_value_inr, 0), 0.0) AS refund_to_order_ratio,
       coalesce(order_value_inr / nullif(prior_avg_order_value, 0), 1.0)
           AS order_value_vs_cust_avg_ratio,
       outbound_weight_g - returned_weight_g AS weight_diff_g,
       (outbound_weight_g - returned_weight_g) / outbound_weight_g AS weight_diff_ratio,
       category = 'Electronics' AND order_value_inr >= 30000 AS is_high_value_electronics,
       category IN ('Apparel', 'Beauty') AS is_apparel_or_beauty,
       payment_method = 'COD' AS is_cod_payment,
       shared_address_account_count, shared_device_account_count
FROM history
ORDER BY claim_timestamp, claim_id
"""


def _query_features(conn: sqlite3.Connection, claim_id: str | None = None) -> pd.DataFrame:
    where = "WHERE r.claim_id = ?" if claim_id is not None else ""
    params = (claim_id,) if claim_id is not None else ()
    return pd.read_sql_query(
        _FEATURE_QUERY.format(where=where), conn, params=params,
        parse_dates=["claim_timestamp"],
    )


def _read_features(db_path: Path, claim_id: str | None = None) -> pd.DataFrame:
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        return _query_features(conn, claim_id)


def build_feature_frame(db_path: Path) -> pd.DataFrame:
    """Return claim IDs, timestamps and numeric features in chronological order."""
    return _read_features(db_path)


def extract_claim_features(db_path: Path, claim_id: str) -> dict[str, float]:
    """Return the same numeric features as the batch query for one claim."""
    frame = _read_features(db_path, claim_id)
    if frame.empty:
        raise KeyError(f"Unknown claim ID: {claim_id}")
    return {name: float(frame.at[0, name]) for name in FEATURE_COLUMNS}
