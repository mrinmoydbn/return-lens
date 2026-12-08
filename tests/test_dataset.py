import sqlite3
from contextlib import closing

from return_lens.dataset import KNOWN_TYPOLOGIES, NOVEL_TYPOLOGY, generate_database


def test_seed_reproduces_warehouse(warehouse, tmp_path):
    duplicate = generate_database(tmp_path / "duplicate.db", seed=42)
    with closing(sqlite3.connect(warehouse)) as left, closing(sqlite3.connect(duplicate)) as right:
        assert list(left.iterdump()) == list(right.iterdump())
        assert left.execute("PRAGMA foreign_key_check").fetchall() == []


def test_typology_distribution_and_evidence(warehouse):
    with closing(sqlite3.connect(warehouse)) as conn:
        rows, abuse, first, last = conn.execute(
            "SELECT count(*), sum(is_abuse), min(claim_timestamp), max(claim_timestamp) FROM return_claims"
        ).fetchone()
        assert rows == 4000
        assert 0.10 <= abuse / rows <= 0.12
        assert first.startswith("2025-01") and last.startswith("2026-10")
        assert conn.execute("SELECT count(*) FROM customers").fetchone()[0] == 1200
        assert conn.execute("SELECT count(DISTINCT product_id) FROM orders").fetchone()[0] == 100
        for start, end in [
            ("2025-01-01", "2026-05-01"), ("2026-05-01", "2026-08-01"), ("2026-08-01", "2026-11-01")
        ]:
            typologies = conn.execute(
                "SELECT DISTINCT typology FROM return_claims WHERE is_abuse = 1 "
                "AND claim_timestamp >= ? AND claim_timestamp < ?", (start, end),
            ).fetchall()
            expected = set(KNOWN_TYPOLOGIES)
            if start == "2026-08-01":
                expected.add(NOVEL_TYPOLOGY)
            assert {item[0] for item in typologies} == expected
        novel = conn.execute(
            """SELECT count(*), min(r.claim_timestamp), count(DISTINCT o.product_id),
                      min(o.payment_method = 'COD'),
                      max((julianday(r.claim_timestamp) - julianday(o.delivery_timestamp)) * 24),
                      max(julianday(r.claim_timestamp) - julianday(c.signup_timestamp))
               FROM return_claims AS r JOIN orders AS o USING (order_id)
               JOIN customers AS c USING (customer_id) WHERE r.typology = ?""", (NOVEL_TYPOLOGY,),
        ).fetchone()
        count, first_novel, products, all_cod, max_hours, max_account_days = novel
        assert count == 50 and first_novel >= "2026-09-01"
        assert products == all_cod == 1 and max_hours <= 12 and max_account_days <= 2
        assert conn.execute("SELECT count(*) FROM claim_evidence").fetchone()[0] == rows
        assert [row[0] for row in conn.execute("SELECT policy_id FROM policy_rules ORDER BY policy_id")] == [
            f"POL-{i:02}" for i in range(1, 7)
        ]


def test_hard_legitimate_negatives(warehouse):
    with closing(sqlite3.connect(warehouse)) as conn:
        total_legit = conn.execute("SELECT count(*) FROM return_claims WHERE is_abuse = 0").fetchone()[0]
        hard, valid = conn.execute("""
            SELECT count(*), sum(r.is_abuse = 0 AND c.is_vip = 1 AND o.category = 'Electronics'
                   AND o.order_value_inr >= 30000
                   AND abs(r.returned_weight_g / o.outbound_weight_g - 1) <= 0.02
                   AND (julianday(r.claim_timestamp) - julianday(o.delivery_timestamp)) * 24 <= 28
                   AND e.qc_note_text LIKE '%factory defect%')
            FROM return_claims AS r JOIN orders AS o USING (order_id)
            JOIN customers AS c USING (customer_id) JOIN claim_evidence AS e USING (claim_id)
            WHERE r.is_hard_negative = 1
        """).fetchone()
        assert 0.045 <= hard / total_legit <= 0.055
        assert hard == valid


def test_known_typology_signals(warehouse):
    with closing(sqlite3.connect(warehouse)) as conn:
        rows = conn.execute("""
            SELECT r.typology, o.category, r.return_reason, e.qc_note_text, e.courier_note_text,
                   (julianday(r.claim_timestamp) - julianday(o.delivery_timestamp)) AS delivery_days,
                   abs(1 - r.returned_weight_g / o.outbound_weight_g) AS weight_gap
            FROM return_claims AS r JOIN orders AS o USING (order_id)
            JOIN claim_evidence AS e USING (claim_id)
            WHERE r.is_abuse = 1 AND r.typology <> ?
        """, (NOVEL_TYPOLOGY,)).fetchall()
    for kind, category, reason, qc, courier, days, weight_gap in rows:
        if kind == "wardrobing":
            assert category in ("Apparel", "Beauty") and 12 <= days <= 14
            assert "removed" in qc
        elif kind == "empty_box_or_swap":
            assert category == "Electronics" and weight_gap > 0.25
            assert "serial mismatched" in qc
        elif kind == "false_non_delivery_ring":
            assert reason == "item_never_arrived" and "GPS" in courier and "OTP" in courier
        else:
            assert kind == "serial_returner" and reason == "not_as_expected"
