"""Generate a deterministic SQLite warehouse with synthetic return evidence."""

import hashlib
import random
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

from .schemas import ClaimEvidenceBundle, PolicyRule, ReturnClaimRecord

KNOWN_TYPOLOGIES = (
    "wardrobing",
    "empty_box_or_swap",
    "serial_returner",
    "false_non_delivery_ring",
)
NOVEL_TYPOLOGY = "novel_promo_exploit"
START = datetime(2025, 1, 1)
END = datetime(2026, 11, 1)
NOVEL_START = datetime(2026, 9, 1)

_DDL = """
CREATE TABLE customers (
    customer_id TEXT PRIMARY KEY,
    signup_timestamp TEXT NOT NULL,
    is_vip INTEGER NOT NULL CHECK (is_vip IN (0, 1))
);
CREATE TABLE orders (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers,
    product_id TEXT NOT NULL,
    category TEXT NOT NULL,
    order_timestamp TEXT NOT NULL,
    delivery_timestamp TEXT NOT NULL,
    order_value_inr REAL NOT NULL,
    outbound_weight_g REAL NOT NULL,
    device_id TEXT NOT NULL,
    shipping_address_hash TEXT NOT NULL,
    payment_method TEXT NOT NULL
);
CREATE TABLE return_claims (
    claim_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL UNIQUE REFERENCES orders,
    claim_timestamp TEXT NOT NULL,
    refund_requested_inr REAL NOT NULL,
    returned_weight_g REAL NOT NULL,
    return_reason TEXT NOT NULL,
    is_abuse INTEGER NOT NULL CHECK (is_abuse IN (0, 1)),
    typology TEXT NOT NULL,
    is_hard_negative INTEGER NOT NULL CHECK (is_hard_negative IN (0, 1))
);
CREATE TABLE claim_evidence (
    claim_id TEXT PRIMARY KEY REFERENCES return_claims,
    customer_ticket_id TEXT NOT NULL UNIQUE,
    customer_ticket_text TEXT NOT NULL,
    qc_note_id TEXT NOT NULL UNIQUE,
    qc_note_text TEXT NOT NULL,
    courier_event_id TEXT NOT NULL UNIQUE,
    courier_note_text TEXT NOT NULL
);
CREATE TABLE policy_rules (
    policy_id TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    return_reason TEXT NOT NULL,
    window_days INTEGER NOT NULL,
    review_action TEXT NOT NULL,
    guidance TEXT NOT NULL
);
CREATE INDEX orders_customer_time ON orders(customer_id, order_timestamp);
CREATE INDEX orders_address_time ON orders(shipping_address_hash, order_timestamp, customer_id);
CREATE INDEX orders_device_time ON orders(device_id, order_timestamp, customer_id);
CREATE INDEX claims_time ON return_claims(claim_timestamp, claim_id);
"""

_POLICIES = [
    ("POL-01", "Apparel", "changed_mind", 14, "condition_check",
     "Accept unworn items with original tags. Route visible wear to manual review."),
    ("POL-02", "Beauty", "changed_mind", 14, "seal_check",
     "Accept unopened products with intact hygiene seals."),
    ("POL-03", "Electronics", "defective", 14, "serial_and_defect_check",
     "Match the unit serial and confirm the reported fault before refunding."),
    ("POL-04", "All", "item_never_arrived", 7, "proof_of_delivery_review",
     "Check courier handoff, GPS and OTP records and reconcile discrepancies."),
    ("POL-05", "All", "missing_accessories", 7, "pack_contents_review",
     "Compare included components with the packing list and confirm partial refund eligibility."),
    ("POL-06", "Home", "damaged", 14, "damage_check",
     "Record pickup condition and packaging damage before issuing a refund."),
]

_COURIER = "Delivery scan and pickup scan recorded. Parcel accepted at the return hub."
_EVIDENCE = {
    "wardrobing": ("changed_mind", "The fit was off. Please approve a return.",
                   "Worn odor and creases observed. Original hang tags were removed.", _COURIER),
    "empty_box_or_swap": ("wrong_item", "The model in the carton is not the one I ordered.",
                          "Unit serial mismatched and carton seal appeared tampered.", _COURIER),
    "serial_returner": ("not_as_expected", "Product not as expected. Please process refund.",
                        "Standard intake completed. Packaging showed ordinary handling.", _COURIER),
    "false_non_delivery_ring": (
        "item_never_arrived", "The app says delivered but I never got the item.",
        "No unit received. Opened a proof-of-delivery review.",
        "GPS matched the drop location and the delivery OTP was verified at handoff.",
    ),
    NOVEL_TYPOLOGY: (
        "missing_accessories", "The main item arrived, but some accessories are missing.",
        "Main unit accepted. The accessory inventory is pending reconciliation.", _COURIER,
    ),
    "hard_negative": (
        "defective", "The unit would not power on. I would like a refund.",
        "Serial matched and parcel weights aligned. Bench check confirmed a factory defect.",
        _COURIER,
    ),
}
_LEGIT_REASONS = ("changed_mind", "defective", "damaged", "not_as_expected", "missing_accessories")


@dataclass(frozen=True)
class Customer:
    customer_id: str
    signup: datetime
    is_vip: bool
    device: str
    address: str


@dataclass(frozen=True)
class Product:
    product_id: str
    category: str
    price: float
    weight: float


def _stamp(timestamp: datetime) -> str:
    return timestamp.isoformat(sep=" ", timespec="seconds")


def _catalog(rng: random.Random) -> list[Product]:
    catalog = []
    for category, price_range, weight_range in [
        ("Apparel", (500, 12000), (150, 850)),
        ("Beauty", (350, 9500), (80, 950)),
        ("Electronics", (1500, 105000), (250, 5200)),
        ("Home", (450, 20000), (300, 7500)),
    ]:
        for _ in range(25):
            catalog.append(Product(
                f"P{len(catalog) + 1:03}", category,
                rng.uniform(*price_range), rng.uniform(*weight_range),
            ))
    return catalog


def _customer(index: int, signup: datetime, is_vip: bool) -> Customer:
    # Households and ring accounts both reuse identifiers.
    shared = 1200 + (index - 20) // 4 if 20 <= index < 76 else index
    address = hashlib.sha256(f"synthetic-address-{shared}".encode()).hexdigest()[:20]
    return Customer(f"C{index + 1:04}", signup, is_vip, f"D{shared + 1:04}", address)


def _insert_order(conn: sqlite3.Connection, order_id: str, customer: Customer, product: Product,
                  ordered: datetime, delivered: datetime, value: float, payment: str) -> None:
    conn.execute(
        "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (order_id, customer.customer_id, product.product_id, product.category, _stamp(ordered),
         _stamp(delivered), value, product.weight, customer.device, customer.address, payment),
    )


def _claim_plan(rng: random.Random) -> list[tuple[datetime, str]]:
    plan = []
    for year in (2025, 2026):
        for month in range(1, 13 if year == 2025 else 11):
            start = datetime(year, month, 1)
            stop = datetime(year + (month == 12), month % 12 + 1, 1)
            # 22 months, 182 claims per month except for four months with 181.
            rows = 182 - (year == 2025 and month <= 4)
            novel = 25 if NOVEL_START <= start < END else 0
            known = list(KNOWN_TYPOLOGIES) * 4 + rng.sample(KNOWN_TYPOLOGIES, 2)
            legit = rows - len(known) - novel
            hard = round(legit * 0.05)
            kinds = known + ["hard_negative"] * hard + ["legitimate"] * (legit - hard)
            plan.extend(
                (start + timedelta(seconds=second), kind)
                for second, kind in zip(
                    rng.sample(range(int((stop - start).total_seconds())), len(kinds)), kinds
                )
            )
            if novel:
                # Cluster novel claims over a weekend in each of the final two months.
                burst_start = start + timedelta(days=(5 - start.weekday()) % 7 + 7)
                plan.extend((burst_start + timedelta(seconds=second), NOVEL_TYPOLOGY)
                            for second in rng.sample(range(48 * 3600), novel))
    return sorted(plan)


def _populate(conn: sqlite3.Connection, seed: int) -> None:
    rng = random.Random(seed)
    catalog = _catalog(rng)
    electronics = [item for item in catalog if item.category == "Electronics"]
    premium_electronics = sorted(electronics, key=lambda item: item.price)[-8:]
    promo_item = premium_electronics[-1]
    fashion = [item for item in catalog if item.category in ("Apparel", "Beauty")]
    premium_fashion = sorted(fashion, key=lambda item: item.price)[-15:]
    customers = [
        _customer(index, START - timedelta(days=rng.randint(100, 1250)),
                  index >= 76 and rng.random() < 0.13)
        for index in range(1150)
    ]
    plan = _claim_plan(rng)
    promo_customers = iter(
        _customer(index, claim_time - timedelta(hours=rng.randint(29, 46)), False)
        for index, claim_time in enumerate(
            (when for when, kind in plan if kind == NOVEL_TYPOLOGY), start=len(customers)
        )
    )
    conn.executemany("INSERT INTO customers VALUES (?, ?, ?)",
                     [(c.customer_id, _stamp(c.signup), c.is_vip) for c in customers])
    conn.executemany("INSERT INTO policy_rules VALUES (?, ?, ?, ?, ?, ?)", _POLICIES)

    # Independent shopping history supplies the denominator for return rates.
    for index in range(22000):
        customer = rng.choice(customers)
        product = rng.choice(catalog)
        start = max(customer.signup, START - timedelta(days=90))
        ordered = start + (END - start) * rng.random()
        delivered = ordered + timedelta(hours=rng.uniform(22, 110))
        _insert_order(conn, f"B{index + 1:05}", customer, product, ordered,
                      delivered, round(product.price, 2), rng.choice(("UPI", "card", "COD")))

    vips = [customer for customer in customers if customer.is_vip]
    for index, (when, kind) in enumerate(plan, start=1):
        customer = rng.choice(customers)
        product = rng.choice(catalog)
        delay = rng.triangular(0.5, 14 * 24, 45)
        transit = rng.uniform(22, 110)
        weight_fraction = rng.uniform(0.94, 1.06)
        refund_fraction = rng.uniform(0.82, 1.0) if rng.random() < 0.13 else 1.0
        payment = rng.choices(("UPI", "card", "COD"), (50, 34, 16))[0]

        if kind == "wardrobing":
            product = rng.choice(premium_fashion)
            delay = rng.uniform(12 * 24, 14 * 24)
        elif kind == "empty_box_or_swap":
            product = rng.choice(electronics)
            weight_fraction = rng.choice((rng.uniform(0.02, 0.72), rng.uniform(1.27, 1.62)))
        elif kind == "serial_returner":
            customer = rng.choice(customers[:8])
        elif kind == "false_non_delivery_ring":
            customer = rng.choice(customers[20:44])
            delay = rng.uniform(2, 42)
        elif kind == NOVEL_TYPOLOGY:
            customer = next(promo_customers)
            conn.execute("INSERT INTO customers VALUES (?, ?, ?)",
                         (customer.customer_id, _stamp(customer.signup), customer.is_vip))
            product, payment = promo_item, "COD"
            transit, delay = rng.uniform(18, 22), rng.uniform(0.5, 6)
            refund_fraction = rng.uniform(0.18, 0.48)
        elif kind == "hard_negative":
            customer = rng.choice(vips)
            product = rng.choice(premium_electronics)
            delay = rng.uniform(0.5, 28)
            weight_fraction = rng.uniform(0.985, 1.015)
            refund_fraction = 1.0
        elif rng.random() < 0.035:
            # Tape and replacement packaging can change legitimate parcel weights.
            weight_fraction = rng.uniform(0.68, 1.33)

        delivered = when - timedelta(hours=delay)
        ordered = delivered - timedelta(hours=transit)
        value = round(product.price * (1.0 if kind == NOVEL_TYPOLOGY else rng.uniform(0.85, 1.05)), 2)
        claim = _make_claim(index, customer, product, kind, when, ordered, delivered,
                            value, refund_fraction, weight_fraction, payment, rng)
        _insert_order(conn, claim.order_id, customer, product, ordered, delivered, value, payment)
        is_abuse = kind in KNOWN_TYPOLOGIES or kind == NOVEL_TYPOLOGY
        conn.execute(
            "INSERT INTO return_claims VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (claim.claim_id, claim.order_id, _stamp(when), claim.refund_requested_inr,
             claim.returned_weight_g, claim.return_reason, is_abuse,
             kind if is_abuse else "legitimate", kind == "hard_negative"),
        )
        _insert_evidence(conn, index, claim, kind)


def _make_claim(index: int, customer: Customer, product: Product, kind: str, when: datetime,
                ordered: datetime, delivered: datetime, value: float, refund_fraction: float,
                weight_fraction: float, payment: str, rng: random.Random) -> ReturnClaimRecord:
    reason = _EVIDENCE[kind][0] if kind in _EVIDENCE else rng.choice(_LEGIT_REASONS)
    return ReturnClaimRecord(
        claim_id=f"R{index:05}", order_id=f"O{index:05}", customer_id=customer.customer_id,
        product_id=product.product_id, category=product.category, claim_timestamp=when,
        order_timestamp=ordered, delivery_timestamp=delivered, order_value_inr=value,
        refund_requested_inr=round(value * refund_fraction, 2), outbound_weight_g=product.weight,
        returned_weight_g=round(product.weight * weight_fraction, 2), return_reason=reason,
        device_id=customer.device, shipping_address_hash=customer.address,
        payment_method=payment, is_vip=customer.is_vip,
    )


def _insert_evidence(conn: sqlite3.Connection, index: int, claim: ReturnClaimRecord, kind: str) -> None:
    if kind in _EVIDENCE:
        _, ticket, qc, courier = _EVIDENCE[kind]
    else:
        reason = claim.return_reason.replace("_", " ")
        ticket = f"I would like to return this {claim.category.lower()} item. Reason: {reason}."
        qc, courier = "Intake condition and contents matched the submitted return.", _COURIER
    evidence = ClaimEvidenceBundle(
        claim_id=claim.claim_id, customer_ticket_id=f"T{index:05}", customer_ticket_text=ticket,
        qc_note_id=f"Q{index:05}", qc_note_text=qc, courier_event_id=f"E{index:05}",
        courier_note_text=courier,
    )
    conn.execute("INSERT INTO claim_evidence VALUES (?, ?, ?, ?, ?, ?, ?)",
                 tuple(evidence.model_dump().values()))


def generate_database(db_path: Path, seed: int = 42) -> Path:
    """Replace the target only after a complete warehouse has been generated."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=db_path.parent, suffix=".db", delete=False) as temp:
        staging = Path(temp.name)
    try:
        with closing(sqlite3.connect(staging)) as conn, conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.executescript(_DDL)
            _populate(conn, seed)
        staging.replace(db_path)
    finally:
        staging.unlink(missing_ok=True)
    return db_path


def open_warehouse(db_path: Path) -> sqlite3.Connection:
    """Open the existing warehouse in read-only mode."""
    conn = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def read_claim_context(
    db_path: Path, claim_id: str, *, include_policies: bool = False,
) -> tuple[ReturnClaimRecord, ClaimEvidenceBundle, list[PolicyRule]]:
    """Read observable claim fields and evidence from a single warehouse snapshot."""
    with closing(open_warehouse(db_path)) as conn, conn:
        conn.execute("BEGIN")
        claim_row = conn.execute("""
            SELECT r.claim_id, o.order_id, o.customer_id, o.product_id, o.category,
                   r.claim_timestamp, o.order_timestamp, o.delivery_timestamp,
                   o.order_value_inr, r.refund_requested_inr, o.outbound_weight_g,
                   r.returned_weight_g, r.return_reason, o.device_id,
                   o.shipping_address_hash, o.payment_method, c.is_vip
            FROM return_claims AS r
            JOIN orders AS o USING (order_id) JOIN customers AS c USING (customer_id)
            WHERE r.claim_id = ?
        """, (claim_id,)).fetchone()
        if claim_row is None:
            raise KeyError(f"Unknown claim ID: {claim_id}")
        evidence_row = conn.execute("""
            SELECT claim_id, customer_ticket_id, customer_ticket_text, qc_note_id,
                   qc_note_text, courier_event_id, courier_note_text
            FROM claim_evidence WHERE claim_id = ?
        """, (claim_id,)).fetchone()
        if evidence_row is None:
            raise ValueError(f"Evidence bundle missing for claim {claim_id}")
        policies = []
        if include_policies:
            policies = [
                PolicyRule.model_validate(dict(row))
                for row in conn.execute("""
                    SELECT policy_id, category, return_reason, window_days, review_action, guidance
                    FROM policy_rules ORDER BY policy_id
                """)
            ]
    claim_fields = dict(claim_row)
    for field in ("claim_timestamp", "order_timestamp", "delivery_timestamp"):
        claim_fields[field] = datetime.fromisoformat(claim_fields[field]).replace(tzinfo=UTC)
    claim_fields["is_vip"] = bool(claim_fields["is_vip"])
    return (
        ReturnClaimRecord.model_validate(claim_fields),
        ClaimEvidenceBundle.model_validate(dict(evidence_row)),
        policies,
    )
