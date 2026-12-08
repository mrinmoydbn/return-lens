"""SQLite audit records for triage runs and analyst decisions."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from .schemas import Action, AnalystDecision, TriageCaseResponse


class CaseStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS triage_cases (
                    sequence INTEGER PRIMARY KEY,
                    case_id TEXT NOT NULL UNIQUE,
                    claim_id TEXT NOT NULL,
                    response_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS triage_cases_claim
                    ON triage_cases(claim_id, sequence DESC);
            """)

    def save_case(self, case: TriageCaseResponse) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute(
                "INSERT INTO triage_cases (case_id, claim_id, response_json) VALUES (?, ?, ?)",
                (case.case_id, case.claim.claim_id, case.model_dump_json()),
            )

    def list_recent_cases(self, limit: int = 50, offset: int = 0) -> list[TriageCaseResponse]:
        with closing(sqlite3.connect(self.db_path)) as conn:
            rows = conn.execute("""
                SELECT response_json FROM triage_cases ORDER BY sequence DESC LIMIT ? OFFSET ?
            """, (limit, offset)).fetchall()
        return [TriageCaseResponse.model_validate_json(row[0]) for row in rows]

    def triaged_claim_ids(self) -> set[str]:
        with closing(sqlite3.connect(self.db_path)) as conn:
            return {row[0] for row in conn.execute("SELECT DISTINCT claim_id FROM triage_cases")}

    def get_by_case_id(self, case_id: str) -> TriageCaseResponse | None:
        with closing(sqlite3.connect(self.db_path)) as conn:
            row = conn.execute(
                "SELECT response_json FROM triage_cases WHERE case_id = ?", (case_id,),
            ).fetchone()
        return TriageCaseResponse.model_validate_json(row[0]) if row else None

    def get_by_claim_id(self, claim_id: str) -> TriageCaseResponse | None:
        with closing(sqlite3.connect(self.db_path)) as conn:
            return self._latest_for_claim(conn, claim_id)

    @staticmethod
    def _latest_for_claim(conn: sqlite3.Connection, claim_id: str) -> TriageCaseResponse | None:
        row = conn.execute("""
            SELECT response_json FROM triage_cases WHERE claim_id = ? ORDER BY sequence DESC LIMIT 1
        """, (claim_id,)).fetchone()
        return TriageCaseResponse.model_validate_json(row[0]) if row else None

    def record_analyst_decision(
        self, claim_id: str, decision: Action, analyst_note: str, *, case_id: str | None = None,
    ) -> TriageCaseResponse | None:
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            if case_id is None:
                case = self._latest_for_claim(conn, claim_id)
            else:
                row = conn.execute(
                    "SELECT response_json FROM triage_cases WHERE case_id = ? AND claim_id = ?",
                    (case_id, claim_id),
                ).fetchone()
                case = TriageCaseResponse.model_validate_json(row[0]) if row else None
            if case is None:
                return None
            case.analyst_decision = AnalystDecision(
                decision=decision, analyst_note=analyst_note, decided_at=datetime.now(UTC).isoformat(),
            )
            conn.execute(
                "UPDATE triage_cases SET response_json = ? WHERE case_id = ?",
                (case.model_dump_json(), case.case_id),
            )
        return case
