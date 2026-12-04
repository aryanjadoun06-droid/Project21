"""Repository for querying the local SQLite drug catalogue."""

from __future__ import annotations

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.core.database import DrugRecord


class DrugRepository:
    """Read-only repository over the local SQLite medication catalogue."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def list_drugs(self, query: str | None = None, limit: int = 100) -> list[DrugRecord]:
        """List medications, optionally filtered by generic/brand/ingredient/imprint."""
        stmt = select(DrugRecord).order_by(DrugRecord.generic_name.asc())
        if query and query.strip():
            term = f"%{query.strip().lower()}%"
            stmt = stmt.where(
                or_(
                    func.lower(DrugRecord.drug_id).like(term),
                    func.lower(DrugRecord.generic_name).like(term),
                    func.lower(func.coalesce(DrugRecord.brand_name, "")).like(term),
                    func.lower(DrugRecord.active_ingredient).like(term),
                    func.lower(DrugRecord.imprint).like(term),
                    func.lower(DrugRecord.pill_color).like(term),
                    func.lower(DrugRecord.pill_shape).like(term),
                    func.lower(DrugRecord.yolo_class_label).like(term),
                )
            )
        stmt = stmt.limit(limit)
        return list(self.session.scalars(stmt).all())

    def get_by_drug_id(self, drug_id: str) -> DrugRecord | None:
        """Fetch a single medication by its canonical drug_id."""
        stmt = select(DrugRecord).where(DrugRecord.drug_id == drug_id)
        return self.session.scalar(stmt)

    def get_many_by_ids(self, drug_ids: list[str]) -> dict[str, DrugRecord]:
        """Batch-fetch medications by drug_id preserving lookup convenience."""
        if not drug_ids:
            return {}
        stmt = select(DrugRecord).where(DrugRecord.drug_id.in_(drug_ids))
        records = self.session.scalars(stmt).all()
        return {rec.drug_id: rec for rec in records}

    def find_candidates_for_class(self, predicted_class: str) -> list[DrugRecord]:
        """Return candidate medications matching a predicted YOLO class or visual hint."""
        normalized = predicted_class.strip().lower()
        if not normalized or normalized in {"pill", "unknown", "unidentified", "tablet", "capsule"}:
            return []

        exact_stmt = select(DrugRecord).where(
            func.lower(DrugRecord.yolo_class_label) == normalized
        )
        exact = list(self.session.scalars(exact_stmt).all())
        if exact:
            return exact

        # Fallback: match by normalized generic/brand/color tokens (returns multiple candidates honestly)
        tokens = [tok for tok in normalized.replace("-", "_").split("_") if tok and len(tok) >= 3]
        if not tokens:
            return []

        conditions = []
        for token in tokens:
            like_term = f"%{token}%"
            conditions.append(func.lower(DrugRecord.generic_name).like(like_term))
            conditions.append(func.lower(DrugRecord.active_ingredient).like(like_term))
            conditions.append(func.lower(func.coalesce(DrugRecord.brand_name, "")).like(like_term))
            conditions.append(func.lower(DrugRecord.pill_color).like(like_term))
            conditions.append(func.lower(DrugRecord.pill_shape).like(like_term))

        stmt = select(DrugRecord).where(or_(*conditions)).limit(5)
        return list(self.session.scalars(stmt).all())
