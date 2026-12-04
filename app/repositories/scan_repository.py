"""Repository for scan history and generated report metadata."""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from app.core.database import AuditReportRecord, ScanHistoryRecord, serialize_json


class ScanRepository:
    """Persists minimal scan/audit metadata (never stores raw patient photos)."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def upsert_scan_detection(self, scan_id: str, pill_count: int) -> ScanHistoryRecord:
        record = self.session.scalar(
            select(ScanHistoryRecord).where(ScanHistoryRecord.scan_id == scan_id)
        )
        if record is None:
            record = ScanHistoryRecord(
                scan_id=scan_id,
                pill_count=pill_count,
                confirmed_count=0,
                risk_level="Pending Audit",
                alert_count=0,
                medications_json="[]",
            )
            self.session.add(record)
        else:
            record.pill_count = pill_count
        self.session.commit()
        self.session.refresh(record)
        return record

    def save_audit_result(
        self,
        *,
        scan_id: str,
        report_id: str,
        confirmed_names: list[str],
        risk_level: str,
        alert_count: int,
        pdf_filename: str,
        audit_payload: dict[str, Any],
    ) -> AuditReportRecord:
        scan_rec = self.session.scalar(
            select(ScanHistoryRecord).where(ScanHistoryRecord.scan_id == scan_id)
        )
        if scan_rec is None:
            scan_rec = ScanHistoryRecord(
                scan_id=scan_id,
                pill_count=len(confirmed_names),
            )
            self.session.add(scan_rec)

        scan_rec.confirmed_count = len(confirmed_names)
        scan_rec.risk_level = risk_level
        scan_rec.alert_count = alert_count
        scan_rec.medications_json = serialize_json(confirmed_names)
        scan_rec.report_id = report_id

        report_rec = AuditReportRecord(
            report_id=report_id,
            scan_id=scan_id,
            risk_level=risk_level,
            pdf_filename=pdf_filename,
            audit_payload_json=serialize_json(audit_payload),
        )
        self.session.add(report_rec)
        self.session.commit()
        self.session.refresh(report_rec)
        return report_rec

    def list_recent_scans(self, limit: int = 25) -> list[dict[str, Any]]:
        stmt = select(ScanHistoryRecord).order_by(desc(ScanHistoryRecord.created_at)).limit(limit)
        rows = self.session.scalars(stmt).all()
        return [
            {
                "scan_id": row.scan_id,
                "created_at": row.created_at.isoformat(),
                "pill_count": row.pill_count,
                "confirmed_count": row.confirmed_count,
                "risk_level": row.risk_level,
                "alert_count": row.alert_count,
                "medications": json.loads(row.medications_json or "[]"),
                "report_id": row.report_id,
            }
            for row in rows
        ]

    def list_reports(self, limit: int = 25) -> list[dict[str, Any]]:
        stmt = select(AuditReportRecord).order_by(desc(AuditReportRecord.created_at)).limit(limit)
        rows = self.session.scalars(stmt).all()
        return [
            {
                "report_id": row.report_id,
                "scan_id": row.scan_id,
                "created_at": row.created_at.isoformat(),
                "risk_level": row.risk_level,
                "pdf_filename": row.pdf_filename,
            }
            for row in rows
        ]

    def get_report(self, report_id: str) -> AuditReportRecord | None:
        stmt = select(AuditReportRecord).where(AuditReportRecord.report_id == report_id)
        return self.session.scalar(stmt)

    def get_overview_stats(self) -> dict[str, int]:
        total_scans = self.session.scalar(select(func.count(ScanHistoryRecord.id))) or 0
        total_pills = (
            self.session.scalar(select(func.coalesce(func.sum(ScanHistoryRecord.pill_count), 0)))
            or 0
        )
        total_alerts = (
            self.session.scalar(select(func.coalesce(func.sum(ScanHistoryRecord.alert_count), 0)))
            or 0
        )
        total_reports = self.session.scalar(select(func.count(AuditReportRecord.id))) or 0
        return {
            "total_scans": int(total_scans),
            "pills_detected": int(total_pills),
            "safety_alerts": int(total_alerts),
            "reports_generated": int(total_reports),
        }
