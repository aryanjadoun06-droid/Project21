"""Medication safety audit and scan history API endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Query

from app.api.deps import (
    get_drug_repo,
    get_interaction_checker,
    get_report_service,
    get_scan_repo,
    get_schedule_checker,
    get_slm_service,
)
from app.core.security import generate_report_id, generate_scan_id
from app.models.schemas import AuditRequest, AuditResponse, HistoryResponse
from app.repositories.drug_repository import DrugRepository
from app.repositories.scan_repository import ScanRepository
from app.services.drug_matching import to_drug_item
from app.services.interaction_checker import InteractionChecker
from app.services.report_service import ReportService
from app.services.schedule_checker import ScheduleChecker
from app.services.slm_service import SlmService

router = APIRouter()

MEDICAL_DISCLAIMER = (
    "PillVision AI is an offline decision-support and educational tool. "
    "It is NOT clinically validated and does not replace visual verification, "
    "prescribing information, or advice from a licensed pharmacist or physician."
)


def _compute_overall_risk(
    *,
    interaction_findings,
    duplicate_findings,
    schedule_findings,
    missing_info_findings,
    unconfirmed_count: int,
) -> str:
    has_severe = any(
        f.known_pair and f.severity == "Severe" for f in interaction_findings
    ) or any(d.severity == "Severe" for d in duplicate_findings)
    if has_severe:
        return "High"

    has_moderate = (
        any(f.known_pair and f.severity == "Moderate" for f in interaction_findings)
        or any(d.severity == "Moderate" for d in duplicate_findings)
        or any(s.severity == "Moderate" for s in schedule_findings)
    )
    if has_moderate:
        return "Moderate"

    has_unknown_or_unconfirmed = (
        unconfirmed_count > 0
        or any(not f.known_pair for f in interaction_findings)
        or any(m.severity == "Moderate" for m in missing_info_findings)
    )
    if has_unknown_or_unconfirmed:
        return "Requires Verification"

    return "Low"


def _build_safety_checklist(
    *,
    unconfirmed_count: int,
    interaction_findings,
    duplicate_findings,
    schedule_findings,
) -> list[str]:
    checklist = [
        "Compare every pill's physical imprint, colour, and shape against the prescription bottle label."
    ]
    if unconfirmed_count > 0:
        checklist.append(
            f"Manually verify the {unconfirmed_count} unconfirmed medication entry/entries before administration."
        )
    if any(d for d in duplicate_findings):
        checklist.append(
            "Resolve duplicate medications or overlapping active ingredients with the prescribing clinician or pharmacist."
        )
    if any(f.known_pair and f.severity in {"Severe", "Moderate"} for f in interaction_findings):
        checklist.append(
            "Review flagged drug-drug interactions with a licensed pharmacist before giving doses together."
        )
    if any(not f.known_pair for f in interaction_findings):
        checklist.append(
            "Check medication pairs marked 'Interaction information unavailable' using an official clinical reference."
        )
    if schedule_findings:
        checklist.append(
            "Confirm dose separation and meal timing instructions for medications sharing a schedule slot."
        )
    checklist.append("Keep this safety report available for the patient's next pharmacy or clinic visit.")
    return checklist


@router.post("/audit", response_model=AuditResponse, summary="Run deterministic medication safety audit")
async def run_medication_audit(
    payload: AuditRequest,
    drug_repo: DrugRepository = Depends(get_drug_repo),
    scan_repo: ScanRepository = Depends(get_scan_repo),
    interaction_checker: InteractionChecker = Depends(get_interaction_checker),
    schedule_checker: ScheduleChecker = Depends(get_schedule_checker),
    slm_service: SlmService = Depends(get_slm_service),
    report_service: ReportService = Depends(get_report_service),
) -> AuditResponse:
    """Audit confirmed medications for interactions, duplicates, schedule conflicts, and missing info."""
    scan_id = payload.scan_id or generate_scan_id()
    requested_ids = [item.drug_id for item in payload.medications]
    drug_records_by_id = drug_repo.get_many_by_ids(requested_ids)

    (
        resolved,
        interaction_findings,
        duplicate_findings,
        missing_info_findings,
        evidence_refs,
    ) = interaction_checker.check_medications(
        submitted_items=payload.medications,
        drug_records_by_id=drug_records_by_id,
    )

    schedule_findings, missing_schedule_findings = schedule_checker.check_schedules(resolved)
    all_missing_findings = missing_info_findings + missing_schedule_findings

    confirmed_items = [to_drug_item(entry.record) for entry in resolved]
    unconfirmed_count = sum(1 for item in payload.medications if not item.caregiver_confirmed)

    overall_risk = _compute_overall_risk(
        interaction_findings=interaction_findings,
        duplicate_findings=duplicate_findings,
        schedule_findings=schedule_findings,
        missing_info_findings=all_missing_findings,
        unconfirmed_count=unconfirmed_count,
    )

    checklist = _build_safety_checklist(
        unconfirmed_count=unconfirmed_count,
        interaction_findings=interaction_findings,
        duplicate_findings=duplicate_findings,
        schedule_findings=schedule_findings,
    )

    med_names = [f"{m.generic_name} ({m.strength})" for m in confirmed_items]
    slm_result = slm_service.explain_audit(
        overall_risk=overall_risk,
        confirmed_med_names=med_names,
        interaction_findings=interaction_findings,
        duplicate_findings=duplicate_findings,
        schedule_findings=schedule_findings,
        missing_info_findings=all_missing_findings,
        safety_checklist=checklist,
        enable_slm=payload.include_slm_explanation,
    )

    report_id = generate_report_id() if payload.generate_report else None
    audit_response = AuditResponse(
        scan_id=scan_id,
        report_id=report_id,
        audited_at_utc=datetime.now(timezone.utc),
        overall_risk=overall_risk,  # type: ignore[arg-type]
        confirmed_medications=confirmed_items,
        unconfirmed_count=unconfirmed_count,
        interaction_findings=interaction_findings,
        duplicate_findings=duplicate_findings,
        schedule_findings=schedule_findings,
        missing_info_findings=all_missing_findings,
        evidence_references=evidence_refs,
        safety_checklist=checklist,
        slm_explanation=slm_result,
        disclaimer=MEDICAL_DISCLAIMER,
    )

    if report_id is not None:
        pdf_path = report_service.generate_pdf_report(
            report_id=report_id,
            audit=audit_response,
            submitted_inputs=payload.medications,
            detected_pill_count=len(payload.medications),
        )
        alert_count = (
            sum(1 for f in interaction_findings if f.known_pair and f.severity in {"Severe", "Moderate"})
            + len(duplicate_findings)
            + len(schedule_findings)
        )
        scan_repo.save_audit_result(
            scan_id=scan_id,
            report_id=report_id,
            confirmed_names=med_names,
            risk_level=overall_risk,
            alert_count=alert_count,
            pdf_filename=pdf_path.name,
            audit_payload=audit_response.model_dump(mode="json"),
        )

    return audit_response


@router.get("/history", response_model=HistoryResponse, summary="Fetch overview statistics and recent scan history")
async def get_history(
    limit: int = Query(default=20, ge=1, le=100),
    scan_repo: ScanRepository = Depends(get_scan_repo),
) -> HistoryResponse:
    """Return real database-backed scan counts, recent audits, and generated reports."""
    return HistoryResponse(
        stats=scan_repo.get_overview_stats(),
        recent_scans=scan_repo.list_recent_scans(limit=limit),
        reports=scan_repo.list_reports(limit=limit),
    )
