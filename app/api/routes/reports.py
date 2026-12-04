"""PDF safety report download and offline voice summary endpoints."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse

from app.api.deps import get_app_settings, get_scan_repo, get_voice_service
from app.config import Settings
from app.core.exceptions import ResourceNotFoundError, ValidationError
from app.core.security import validate_safe_identifier
from app.models.schemas import VoiceSummaryRequest, VoiceSummaryResponse
from app.repositories.scan_repository import ScanRepository
from app.services.voice_service import VoiceService

router = APIRouter()


@router.get("/report/{report_id}", summary="Download PDF safety report")
async def download_report(
    report_id: str,
    settings: Settings = Depends(get_app_settings),
    scan_repo: ScanRepository = Depends(get_scan_repo),
) -> FileResponse:
    """Serve a generated PDF report by report_id."""
    safe_id = validate_safe_identifier(report_id, label="report_id")
    record = scan_repo.get_report(safe_id)
    pdf_path = settings.reports_dir / (record.pdf_filename if record else f"{safe_id}.pdf")
    if not pdf_path.is_file():
        raise ResourceNotFoundError(f"Safety report '{safe_id}' was not found.")
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=f"PillVision_Safety_Report_{safe_id}.pdf",
    )


@router.post("/voice", response_model=VoiceSummaryResponse, summary="Generate offline voice summary")
async def generate_voice_summary(
    payload: VoiceSummaryRequest,
    scan_repo: ScanRepository = Depends(get_scan_repo),
    voice_service: VoiceService = Depends(get_voice_service),
) -> VoiceSummaryResponse:
    """Synthesize an offline WAV voice summary from an audit report or supplied text."""
    spoken_text = payload.text

    if payload.report_id:
        safe_id = validate_safe_identifier(payload.report_id, label="report_id")
        record = scan_repo.get_report(safe_id)
        if record is None:
            raise ResourceNotFoundError(f"Report '{safe_id}' was not found for voice summary.")
        audit_data = json.loads(record.audit_payload_json)
        summary = audit_data.get("slm_explanation", {}).get("explanation", {}).get("summary", "")
        risk = audit_data.get("overall_risk", "Unknown")
        meds = [m.get("generic_name", "") for m in audit_data.get("confirmed_medications", [])]
        spoken_text = (
            f"PillVision AI safety summary. Overall status: {risk}. "
            f"Reviewed medications: {', '.join(meds) if meds else 'none'}. "
            f"{summary} Always confirm changes with a licensed pharmacist."
        )

    if not spoken_text:
        raise ValidationError("Provide either 'report_id' or 'text' to generate a voice summary.")

    return voice_service.synthesize_summary(spoken_text)


@router.get("/voice/{voice_id}", summary="Stream generated offline WAV audio")
async def get_voice_audio(
    voice_id: str,
    settings: Settings = Depends(get_app_settings),
) -> FileResponse:
    """Serve a locally generated offline WAV speech file."""
    safe_id = validate_safe_identifier(voice_id, label="voice_id")
    wav_path: Path = settings.reports_dir / f"{safe_id}.wav"
    if not wav_path.is_file():
        raise ResourceNotFoundError(f"Audio summary '{safe_id}' was not found.")
    return FileResponse(
        path=str(wav_path),
        media_type="audio/wav",
        filename=f"{safe_id}.wav",
    )
