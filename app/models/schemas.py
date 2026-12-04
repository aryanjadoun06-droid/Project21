"""Shared Pydantic schemas for PillVision AI API endpoints and internal services."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.core.security import sanitize_untrusted_text


class ComponentStatus(BaseModel):
    """Health status for an individual local subsystem."""

    available: bool
    status: Literal["ready", "missing", "unavailable", "not_initialized"]
    detail: str


class HealthResponse(BaseModel):
    """Response schema for GET /api/health."""

    status: Literal["ok", "degraded"]
    app_name: str
    version: str
    environment: str
    timestamp_utc: datetime
    offline_only: bool = Field(
        description="True when all configured inference endpoints are local-only."
    )
    components: dict[str, ComponentStatus]


# --- Drug Catalogue & Matching ---


class DrugItem(BaseModel):
    """Medication record returned from the local SQLite catalogue."""

    drug_id: str
    yolo_class_label: str
    generic_name: str
    brand_name: str | None = None
    active_ingredient: str
    strength: str
    pill_shape: str
    pill_color: str
    imprint: str
    drug_class: str
    identification_reference: str
    database_source: str
    timing_guidance: str = ""


class DrugListResponse(BaseModel):
    """Response for GET /api/drugs."""

    total: int
    drugs: list[DrugItem]


# --- Detection ---


class BoundingBox(BaseModel):
    """Pixel coordinates [x1, y1, x2, y2] in the normalized image."""

    x1: int = Field(ge=0)
    y1: int = Field(ge=0)
    x2: int = Field(ge=0)
    y2: int = Field(ge=0)


class DetectedPill(BaseModel):
    """Single detected pill instance with model prediction vs confirmation state."""

    detection_id: str
    bbox: BoundingBox
    predicted_class: str
    confidence: float = Field(ge=0.0, le=1.0)
    uncertain: bool
    matching_status: Literal[
        "matched_candidate",
        "multiple_candidates",
        "unidentified",
        "caregiver_confirmed",
        "demo_unidentified",
    ]
    candidates: list[DrugItem] = Field(default_factory=list)
    confirmed_drug_id: str | None = None
    notes: str | None = None


class DetectionResponse(BaseModel):
    """Response schema for POST /api/detect."""

    scan_id: str
    model_available: bool
    model_mode: Literal["yolo_onnx", "demo_cv_contour", "unavailable"]
    is_demo_prediction: bool = False
    status_message: str
    required_model_info: dict[str, object] | None = None
    image_width: int
    image_height: int
    detection_count: int
    confidence_threshold: float
    inference_time_ms: float
    detections: list[DetectedPill] = Field(default_factory=list)
    annotated_image_data_url: str | None = None
    annotated_image_ref: str | None = None
    image_retained: bool = False


class DetectionMatchInput(BaseModel):
    """Input row for POST /api/drugs/match."""

    detection_id: str = Field(min_length=1, max_length=64)
    predicted_class: str = Field(default="unknown", max_length=80)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    manual_drug_id: str | None = Field(default=None, max_length=64)

    @field_validator("predicted_class", mode="before")
    @classmethod
    def _clean_predicted(cls, value: str) -> str:
        return sanitize_untrusted_text(str(value), max_length=80)


class DrugMatchRequest(BaseModel):
    """Request schema for POST /api/drugs/match."""

    scan_id: str | None = Field(default=None, max_length=64)
    detections: list[DetectionMatchInput] = Field(min_length=1)


class MatchedDetectionResult(BaseModel):
    """Candidate resolution result keeping model prediction separate from caregiver confirmation."""

    detection_id: str
    predicted_class: str
    model_confidence: float
    confirmed_drug_id: str | None = None
    confirmed_drug: DrugItem | None = None
    candidates: list[DrugItem] = Field(default_factory=list)
    matching_status: Literal[
        "caregiver_confirmed",
        "matched_candidate",
        "multiple_candidates",
        "unidentified",
    ]
    uncertain: bool
    uncertainty_reason: str | None = None


class DrugMatchResponse(BaseModel):
    """Response schema for POST /api/drugs/match."""

    scan_id: str | None = None
    results: list[MatchedDetectionResult]
    confirmed_count: int
    uncertain_count: int


# --- Safety Audit & Local SLM ---


class ConfirmedMedicationInput(BaseModel):
    """Confirmed or candidate medication submitted for safety audit."""

    detection_id: str | None = Field(default=None, max_length=64)
    drug_id: str = Field(min_length=1, max_length=64)
    predicted_class: str | None = Field(default=None, max_length=80)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    caregiver_confirmed: bool = True
    schedule_slot: Literal["morning", "afternoon", "evening", "bedtime", "unspecified"] = (
        "unspecified"
    )
    schedule_time: str | None = Field(default=None, max_length=16)
    instructions: str | None = Field(default=None, max_length=200)

    @field_validator("instructions", "schedule_time", mode="before")
    @classmethod
    def _clean_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = sanitize_untrusted_text(value, max_length=200)
        return cleaned or None


class AuditRequest(BaseModel):
    """Request schema for POST /api/audit."""

    scan_id: str | None = Field(default=None, max_length=64)
    medications: list[ConfirmedMedicationInput] = Field(min_length=1)
    include_slm_explanation: bool = True
    generate_report: bool = True


class InteractionFinding(BaseModel):
    """Pairwise drug-drug interaction finding from the local verified dataset."""

    drug_a: str
    drug_b: str
    active_ingredient_a: str
    active_ingredient_b: str
    severity: Literal["Minor", "Moderate", "Severe", "Unknown / insufficient evidence"]
    description: str
    evidence_source: str
    recommended_action: str
    known_pair: bool


class DuplicateFinding(BaseModel):
    """Duplicate medication or duplicate active ingredient alert."""

    finding_type: Literal["duplicate_medication", "duplicate_active_ingredient"]
    severity: Literal["Moderate", "Severe"]
    item_name: str
    involved_drugs: list[str]
    message: str
    recommended_action: str


class ScheduleFinding(BaseModel):
    """Verified schedule conflict or missing timing information."""

    severity: Literal["Minor", "Moderate", "Info"]
    involved_drugs: list[str]
    message: str
    evidence_source: str | None = None


class MissingInfoFinding(BaseModel):
    """Unconfirmed pill, missing strength/schedule, or unknown drug record."""

    severity: Literal["Moderate", "Info"]
    subject: str
    message: str


class SlmExplanationPayload(BaseModel):
    """Strict JSON schema validated on every Ollama SLM output (or deterministic fallback)."""

    summary: str = Field(min_length=10, max_length=800)
    key_warnings: list[str] = Field(default_factory=list, max_length=10)
    caregiver_checklist: list[str] = Field(default_factory=list, max_length=10)
    questions_for_pharmacist: list[str] = Field(default_factory=list, max_length=6)


class SlmExplanationResult(BaseModel):
    """Explanation metadata indicating whether local Ollama or deterministic fallback produced it."""

    status: Literal["ollama_verified", "deterministic_fallback", "disabled"]
    model_used: str | None = None
    fallback_reason: str | None = None
    explanation: SlmExplanationPayload


class AuditResponse(BaseModel):
    """Response schema for POST /api/audit."""

    scan_id: str
    report_id: str | None = None
    audited_at_utc: datetime
    overall_risk: Literal["Low", "Moderate", "High", "Requires Verification"]
    confirmed_medications: list[DrugItem]
    unconfirmed_count: int
    interaction_findings: list[InteractionFinding]
    duplicate_findings: list[DuplicateFinding]
    schedule_findings: list[ScheduleFinding]
    missing_info_findings: list[MissingInfoFinding]
    evidence_references: list[str]
    safety_checklist: list[str]
    slm_explanation: SlmExplanationResult
    disclaimer: str


# --- History, Reports & Voice ---


class HistoryResponse(BaseModel):
    """Response schema for GET /api/history."""

    stats: dict[str, int]
    recent_scans: list[dict[str, object]]
    reports: list[dict[str, object]]


class VoiceSummaryRequest(BaseModel):
    """Request schema for POST /api/voice."""

    report_id: str | None = Field(default=None, max_length=64)
    text: str | None = Field(default=None, max_length=1500)

    @field_validator("text", mode="before")
    @classmethod
    def _clean_voice_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return sanitize_untrusted_text(value, max_length=1500)


class VoiceSummaryResponse(BaseModel):
    """Response schema for POST /api/voice."""

    voice_id: str | None = None
    audio_available: bool
    audio_url: str | None = None
    spoken_text: str
    engine: str
    detail: str
