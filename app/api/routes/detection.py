"""Multi-pill image upload and detection API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Query, Response, UploadFile

from app.api.deps import get_detection_service, get_drug_repo, get_scan_repo
from app.core.exceptions import ResourceNotFoundError
from app.core.security import validate_safe_identifier
from app.models.schemas import DetectionResponse
from app.repositories.drug_repository import DrugRepository
from app.repositories.scan_repository import ScanRepository
from app.services.detection_service import DetectionService

router = APIRouter()


@router.post("/detect", response_model=DetectionResponse, summary="Detect pills in an uploaded image")
async def detect_pills(
    file: UploadFile = File(..., description="JPG, JPEG, or PNG photograph of loose oral pills"),
    demo_mode: bool = Query(
        default=False,
        description="Explicitly allow OpenCV contour demo segmentation if best.onnx is missing.",
    ),
    confidence_threshold: float | None = Query(
        default=None,
        ge=0.05,
        le=0.99,
        description="Optional override for detection confidence threshold.",
    ),
    detection_service: DetectionService = Depends(get_detection_service),
    drug_repo: DrugRepository = Depends(get_drug_repo),
    scan_repo: ScanRepository = Depends(get_scan_repo),
) -> DetectionResponse:
    """Validate uploaded image locally, run ONNX YOLO detection, and return candidates."""
    raw_bytes = await file.read()
    return detection_service.detect_from_upload(
        raw_bytes=raw_bytes,
        filename=file.filename,
        content_type=file.content_type,
        drug_repo=drug_repo,
        scan_repo=scan_repo,
        demo_mode=demo_mode,
        confidence_threshold=confidence_threshold,
    )


@router.get(
    "/detect/{scan_id}/annotated",
    summary="Fetch ephemeral annotated detection PNG",
    responses={200: {"content": {"image/png": {}}}},
)
async def get_annotated_detection_image(
    scan_id: str,
    detection_service: DetectionService = Depends(get_detection_service),
) -> Response:
    """Return the bounding-box annotated image for an active session scan."""
    safe_id = validate_safe_identifier(scan_id, label="scan_id")
    png_bytes = detection_service.get_annotated_image_bytes(safe_id)
    if png_bytes is None:
        raise ResourceNotFoundError(
            f"Annotated image for scan '{safe_id}' is no longer cached (privacy cleanup active)."
        )
    return Response(content=png_bytes, media_type="image/png")


@router.delete("/detect/{scan_id}", summary="Clear cached image artifacts for a scan")
async def cleanup_scan_artifacts(
    scan_id: str,
    detection_service: DetectionService = Depends(get_detection_service),
) -> dict[str, str]:
    """Explicitly purge any ephemeral image buffers or temp files for a scan."""
    safe_id = validate_safe_identifier(scan_id, label="scan_id")
    detection_service.clear_cached_scan(safe_id)
    return {"status": "cleaned", "scan_id": safe_id}
