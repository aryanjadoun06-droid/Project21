"""Drug candidate matching and caregiver manual confirmation service."""

from __future__ import annotations

from app.core.database import DrugRecord
from app.models.schemas import (
    DrugItem,
    DrugMatchRequest,
    DrugMatchResponse,
    MatchedDetectionResult,
)
from app.repositories.drug_repository import DrugRepository


def to_drug_item(record: DrugRecord) -> DrugItem:
    """Convert a SQLAlchemy DrugRecord into an API DrugItem schema."""
    return DrugItem(
        drug_id=record.drug_id,
        yolo_class_label=record.yolo_class_label,
        generic_name=record.generic_name,
        brand_name=record.brand_name,
        active_ingredient=record.active_ingredient,
        strength=record.strength,
        pill_shape=record.pill_shape,
        pill_color=record.pill_color,
        imprint=record.imprint,
        drug_class=record.drug_class,
        identification_reference=record.identification_reference,
        database_source=record.database_source,
        timing_guidance=record.timing_guidance,
    )


class DrugMatchingService:
    """Resolves detection classes to candidate drugs and records manual confirmations."""

    def __init__(self, confidence_threshold: float = 0.65) -> None:
        self.confidence_threshold = confidence_threshold

    def match_detections(
        self,
        request: DrugMatchRequest,
        drug_repo: DrugRepository,
    ) -> DrugMatchResponse:
        """Map detections to candidates while keeping predictions separate from confirmations."""
        results: list[MatchedDetectionResult] = []
        confirmed_count = 0
        uncertain_count = 0

        for det in request.detections:
            candidates = [
                to_drug_item(rec)
                for rec in drug_repo.find_candidates_for_class(det.predicted_class)
            ]

            confirmed_drug: DrugItem | None = None
            confirmed_drug_id: str | None = None
            uncertainty_reason: str | None = None

            if det.manual_drug_id:
                record = drug_repo.get_by_drug_id(det.manual_drug_id)
                if record is not None:
                    confirmed_drug = to_drug_item(record)
                    confirmed_drug_id = confirmed_drug.drug_id
                    if all(c.drug_id != confirmed_drug.drug_id for c in candidates):
                        candidates.insert(0, confirmed_drug)
                    matching_status = "caregiver_confirmed"
                    uncertain = False
                    confirmed_count += 1
                else:
                    matching_status = "unidentified"
                    uncertain = True
                    uncertainty_reason = (
                        f"Selected drug ID '{det.manual_drug_id}' was not found in the local catalogue."
                    )
                    uncertain_count += 1
            else:
                low_conf = det.confidence < self.confidence_threshold
                if len(candidates) == 1 and not low_conf:
                    matching_status = "matched_candidate"
                    uncertain = True
                    uncertainty_reason = (
                        "Single candidate matched from model prediction, awaiting caregiver confirmation."
                    )
                elif len(candidates) >= 1:
                    matching_status = (
                        "multiple_candidates" if len(candidates) > 1 else "matched_candidate"
                    )
                    uncertain = True
                    uncertainty_reason = (
                        "Low model confidence; visual inspection required."
                        if low_conf
                        else "Multiple visually or lexically similar candidates exist."
                    )
                else:
                    matching_status = "unidentified"
                    uncertain = True
                    uncertainty_reason = "No matching medication found for predicted class."
                uncertain_count += 1

            results.append(
                MatchedDetectionResult(
                    detection_id=det.detection_id,
                    predicted_class=det.predicted_class,
                    model_confidence=det.confidence,
                    confirmed_drug_id=confirmed_drug_id,
                    confirmed_drug=confirmed_drug,
                    candidates=candidates,
                    matching_status=matching_status,
                    uncertain=uncertain,
                    uncertainty_reason=uncertainty_reason,
                )
            )

        return DrugMatchResponse(
            scan_id=request.scan_id,
            results=results,
            confirmed_count=confirmed_count,
            uncertain_count=uncertain_count,
        )
