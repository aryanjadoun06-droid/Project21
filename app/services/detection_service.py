"""Service orchestrating image preprocessing, pill detection, annotation, and cleanup."""

from __future__ import annotations

import base64
import cv2
import numpy as np

from app.config import Settings
from app.core.security import generate_scan_id
from app.models.detector import (
    RawDetection,
    YoloOnnxDetector,
    segment_pills_demo_contour,
)
from app.models.schemas import BoundingBox, DetectedPill, DetectionResponse, DrugItem
from app.repositories.drug_repository import DrugRepository
from app.repositories.scan_repository import ScanRepository
from app.services.image_processor import ImageProcessor


def _record_to_drug_item(record) -> DrugItem:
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


class DetectionService:
    """Runs multi-pill detection and builds annotated results without retaining raw images."""

    def __init__(
        self,
        *,
        settings: Settings,
        image_processor: ImageProcessor,
        detector: YoloOnnxDetector,
    ) -> None:
        self.settings = settings
        self.image_processor = image_processor
        self.detector = detector
        self._annotated_cache: dict[str, bytes] = {}

    def get_annotated_image_bytes(self, scan_id: str) -> bytes | None:
        """Retrieve ephemeral annotated image PNG bytes for an active session scan."""
        return self._annotated_cache.get(scan_id)

    def clear_cached_scan(self, scan_id: str) -> None:
        """Delete cached annotated image and any temporary files for privacy."""
        self._annotated_cache.pop(scan_id, None)
        self.image_processor.cleanup_scan(scan_id)

    def detect_from_upload(
        self,
        *,
        raw_bytes: bytes,
        filename: str | None,
        content_type: str | None,
        drug_repo: DrugRepository,
        scan_repo: ScanRepository | None = None,
        demo_mode: bool = False,
        confidence_threshold: float | None = None,
    ) -> DetectionResponse:
        """Validate upload, run ONNX YOLO (or explicit demo contour mode), and return candidates."""
        scan_id = generate_scan_id()
        threshold = (
            self.settings.detection_confidence_threshold
            if confidence_threshold is None
            else confidence_threshold
        )

        processed = self.image_processor.process_upload(
            raw_bytes=raw_bytes,
            filename=filename,
            content_type=content_type,
            scan_id=scan_id,
        )

        # Case 1: Trained ONNX model is missing and demo_mode is NOT enabled
        if not self.detector.is_available and not demo_mode:
            if not self.settings.retain_uploaded_images:
                self.image_processor.cleanup_scan(scan_id)
            return DetectionResponse(
                scan_id=scan_id,
                model_available=False,
                model_mode="unavailable",
                is_demo_prediction=False,
                status_message=(
                    "Trained pill detection weights (best.onnx) are not installed. "
                    "Supply app/weights/best.onnx for real YOLO inference, or enable "
                    "explicit Demo Segmentation Mode for UI/workflow testing."
                ),
                required_model_info=self.detector.required_model_specification(),
                image_width=processed.width,
                image_height=processed.height,
                detection_count=0,
                confidence_threshold=threshold,
                inference_time_ms=0.0,
                detections=[],
                image_retained=self.settings.retain_uploaded_images,
            )

        # Case 2: Run either real YOLO ONNX or explicitly requested OpenCV contour demo
        if self.detector.is_available:
            raw_detections, inference_ms = self.detector.predict(
                processed.bgr_array,
                conf_threshold=threshold,
            )
            model_mode = "yolo_onnx"
            is_demo = False
            status_message = (
                f"Detected {len(raw_detections)} pill instance(s) using local YOLO ONNX."
                if raw_detections
                else "No pills detected above the configured confidence threshold."
            )
        else:
            raw_detections, inference_ms = segment_pills_demo_contour(processed.bgr_array)
            model_mode = "demo_cv_contour"
            is_demo = True
            status_message = (
                f"DEMO MODE (weights/best.onnx missing): OpenCV contour segmentation found "
                f"{len(raw_detections)} candidate pill region(s). Please manually assign medications."
            )

        detected_pills: list[DetectedPill] = []
        for idx, det in enumerate(raw_detections, start=1):
            det_id = f"{scan_id}_p{idx}"
            uncertain = is_demo or det.confidence < max(threshold, 0.65)
            candidates = (
                []
                if is_demo
                else [_record_to_drug_item(r) for r in drug_repo.find_candidates_for_class(det.predicted_class)]
            )

            if is_demo:
                match_status = "demo_unidentified"
                note = "Demo segmentation only; manual caregiver selection required."
            elif len(candidates) == 1 and not uncertain:
                match_status = "matched_candidate"
                note = "Single candidate matched in local database; caregiver confirmation required."
            elif len(candidates) >= 1:
                match_status = "multiple_candidates" if len(candidates) > 1 else "matched_candidate"
                note = (
                    "Low confidence prediction — verify visually before confirming."
                    if uncertain
                    else "Review candidate(s) and confirm manually."
                )
            else:
                match_status = "unidentified"
                note = "No matching medication record found in local catalogue."

            detected_pills.append(
                DetectedPill(
                    detection_id=det_id,
                    bbox=BoundingBox(x1=det.x1, y1=det.y1, x2=det.x2, y2=det.y2),
                    predicted_class=det.predicted_class,
                    confidence=det.confidence,
                    uncertain=uncertain,
                    matching_status=match_status,
                    candidates=candidates,
                    confirmed_drug_id=None,
                    notes=note,
                )
            )

        annotated_bgr = self._draw_annotations(
            processed.bgr_array,
            raw_detections,
            detected_pills,
            is_demo=is_demo,
        )
        png_bytes = self.image_processor.encode_annotated_png_bytes(annotated_bgr)
        # Keep bounded in-memory cache (max 10 recent scans) for /annotated endpoint
        if len(self._annotated_cache) >= 10:
            oldest_key = next(iter(self._annotated_cache))
            self._annotated_cache.pop(oldest_key, None)
        self._annotated_cache[scan_id] = png_bytes

        data_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")

        if scan_repo is not None:
            scan_repo.upsert_scan_detection(scan_id=scan_id, pill_count=len(detected_pills))

        if not self.settings.retain_uploaded_images:
            self.image_processor.cleanup_scan(scan_id)

        return DetectionResponse(
            scan_id=scan_id,
            model_available=self.detector.is_available,
            model_mode=model_mode,
            is_demo_prediction=is_demo,
            status_message=status_message,
            required_model_info=None if self.detector.is_available else self.detector.required_model_specification(),
            image_width=processed.width,
            image_height=processed.height,
            detection_count=len(detected_pills),
            confidence_threshold=threshold,
            inference_time_ms=inference_ms,
            detections=detected_pills,
            annotated_image_data_url=data_url,
            annotated_image_ref=f"/api/detect/{scan_id}/annotated",
            image_retained=self.settings.retain_uploaded_images,
        )

    @staticmethod
    def _draw_annotations(
        bgr_image: np.ndarray,
        raw_detections: list[RawDetection],
        detected_pills: list[DetectedPill],
        *,
        is_demo: bool,
    ) -> np.ndarray:
        """Draw bounding boxes, IDs, and confidence labels onto a copy of the image."""
        canvas = bgr_image.copy()
        for idx, (raw, pill) in enumerate(zip(raw_detections, detected_pills), start=1):
            if is_demo:
                color = (0, 140, 230)  # Amber-orange for demo segmentation
            elif pill.uncertain:
                color = (0, 165, 255)  # Orange for uncertain confidence
            else:
                color = (165, 111, 29)  # Medical blue in BGR

            cv2.rectangle(canvas, (raw.x1, raw.y1), (raw.x2, raw.y2), color, 2)
            label = f"#{idx} {raw.predicted_class} ({raw.confidence:.0%})"
            if is_demo:
                label = f"#{idx} [DEMO] {raw.confidence:.0%}"

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            text_y = max(th + 8, raw.y1)
            cv2.rectangle(
                canvas,
                (raw.x1, text_y - th - 8),
                (min(canvas.shape[1] - 1, raw.x1 + tw + 8), text_y),
                color,
                -1,
            )
            cv2.putText(
                canvas,
                label,
                (raw.x1 + 4, text_y - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return canvas
