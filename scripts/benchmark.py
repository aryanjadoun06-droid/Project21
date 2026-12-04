"""Measure actual CPU latency for PillVision AI preprocessing, detection, audit, and PDF."""

from __future__ import annotations

import io
from pathlib import Path
import platform
import statistics
import sys
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.core.database import DatabaseManager
from app.models.detector import YoloOnnxDetector, segment_pills_demo_contour
from app.models.schemas import ConfirmedMedicationInput
from app.repositories.drug_repository import DrugRepository
from app.repositories.interaction_repository import InteractionRepository
from app.services.image_processor import ImageProcessor
from app.services.interaction_checker import InteractionChecker
from app.services.report_service import ReportService
from app.services.schedule_checker import ScheduleChecker
from app.services.slm_service import SlmService


def _make_synthetic_tray_image(width: int = 960, height: int = 640) -> bytes:
    img = Image.new("RGB", (width, height), (235, 240, 245))
    draw = ImageDraw.Draw(img)
    draw.ellipse((140, 160, 250, 270), fill=(210, 150, 120))
    draw.ellipse((420, 220, 560, 310), fill=(255, 255, 255))
    draw.ellipse((680, 180, 790, 290), fill=(235, 200, 90))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def main() -> None:
    settings = get_settings()
    raw_bytes = _make_synthetic_tray_image()

    print("=== PillVision AI Local CPU Benchmark ===")
    print(f"Platform:   {platform.platform()}")
    print(f"Processor:  {platform.processor() or 'unknown'}")
    print(f"Python:     {platform.python_version()}")
    print(f"Image size: 960x640 JPEG ({len(raw_bytes)} bytes)")
    print(f"ONNX file:  {settings.weights_path} (exists={settings.weights_path.is_file()})")

    processor = ImageProcessor(settings)
    detector = YoloOnnxDetector(
        weights_path=settings.weights_path,
        confidence_threshold=settings.detection_confidence_threshold,
        iou_threshold=settings.detection_iou_threshold,
        intra_op_threads=settings.onnx_intra_op_threads,
    )

    prep_times: list[float] = []
    det_times: list[float] = []

    for i in range(10):
        t0 = time.perf_counter()
        processed = processor.process_upload(
            raw_bytes=raw_bytes,
            filename="bench.jpg",
            content_type="image/jpeg",
            scan_id=f"bench_{i}",
        )
        prep_times.append((time.perf_counter() - t0) * 1000.0)

        if detector.is_available:
            _, inf_ms = detector.predict(processed.bgr_array)
        else:
            _, inf_ms = segment_pills_demo_contour(processed.bgr_array)
        det_times.append(inf_ms)
        processor.cleanup_scan(f"bench_{i}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        db = DatabaseManager(tmp / "bench.db")
        db.initialize(seed_if_empty=True)
        inter_repo = InteractionRepository(settings.interactions_path)
        inter_checker = InteractionChecker(inter_repo)
        sched_checker = ScheduleChecker(inter_repo)
        slm_service = SlmService(settings)
        rep_service = ReportService(tmp / "reports")

        e2e_times: list[float] = []
        with db.SessionLocal() as session:
            drug_repo = DrugRepository(session)
            meds = [
                ConfirmedMedicationInput(drug_id="DRG-WARF-005", schedule_slot="morning"),
                ConfirmedMedicationInput(drug_id="DRG-ASPR-081", schedule_slot="morning"),
                ConfirmedMedicationInput(drug_id="DRG-METF-500", schedule_slot="morning"),
            ]
            drug_map = drug_repo.get_many_by_ids([m.drug_id for m in meds])

            for i in range(5):
                t0 = time.perf_counter()
                processed = processor.process_upload(
                    raw_bytes=raw_bytes,
                    filename="bench.jpg",
                    content_type="image/jpeg",
                    scan_id=f"e2e_{i}",
                )
                if detector.is_available:
                    detector.predict(processed.bgr_array)
                else:
                    segment_pills_demo_contour(processed.bgr_array)

                resolved, inter, dup, miss, refs = inter_checker.check_medications(
                    submitted_items=meds,
                    drug_records_by_id=drug_map,
                )
                sched, sched_miss = sched_checker.check_schedules(resolved)
                slm_res = slm_service.explain_audit(
                    overall_risk="High",
                    confirmed_med_names=[r.record.generic_name for r in resolved],
                    interaction_findings=inter,
                    duplicate_findings=dup,
                    schedule_findings=sched,
                    missing_info_findings=miss + sched_miss,
                    safety_checklist=["Verify with pharmacist."],
                    enable_slm=False,
                )
                from app.api.routes.audit import MEDICAL_DISCLAIMER
                from app.models.schemas import AuditResponse
                from app.services.drug_matching import to_drug_item
                from datetime import datetime, timezone

                audit_obj = AuditResponse(
                    scan_id=f"e2e_{i}",
                    report_id=f"rep_{i}",
                    audited_at_utc=datetime.now(timezone.utc),
                    overall_risk="High",
                    confirmed_medications=[to_drug_item(r.record) for r in resolved],
                    unconfirmed_count=0,
                    interaction_findings=inter,
                    duplicate_findings=dup,
                    schedule_findings=sched,
                    missing_info_findings=miss + sched_miss,
                    evidence_references=refs,
                    safety_checklist=["Verify with pharmacist."],
                    slm_explanation=slm_res,
                    disclaimer=MEDICAL_DISCLAIMER,
                )
                rep_service.generate_pdf_report(
                    report_id=f"rep_{i}",
                    audit=audit_obj,
                    submitted_inputs=meds,
                    detected_pill_count=3,
                )
                e2e_times.append((time.perf_counter() - t0) * 1000.0)
        db.engine.dispose()

    mode_label = "YOLO ONNX" if detector.is_available else "OpenCV Demo Contour (best.onnx missing)"
    print(f"Preprocess median latency: {statistics.median(prep_times):.2f} ms")
    print(f"Detection ({mode_label}) median latency: {statistics.median(det_times):.2f} ms")
    print(f"End-to-end (detect + audit + PDF, SLM off) median latency: {statistics.median(e2e_times):.2f} ms")


if __name__ == "__main__":
    main()
