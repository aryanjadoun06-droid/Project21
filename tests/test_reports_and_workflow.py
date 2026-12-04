"""End-to-end integration test covering upload, detection, matching, audit, PDF, history, and voice."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.conftest import make_pill_tray_png


def test_complete_end_to_end_scan_to_pdf_and_voice_workflow(client: TestClient) -> None:
    # 1. Upload & detect in explicit demo mode
    detect_res = client.post(
        "/api/detect?demo_mode=true",
        files={"file": ("patient_pills.png", make_pill_tray_png(2), "image/png")},
    )
    assert detect_res.status_code == 200
    detect_data = detect_res.json()
    scan_id = detect_data["scan_id"]
    assert detect_data["detection_count"] == 2

    # 2. Match & confirm candidates manually
    match_res = client.post(
        "/api/drugs/match",
        json={
            "scan_id": scan_id,
            "detections": [
                {
                    "detection_id": detect_data["detections"][0]["detection_id"],
                    "predicted_class": detect_data["detections"][0]["predicted_class"],
                    "confidence": detect_data["detections"][0]["confidence"],
                    "manual_drug_id": "DRG-CLOP-075",
                },
                {
                    "detection_id": detect_data["detections"][1]["detection_id"],
                    "predicted_class": detect_data["detections"][1]["predicted_class"],
                    "confidence": detect_data["detections"][1]["confidence"],
                    "manual_drug_id": "DRG-OMEP-020",
                },
            ],
        },
    )
    assert match_res.status_code == 200
    assert match_res.json()["confirmed_count"] == 2

    # 3. Run Safety Audit (Clopidogrel + Omeprazole -> Severe interaction)
    audit_res = client.post(
        "/api/audit",
        json={
            "scan_id": scan_id,
            "medications": [
                {
                    "detection_id": detect_data["detections"][0]["detection_id"],
                    "drug_id": "DRG-CLOP-075",
                    "predicted_class": "unidentified_pill",
                    "confidence": 0.55,
                    "caregiver_confirmed": True,
                    "schedule_slot": "morning",
                },
                {
                    "detection_id": detect_data["detections"][1]["detection_id"],
                    "drug_id": "DRG-OMEP-020",
                    "predicted_class": "unidentified_pill",
                    "confidence": 0.52,
                    "caregiver_confirmed": True,
                    "schedule_slot": "morning",
                },
            ],
            "include_slm_explanation": False,
            "generate_report": True,
        },
    )
    assert audit_res.status_code == 200
    audit_data = audit_res.json()
    report_id = audit_data["report_id"]
    assert report_id is not None
    assert audit_data["overall_risk"] == "High"

    # 4. Download PDF Report
    pdf_res = client.get(f"/api/report/{report_id}")
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    assert pdf_res.content[:5] == b"%PDF-"
    assert len(pdf_res.content) > 1500

    # 5. Check History & Overview stats reflect real DB rows
    hist_res = client.get("/api/history")
    assert hist_res.status_code == 200
    hist_data = hist_res.json()
    assert hist_data["stats"]["total_scans"] >= 1
    assert hist_data["stats"]["reports_generated"] >= 1
    assert any(r["report_id"] == report_id for r in hist_data["reports"])

    # 6. Voice summary endpoint returns spoken text (and WAV if pyttsx3 succeeds)
    voice_res = client.post("/api/voice", json={"report_id": report_id})
    assert voice_res.status_code == 200
    voice_data = voice_res.json()
    assert "Clopidogrel" in voice_data["spoken_text"]
    if voice_data["audio_available"]:
        wav_res = client.get(voice_data["audio_url"])
        assert wav_res.status_code == 200
        assert wav_res.content[:4] == b"RIFF"
