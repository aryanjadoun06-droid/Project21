"""Tests for image validation, preprocessing, YOLO ONNX decoding, and cleanup."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.models.detector import YoloOnnxDetector
from tests.conftest import make_pill_tray_png


def test_missing_weights_returns_honest_unavailable_status(client: TestClient) -> None:
    png_bytes = make_pill_tray_png(pill_count=2)
    res = client.post(
        "/api/detect",
        files={"file": ("tray.png", png_bytes, "image/png")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["model_available"] is False
    assert body["model_mode"] == "unavailable"
    assert body["detection_count"] == 0
    assert body["detections"] == []
    assert body["required_model_info"] is not None
    assert "best.onnx" in body["status_message"]


def test_demo_contour_mode_detects_multiple_pills_and_marks_demo(client: TestClient) -> None:
    png_bytes = make_pill_tray_png(pill_count=3)
    res = client.post(
        "/api/detect?demo_mode=true",
        files={"file": ("tray.png", png_bytes, "image/png")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["model_available"] is False
    assert body["model_mode"] == "demo_cv_contour"
    assert body["is_demo_prediction"] is True
    assert body["detection_count"] == 3
    assert body["annotated_image_data_url"].startswith("data:image/png;base64,")
    for det in body["detections"]:
        assert det["uncertain"] is True
        assert det["matching_status"] == "demo_unidentified"
        assert det["predicted_class"] == "unidentified_pill"


def test_demo_contour_mode_handles_no_pill_blank_image(client: TestClient) -> None:
    blank_png = make_pill_tray_png(pill_count=0)
    res = client.post(
        "/api/detect?demo_mode=true",
        files={"file": ("empty.png", blank_png, "image/png")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["detection_count"] == 0
    assert body["detections"] == []


def test_rejects_invalid_extension_and_spoofed_magic_bytes(client: TestClient) -> None:
    bad_ext = client.post(
        "/api/detect",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert bad_ext.status_code == 400
    assert bad_ext.json()["error"] == "validation_error"

    spoofed = client.post(
        "/api/detect",
        files={"file": ("fake.jpg", b"NOT_A_REAL_JPEG_BYTES_1234", "image/jpeg")},
    )
    assert spoofed.status_code == 400
    assert spoofed.json()["error"] == "validation_error"


def test_rejects_corrupt_png_image(client: TestClient) -> None:
    corrupt_png = b"\x89PNG\r\n\x1a\n" + b"corrupted_chunk_payload"
    res = client.post(
        "/api/detect",
        files={"file": ("corrupt.png", corrupt_png, "image/png")},
    )
    assert res.status_code == 422
    assert res.json()["error"] == "invalid_image"


def test_automatic_image_cleanup_leaves_no_temp_photos(test_settings: Settings) -> None:
    app = create_app(test_settings)
    with TestClient(app) as local_client:
        res = local_client.post(
            "/api/detect?demo_mode=true",
            files={"file": ("tray.png", make_pill_tray_png(2), "image/png")},
        )
        assert res.status_code == 200
        scan_id = res.json()["scan_id"]
        assert not (test_settings.data_dir / "tmp" / scan_id).exists()

        # Verify annotated endpoint works during active session, then DELETE clears it
        ann_res = local_client.get(f"/api/detect/{scan_id}/annotated")
        assert ann_res.status_code == 200
        assert ann_res.headers["content-type"] == "image/png"

        del_res = local_client.delete(f"/api/detect/{scan_id}")
        assert del_res.status_code == 200
        after_del = local_client.get(f"/api/detect/{scan_id}/annotated")
        assert after_del.status_code == 404


def test_yolo_output_decoder_handles_nms_and_class_mapping(tmp_path: Path) -> None:
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    (weights_dir / "classes.json").write_text(
        json.dumps({"0": "warfarin_5mg", "1": "aspirin_81mg"}),
        encoding="utf-8",
    )

    detector = YoloOnnxDetector(weights_path=weights_dir / "best.onnx", confidence_threshold=0.45)
    detector._class_names = {0: "warfarin_5mg", 1: "aspirin_81mg"}

    # Construct synthetic YOLOv8 output tensor shape (1, 4 + 2, 3):
    # anchor 0: high-conf warfarin box at center (320, 320), size 80x80
    # anchor 1: overlapping lower-conf warfarin box (should be suppressed by NMS)
    # anchor 2: low-conf aspirin box below 0.45 threshold (should be filtered out)
    tensor = np.zeros((1, 6, 3), dtype=np.float32)
    tensor[0, :4, 0] = [320.0, 320.0, 80.0, 80.0]
    tensor[0, 4, 0] = 0.91
    tensor[0, :4, 1] = [324.0, 322.0, 82.0, 78.0]
    tensor[0, 4, 1] = 0.62
    tensor[0, :4, 2] = [100.0, 100.0, 50.0, 50.0]
    tensor[0, 5, 2] = 0.30

    detections = detector._decode_yolo_output(
        tensor,
        orig_shape=(480, 640),
        ratio=1.0,
        pad=(0.0, 80.0),
        conf_threshold=0.45,
    )
    assert len(detections) == 1
    assert detections[0].predicted_class == "warfarin_5mg"
    assert detections[0].confidence >= 0.9
