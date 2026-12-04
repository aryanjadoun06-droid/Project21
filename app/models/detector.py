"""YOLO ONNX Runtime detector with honest missing-weights handling and optional contour demo."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Sequence

import cv2
import numpy as np
import onnxruntime as ort


@dataclass(frozen=True)
class RawDetection:
    """Single bounding box output from the CV detector."""

    x1: int
    y1: int
    x2: int
    y2: int
    class_id: int
    predicted_class: str
    confidence: float


class YoloOnnxDetector:
    """CPU-optimized ONNX Runtime inference wrapper for YOLOv8/YOLO11 pill detection."""

    def __init__(
        self,
        *,
        weights_path: Path,
        confidence_threshold: float = 0.45,
        iou_threshold: float = 0.45,
        intra_op_threads: int = 4,
    ) -> None:
        self.weights_path = weights_path
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.intra_op_threads = intra_op_threads
        self._session: ort.InferenceSession | None = None
        self._input_name: str | None = None
        self._input_size: tuple[int, int] = (640, 640)
        self._class_names: dict[int, str] = {}
        self._load_error: str | None = None

        self._try_load()

    @property
    def is_available(self) -> bool:
        return self._session is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def class_names(self) -> dict[int, str]:
        return dict(self._class_names)

    def _try_load(self) -> None:
        """Load ONNX session once at initialization if weights exist."""
        if not self.weights_path.is_file() or self.weights_path.stat().st_size == 0:
            self._load_error = (
                f"Model weights not found at '{self.weights_path}'. "
                "Export a trained YOLOv8n/YOLO11n model to ONNX format as best.onnx."
            )
            return

        try:
            options = ort.SessionOptions()
            options.intra_op_num_threads = self.intra_op_threads
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            self._session = ort.InferenceSession(
                str(self.weights_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            input_meta = self._session.get_inputs()[0]
            self._input_name = input_meta.name
            shape = input_meta.shape
            if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
                self._input_size = (shape[2], shape[3])

            self._class_names = self._load_class_names()
            self._load_error = None
        except Exception as exc:  # pragma: no cover - defensive guard for corrupt ONNX
            self._session = None
            self._load_error = f"Failed to load ONNX model: {exc}"

    def _load_class_names(self) -> dict[int, str]:
        """Load class index -> drug class label mapping from classes.json or ONNX metadata."""
        classes_json = self.weights_path.parent / "classes.json"
        if classes_json.is_file():
            raw = json.loads(classes_json.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return {idx: str(label) for idx, label in enumerate(raw)}
            if isinstance(raw, dict):
                return {int(k): str(v) for k, v in raw.items()}

        if self._session is not None:
            meta = self._session.get_modelmeta()
            names_raw = meta.custom_metadata_map.get("names")
            if names_raw:
                try:
                    parsed = json.loads(names_raw.replace("'", '"'))
                    if isinstance(parsed, dict):
                        return {int(k): str(v) for k, v in parsed.items()}
                except json.JSONDecodeError:
                    pass
        return {}

    def required_model_specification(self) -> dict[str, object]:
        """Explain required ONNX input/output contract and class mapping."""
        return {
            "expected_weights_path": str(self.weights_path),
            "expected_classes_path": str(self.weights_path.parent / "classes.json"),
            "architecture": "YOLOv8 Nano or YOLO11 Nano exported to ONNX",
            "input_tensor": "float32 NCHW [1, 3, 640, 640], RGB normalized to [0.0, 1.0]",
            "output_tensor": "[1, 4 + num_classes, num_anchors] or [1, num_anchors, 4 + num_classes]",
            "class_mapping_example": {
                "0": "warfarin_5mg",
                "1": "aspirin_81mg",
                "2": "metformin_500mg",
            },
        }

    def _letterbox(self, bgr_image: np.ndarray) -> tuple[np.ndarray, float, tuple[float, float]]:
        """Resize image with aspect ratio preserved and zero/gray padding."""
        target_h, target_w = self._input_size
        orig_h, orig_w = bgr_image.shape[:2]
        ratio = min(target_w / orig_w, target_h / orig_h)
        new_w, new_h = int(round(orig_w * ratio)), int(round(orig_h * ratio))

        resized = cv2.resize(bgr_image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_w = (target_w - new_w) / 2.0
        pad_h = (target_h - new_h) / 2.0

        top = int(round(pad_h - 0.1))
        bottom = int(round(pad_h + 0.1))
        left = int(round(pad_w - 0.1))
        right = int(round(pad_w + 0.1))

        padded = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        # Ensure exact dimensions in case of rounding off by 1 pixel
        if padded.shape[0] != target_h or padded.shape[1] != target_w:
            padded = cv2.resize(padded, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
        return np.expand_dims(chw, axis=0), ratio, (pad_w, pad_h)

    def predict(
        self,
        bgr_image: np.ndarray,
        *,
        conf_threshold: float | None = None,
    ) -> tuple[list[RawDetection], float]:
        """Run ONNX YOLO inference and return NMS-filtered detections + latency in ms."""
        if self._session is None or self._input_name is None:
            raise RuntimeError(self._load_error or "ONNX model is not loaded.")

        threshold = self.confidence_threshold if conf_threshold is None else conf_threshold
        t0 = time.perf_counter()

        blob, ratio, (pad_w, pad_h) = self._letterbox(bgr_image)
        outputs = self._session.run(None, {self._input_name: blob})
        detections = self._decode_yolo_output(
            outputs[0],
            orig_shape=bgr_image.shape[:2],
            ratio=ratio,
            pad=(pad_w, pad_h),
            conf_threshold=threshold,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return detections, round(elapsed_ms, 2)

    def _decode_yolo_output(
        self,
        output: np.ndarray,
        *,
        orig_shape: tuple[int, int],
        ratio: float,
        pad: tuple[float, float],
        conf_threshold: float,
    ) -> list[RawDetection]:
        """Decode YOLOv8/YOLO11 ONNX tensor into bounding boxes with OpenCV NMS."""
        preds = np.squeeze(output, axis=0)
        if preds.ndim != 2:
            return []

        # Ultralytics YOLOv8/11 ONNX typically outputs (4 + nc, N); transpose to (N, 4 + nc).
        expected_cols = 4 + len(self._class_names) if self._class_names else None
        if expected_cols is not None:
            if preds.shape[0] == expected_cols and preds.shape[1] != expected_cols:
                preds = preds.T
        elif preds.shape[0] < preds.shape[1]:
            preds = preds.T

        if preds.shape[1] < 5:
            return []

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(class_scores)), class_ids]

        mask = confidences >= conf_threshold
        if not np.any(mask):
            return []

        boxes_xywh = boxes_xywh[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]

        orig_h, orig_w = orig_shape
        pad_w, pad_h = pad

        # Convert center-xywh in letterbox coordinates to top-left xywh in original image
        cx = (boxes_xywh[:, 0] - pad_w) / ratio
        cy = (boxes_xywh[:, 1] - pad_h) / ratio
        w = boxes_xywh[:, 2] / ratio
        h = boxes_xywh[:, 3] / ratio

        x1 = np.clip(cx - w / 2.0, 0, orig_w - 1)
        y1 = np.clip(cy - h / 2.0, 0, orig_h - 1)
        x2 = np.clip(cx + w / 2.0, 0, orig_w - 1)
        y2 = np.clip(cy + h / 2.0, 0, orig_h - 1)

        nms_boxes: Sequence[list[int]] = [
            [int(bx), int(by), max(1, int(bx2 - bx)), max(1, int(by2 - by))]
            for bx, by, bx2, by2 in zip(x1, y1, x2, y2)
        ]
        indices = cv2.dnn.NMSBoxes(
            nms_boxes,
            confidences.tolist(),
            conf_threshold,
            self.iou_threshold,
        )
        if len(indices) == 0:
            return []

        flat_indices = np.array(indices).reshape(-1)
        results: list[RawDetection] = []
        for idx in flat_indices:
            cls_id = int(class_ids[idx])
            label = self._class_names.get(cls_id, f"class_{cls_id}")
            results.append(
                RawDetection(
                    x1=int(round(x1[idx])),
                    y1=int(round(y1[idx])),
                    x2=int(round(x2[idx])),
                    y2=int(round(y2[idx])),
                    class_id=cls_id,
                    predicted_class=label,
                    confidence=round(float(confidences[idx]), 4),
                )
            )
        return results


def segment_pills_demo_contour(bgr_image: np.ndarray) -> tuple[list[RawDetection], float]:
    """Explicitly-marked OpenCV contour segmentation for testing when best.onnx is missing.

    This is NOT a trained YOLO model and returns generic `unidentified_pill` regions
    computed directly from real image contours (never hardcoded boxes).
    """
    t0 = time.perf_counter()
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)

    # Adaptive / Otsu foreground separation relative to dominant background brightness
    border_pixels = np.concatenate(
        [gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]]
    )
    bg_median = float(np.median(border_pixels))
    diff = np.abs(blurred.astype(np.float32) - bg_median).astype(np.uint8)
    _, thresh = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_area = float(bgr_image.shape[0] * bgr_image.shape[1])
    min_area = max(350.0, img_area * 0.0025)
    max_area = img_area * 0.45

    detections: list[RawDetection] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < 14 or h < 14:
            continue
        # Heuristic solidity check to reject thin shadows/edges
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        solidity = area / hull_area if hull_area > 0 else 0.0
        if solidity < 0.55:
            continue
        detections.append(
            RawDetection(
                x1=x,
                y1=y,
                x2=x + w,
                y2=y + h,
                class_id=-1,
                predicted_class="unidentified_pill",
                confidence=round(min(0.60, max(0.30, 0.35 + 0.25 * solidity)), 4),
            )
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return detections, round(elapsed_ms, 2)
