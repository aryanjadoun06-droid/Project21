"""Helper script to export a trained YOLOv8n/YOLO11n PyTorch model to ONNX.

Usage (requires optional `ultralytics` and `torch` installed):
    python scripts/export_yolo_onnx.py --weights path/to/best.pt --imgsz 640
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO .pt weights to PillVision ONNX format")
    parser.add_argument("--weights", required=True, help="Path to trained Ultralytics best.pt")
    parser.add_argument("--imgsz", type=int, default=640, help="Square ONNX input dimension")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Ultralytics is not installed. Install `torch` and `ultralytics` to export .pt models."
        ) from exc

    settings = get_settings()
    settings.weights_path.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    exported_path = Path(model.export(format="onnx", imgsz=args.imgsz, opset=12, simplify=True))
    shutil.copy2(exported_path, settings.weights_path)

    classes_path = settings.weights_path.parent / "classes.json"
    names = {int(k): str(v) for k, v in model.names.items()}
    classes_path.write_text(json.dumps(names, indent=2), encoding="utf-8")

    print(f"Exported ONNX weights to: {settings.weights_path}")
    print(f"Saved class mapping to:   {classes_path}")


if __name__ == "__main__":
    main()
