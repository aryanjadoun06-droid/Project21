"""Download HuggingFace pill detection dataset, train YOLO11n/YOLOv8n on GPU, and export ONNX.

Dataset: Francesco/pills-sxdht (Roboflow 100 pill detection benchmark on Hugging Face)
Outputs:
  - app/weights/best.onnx
  - app/weights/classes.json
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


def _to_yolo_bbox(
    raw_box: list[float],
    img_w: int,
    img_h: int,
    bbox_mode: str,
) -> tuple[float, float, float, float] | None:
    """Convert [x, y, w, h] (COCO) or [x1, y1, x2, y2] (Pascal) to normalized YOLO xywh."""
    if len(raw_box) != 4 or img_w <= 0 or img_h <= 0:
        return None
    a, b, c, d = [float(v) for v in raw_box]
    if bbox_mode == "pascal":
        x1, y1, x2, y2 = a, b, c, d
        w = max(0.0, x2 - x1)
        h = max(0.0, y2 - y1)
    else:
        x1, y1, w, h = a, b, max(0.0, c), max(0.0, d)

    if w <= 1.0 or h <= 1.0:
        return None

    cx = max(0.0, min(1.0, (x1 + w / 2.0) / img_w))
    cy = max(0.0, min(1.0, (y1 + h / 2.0) / img_h))
    nw = max(0.0, min(1.0, w / img_w))
    nh = max(0.0, min(1.0, h / img_h))
    return cx, cy, nw, nh


def _detect_bbox_mode(dataset_split) -> str:
    """Infer whether dataset bboxes are COCO [x,y,w,h] or Pascal [x1,y1,x2,y2]."""
    exceeds_width = 0
    total = 0
    for row in dataset_split:
        w = float(row["width"])
        h = float(row["height"])
        for box in row["objects"]["bbox"]:
            total += 1
            if box[0] + box[2] > w * 1.02 or box[1] + box[3] > h * 1.02:
                exceeds_width += 1
            if total >= 100:
                break
        if total >= 100:
            break
    # If x + w frequently exceeds image width, the 3rd/4th values are x2/y2 (Pascal)
    return "pascal" if total > 0 and (exceeds_width / total) > 0.15 else "coco"


def prepare_yolo_dataset(dataset_root: Path) -> tuple[Path, dict[int, str]]:
    """Download Francesco/pills-sxdht and export YOLO train/valid/test folders + data.yaml."""
    from datasets import load_dataset

    print("Downloading Hugging Face dataset: Francesco/pills-sxdht ...")
    ds = load_dataset("Francesco/pills-sxdht")

    obj_features = ds["train"].features["objects"]
    if isinstance(obj_features, dict):
        cat_feature = obj_features["category"].feature
    else:
        cat_feature = obj_features.feature["category"]
    raw_names: list[str] = list(cat_feature.names)
    # Roboflow 100 datasets sometimes include an unused 'pills' supercategory at index 0
    # Keep exact dataset class IDs so labels align 1-to-1 with annotations
    class_map = {idx: name for idx, name in enumerate(raw_names)}
    print(f"Dataset classes ({len(class_map)}): {class_map}")

    bbox_mode = _detect_bbox_mode(ds["train"])
    print(f"Detected bounding-box format: {bbox_mode}")

    if dataset_root.exists():
        shutil.rmtree(dataset_root)

    split_map = {"train": "train", "validation": "valid", "test": "test"}
    counts: dict[str, int] = {}

    for hf_split, yolo_split in split_map.items():
        if hf_split not in ds:
            continue
        img_dir = dataset_root / yolo_split / "images"
        lbl_dir = dataset_root / yolo_split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        written = 0
        for idx, row in enumerate(ds[hf_split]):
            image = row["image"].convert("RGB")
            img_w, img_h = image.size
            stem = f"{yolo_split}_{idx:05d}"
            image.save(img_dir / f"{stem}.jpg", format="JPEG", quality=95)

            objs = row["objects"]
            lines: list[str] = []
            for box, cat_id in zip(objs["bbox"], objs["category"]):
                yolo_box = _to_yolo_bbox(box, img_w, img_h, bbox_mode)
                if yolo_box is None:
                    continue
                cx, cy, nw, nh = yolo_box
                lines.append(f"{int(cat_id)} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            (lbl_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            written += 1
        counts[yolo_split] = written

    yaml_lines = [
        f"path: {dataset_root.as_posix()}",
        "train: train/images",
        "val: valid/images",
        "test: test/images",
        "names:",
    ]
    for idx, name in class_map.items():
        yaml_lines.append(f"  {idx}: {json.dumps(name)}")

    yaml_path = dataset_root / "data.yaml"
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    print(f"Prepared YOLO dataset at {dataset_root}: {counts}")
    return yaml_path, class_map


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO pill detector and export ONNX")
    parser.add_argument("--model", default="yolo11n.pt", help="Base Ultralytics checkpoint (yolo11n.pt or yolov8n.pt)")
    parser.add_argument("--epochs", type=int, default=60, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Training/export image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    args = parser.parse_args()

    import torch
    from ultralytics import YOLO

    settings = get_settings()
    dataset_root = ROOT / "datasets" / "pills_sxdht_yolo"
    yaml_path, class_map = prepare_yolo_dataset(dataset_root)

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Training {args.model} on device={device} (CUDA available={torch.cuda.is_available()})...")

    model = YOLO(args.model)
    results = model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(ROOT / "runs" / "detect"),
        name="pillvision_yolo",
        exist_ok=True,
        patience=20,
        workers=2,
        verbose=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Expected trained checkpoint not found at {best_pt}")

    best_model = YOLO(str(best_pt))
    val_metrics = best_model.val(data=str(yaml_path), split="val", imgsz=args.imgsz, device=device)
    print(
        f"Validation metrics -> mAP@0.5: {val_metrics.box.map50:.4f}, "
        f"mAP@0.5:0.95: {val_metrics.box.map:.4f}, "
        f"Precision: {val_metrics.box.mp:.4f}, Recall: {val_metrics.box.mr:.4f}"
    )

    exported_path = Path(best_model.export(format="onnx", imgsz=args.imgsz, opset=12, simplify=True))
    settings.weights_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported_path, settings.weights_path)

    classes_path = settings.weights_path.parent / "classes.json"
    classes_path.write_text(json.dumps(class_map, indent=2), encoding="utf-8")

    print(f"Exported trained ONNX model to: {settings.weights_path}")
    print(f"Saved class mapping to:         {classes_path}")


if __name__ == "__main__":
    main()
