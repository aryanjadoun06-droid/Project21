# PillVision AI Model Weights Directory

Place your exported YOLO ONNX detection model here as:

`app/weights/best.onnx`

- Supported architecture: YOLOv8 Nano or YOLO11 Nano exported to ONNX (`opset=12+`).
- Never commit large binary weights unless intentionally tracked.
- If `best.onnx` is absent, `/api/health` reports `vision_model.status = "missing"` honestly rather than simulating detections.
