
from pathlib import Path
from ultralytics import YOLO

# Vision model directory
VISION_DIR = Path("models/vision")
VISION_DIR.mkdir(parents=True, exist_ok=True)

# Download pretrained YOLOv8 Nano
print("Downloading YOLOv8 Nano...")

model = YOLO("yolov8n.pt")

# Save model inside Project21
model_path = VISION_DIR / "yolov8n.pt"
model.save(str(model_path))

print("\nYOLOv8 Nano downloaded successfully!")
print("Model location:", model_path.resolve())
print("Number of pretrained classes:", len(model.names))

print("\nSample classes:")
for class_id, class_name in list(model.names.items())[:15]:
    print(class_id, ":", class_name)

