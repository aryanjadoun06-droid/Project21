
from ultralytics import YOLO

model = YOLO("models/vision/yolov8n.pt")

print("YOLO MODEL LOADED SUCCESSFULLY")
print("Total classes:", len(model.names))

print("\nAvailable classes:")
for class_id, class_name in model.names.items():
    print(f"{class_id}: {class_name}")
