from ultralytics import YOLO

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Run detection on test image
results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    show=True
)

print("YOLO working ✅")