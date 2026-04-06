from ultralytics import YOLO

# -------------------------------
# 1. Load pretrained YOLOv8 model
# -------------------------------
model = YOLO("yolov8n.pt")

# -------------------------------
# 2. Image path (same folder best)
# -------------------------------
image_path = "bus.jpg"   # put your image name here

# -------------------------------
# 3. Run detection
# -------------------------------
results = model.predict(
    source=image_path,
    conf=0.25,
    save=True,
    show=True
)

# -------------------------------
# 4. Print detection summary
# -------------------------------
print("\nDetection Results:\n", results)

# -------------------------------
# 5. Loop through detections
# -------------------------------
for r in results:

    # Boxes in tensor format
    if r.boxes is not None:
        print("\nTensor Boxes:")
        print(r.boxes.xyxy)

        # Convert to numpy
        print("\nNumpy Boxes:")
        print(r.boxes.xyxy.cpu().numpy())

        # Classes
        print("\nDetected Classes:")
        print(r.boxes.cls.cpu().numpy())

        # Confidence scores
        print("\nConfidence Scores:")
        print(r.boxes.conf.cpu().numpy())

print("\n✅ Detection Completed Successfully")