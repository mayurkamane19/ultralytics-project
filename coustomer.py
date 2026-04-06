import cv2
from ultralytics import YOLO
import os

# --------------------------------------------------
# 1. MODEL LOADING (auto choose custom or default)
# --------------------------------------------------

CUSTOM_MODEL = "yolov8n-custom.pt"
DEFAULT_MODEL = "yolov8n.pt"

if os.path.exists(CUSTOM_MODEL):
    print("✅ Using custom trained model")
    model = YOLO(CUSTOM_MODEL)
else:
    print("⚠ Custom model not found, using default YOLO model")
    model = YOLO(DEFAULT_MODEL)

# --------------------------------------------------
# 2. CAMERA OPEN (with Windows fix)
# --------------------------------------------------

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("⚠ Camera 0 failed, trying camera 1...")
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("❌ Could not open webcam.")
    exit()

# Optional performance settings
cap.set(3, 640)
cap.set(4, 480)

print("✅ Camera started. Press Q to exit.")

# --------------------------------------------------
# 3. DETECTION LOOP
# --------------------------------------------------

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("❌ Frame read failed.")
        break

    # Run YOLO detection
    results = model(frame, conf=0.4, iou=0.5, verbose=False)

    # Draw detections
    annotated_frame = results[0].plot()

    # Show window
    cv2.imshow("YOLOv8 Detection", annotated_frame)

    # Exit key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("🛑 Exiting...")
        break

# --------------------------------------------------
# 4. CLEANUP
# --------------------------------------------------

cap.release()
cv2.destroyAllWindows()