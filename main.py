import cv2
from ultralytics import YOLO
import os

# -----------------------------
# LOAD YOLO MODEL
# -----------------------------
model = YOLO("yolov8n.pt")

# -----------------------------
# SELECT SOURCE
# -----------------------------

video_path = "video.mp4"   # put video in same folder OR leave as is

if os.path.exists(video_path):
    print("📁 Using video file:", video_path)
    cap = cv2.VideoCapture(video_path)
else:
    print("🎥 Video not found, switching to webcam")
    cap = cv2.VideoCapture(0)   # webcam

# Try alternate camera index if needed
if not cap.isOpened():
    print("⚠ Trying camera index 1...")
    cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("❌ ERROR: Cannot open video or camera")
    exit()

# -----------------------------
# DETECTION LOOP
# -----------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("Stream ended or cannot read frame")
        break

    # Run YOLO detection
    results = model(frame, conf=0.45)

    # Draw detections automatically
    annotated_frame = results[0].plot()

    # Show frame
    cv2.imshow("YOLOv8 Detection", annotated_frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# -----------------------------
# CLEANUP
# -----------------------------
cap.release()
cv2.destroyAllWindows()

print("✅ Program finished successfully")