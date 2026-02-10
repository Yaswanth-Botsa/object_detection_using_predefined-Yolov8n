from ultralytics import YOLO
import cv2

# Load YOLOv8 model (auto-downloads yolov8n.pt first time)
model = YOLO("yolov8n.pt")

# Run detection on image
results = model("we.jpeg", show=True)

# Save output image
results[0].save("we-3.jpeg")