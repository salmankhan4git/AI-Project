import sys
import cv2
from ultralytics import YOLO

# Usage: python detect_image.py photo.jpg [model.pt]
image_path = sys.argv[1]
model = YOLO(sys.argv[2] if len(sys.argv) > 2 else "yolov8n.pt")

image = cv2.imread(image_path)
if image is None:
    print("Error: Cannot open", image_path)
    exit()

result = model(image, conf=0.4, verbose=False)[0]
cv2.imwrite("result.jpg", result.plot())   # plot() draws boxes and labels
print("Objects found:", len(result.boxes))
for box in result.boxes:
    print("-", model.names[int(box.cls[0])], round(float(box.conf[0]), 2))
print("Saved: result.jpg")
