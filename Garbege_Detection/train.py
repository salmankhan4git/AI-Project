from ultralytics import YOLO

# 1. Download a garbage dataset in YOLOv8 format (see steps in the guide)
#    and put its data.yaml path below.
DATA_FILE = "garbage-dataset/data.yaml"

# 2. Start from the small ready-made model and train it on garbage images
model = YOLO("yolov8n.pt")
model.train(data=DATA_FILE, epochs=30, imgsz=640, batch=8)

# 3. The best model is saved at: runs/detect/train/weights/best.pt
