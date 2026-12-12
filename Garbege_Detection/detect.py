import sys
import cv2
from ultralytics import YOLO

# 1. Choose the model.
#    "yolov8n.pt" = ready-made model (knows bottle, cup, etc.)
#    After training your own, use "best.pt" for real garbage types.
MODEL_FILE = sys.argv[1] if len(sys.argv) > 1 else "yolov8n.pt"
model = YOLO(MODEL_FILE)

# 2. With the ready-made model we only keep items that are usually garbage.
#    With your own trained model, KEEP_ONLY = None shows every class.
KEEP_ONLY = {"bottle", "cup", "wine glass", "bowl", "banana", "apple",
             "orange", "sandwich", "fork", "knife", "spoon"}
if MODEL_FILE != "yolov8n.pt":
    KEEP_ONLY = None

CONFIDENCE = 0.4   # ignore weak detections

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    print("Error: Camera not found")
    exit()
print("Camera started. Press 'q' to quit.")

while True:
    success, frame = camera.read()
    if not success:
        print("Error: Cannot read from camera")
        break

    # 3. Run the model on this frame
    result = model(frame, conf=CONFIDENCE, verbose=False)[0]

    count = 0
    for box in result.boxes:
        name = model.names[int(box.cls[0])]
        if KEEP_ONLY is not None and name not in KEEP_ONLY:
            continue
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
        score = float(box.conf[0])

        # 4. Draw a red box and label
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(frame, f"{name} {score:.2f}", (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        count += 1

    cv2.putText(frame, f"Garbage items: {count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imshow("Garbage Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
