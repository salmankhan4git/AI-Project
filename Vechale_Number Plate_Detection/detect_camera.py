import cv2
from plate_tools import find_plates

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    print("Error: Camera not found")
    exit()
print("Camera started. Press 'q' to quit, 's' to save the plate.")

count = 0
while True:
    success, frame = camera.read()
    if not success:
        print("Error: Cannot read from camera")
        break

    plates = find_plates(frame)
    clean = frame.copy()
    for (x, y, w, h) in plates:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
    cv2.putText(frame, f"Plates: {len(plates)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Number Plate Detection", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("s") and plates:
        x, y, w, h = plates[0]
        count += 1
        cv2.imwrite(f"plate_{count}.jpg", clean[y:y + h, x:x + w])
        print("Saved plate_%d.jpg" % count)
    if key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
