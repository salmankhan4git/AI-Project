import os
import cv2
from common import load_models, find_faces

detector, _ = load_models()
name = input("Enter name: ").strip()
if not name.replace(" ", "").isalnum():
    print("Use only letters and numbers in the name")
    exit()

os.makedirs("known_faces", exist_ok=True)
camera = cv2.VideoCapture(0)
print("Press 's' to save the photo, 'q' to quit")

while True:
    success, frame = camera.read()
    if not success:
        print("Error: Cannot read from camera")
        break

    faces = find_faces(detector, frame)
    preview = frame.copy()          # draw on a copy, save the clean frame
    for face in faces:
        x, y, w, h = [int(v) for v in face[:4]]
        cv2.rectangle(preview, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.imshow("Register", preview)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("s"):
        if len(faces) == 1:
            cv2.imwrite(os.path.join("known_faces", name + ".jpg"), frame)
            print("Saved:", name)
            break
        print("Only ONE face should be visible")
    if key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
