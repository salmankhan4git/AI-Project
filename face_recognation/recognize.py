import os
import cv2
from common import load_models, find_faces, get_embedding

THRESHOLD = 0.363   # score below this means "Unknown"
detector, recognizer = load_models()

# 1. Load saved faces and make their embeddings
known = {}
os.makedirs("known_faces", exist_ok=True)
for filename in os.listdir("known_faces"):
    image = cv2.imread(os.path.join("known_faces", filename))
    if image is None:
        continue
    faces = find_faces(detector, image)
    if len(faces) == 1:
        name = os.path.splitext(filename)[0]
        known[name] = get_embedding(recognizer, image, faces[0])
    else:
        print("Skipped (need exactly one face):", filename)

if not known:
    print("No saved faces. Run register.py first.")
    exit()
print("Loaded:", ", ".join(known))

# 2. Open the camera and recognize faces
camera = cv2.VideoCapture(0)
print("Press 'q' to quit")

while True:
    success, frame = camera.read()
    if not success:
        print("Error: Cannot read from camera")
        break

    for face in find_faces(detector, frame):
        embedding = get_embedding(recognizer, frame, face)

        # 3. Compare with every saved face, keep the best score
        best_name, best_score = "Unknown", 0.0
        for name, saved in known.items():
            score = recognizer.match(saved, embedding, cv2.FaceRecognizerSF_FR_COSINE)
            if score > best_score:
                best_name, best_score = name, score
        if best_score < THRESHOLD:
            best_name = "Unknown"

        # 4. Draw: green for known, red for unknown
        color = (0, 0, 255) if best_name == "Unknown" else (0, 255, 0)
        x, y, w, h = [int(v) for v in face[:4]]
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, f"{best_name} {best_score:.2f}", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Face Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
