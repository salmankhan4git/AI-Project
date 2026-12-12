import cv2

# 1. Load the ready-made face detection model (comes with OpenCV)
model_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_detector = cv2.CascadeClassifier(model_path)

# 2. Open the laptop camera (0 = default camera)
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Camera not found")
    exit()

print("Camera started. Press 'q' to quit.")

while True:
    # 3. Read one frame (picture) from the camera
    success, frame = camera.read()
    if not success:
        print("Error: Cannot read from camera")
        break

    # 4. Convert the frame to gray (detection works on gray images)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 5. Find faces
    faces = face_detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )

    # 6. Draw a green rectangle around every face
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # 7. Show how many faces are found
    cv2.putText(frame, f"Faces: {len(faces)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # 8. Show the result on screen
    cv2.imshow("Face Detection", frame)

    # 9. Stop when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord(" "):
        break

# 10. Release the camera and close the window
camera.release()
cv2.destroyAllWindows()