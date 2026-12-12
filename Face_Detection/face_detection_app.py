import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

# Load the face detection model
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

st.title("Face Detection App")

# Choose how to give the photo
choice = st.radio("Select input", ["Upload Photo", "Use Camera"])

if choice == "Upload Photo":
    file = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"])
else:
    file = st.camera_input("Take a photo")

if file is not None:
    # Open the photo, fix mobile rotation, convert to an array
    photo = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    image = np.array(photo)

    # Detect faces
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    faces = face_detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )

    # Draw rectangles (this image is RGB, so (0, 255, 0) is green)
    thickness = max(2, image.shape[1] // 300)
    for (x, y, w, h) in faces:
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), thickness)

    # Show the result
    if len(faces) > 0:
        st.success(f"Faces found: {len(faces)}")
    else:
        st.warning("No face found. Try a clear, front-facing photo.")
    st.image(image)