import os
import urllib.request
import cv2

BASE = "https://github.com/opencv/opencv_zoo/raw/main/models/"
DETECT_MODEL = "face_detection_yunet_2023mar.onnx"
RECOG_MODEL = "face_recognition_sface_2021dec.onnx"


def download(folder, name):
    # Download the model only the first time (internet needed once)
    if not os.path.exists(name):
        print("Downloading", name, "... please wait")
        urllib.request.urlretrieve(BASE + folder + "/" + name, name + ".part")
        os.replace(name + ".part", name)


def load_models():
    download("face_detection_yunet", DETECT_MODEL)
    download("face_recognition_sface", RECOG_MODEL)
    detector = cv2.FaceDetectorYN.create(DETECT_MODEL, "", (320, 320), 0.8)
    recognizer = cv2.FaceRecognizerSF.create(RECOG_MODEL, "")
    return detector, recognizer


def find_faces(detector, image):
    detector.setInputSize((image.shape[1], image.shape[0]))
    _, faces = detector.detect(image)
    return [] if faces is None else faces


def get_embedding(recognizer, image, face):
    aligned = recognizer.alignCrop(image, face)   # make the face straight
    return recognizer.feature(aligned).copy()     # 128 numbers
