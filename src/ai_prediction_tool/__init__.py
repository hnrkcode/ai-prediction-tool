from pathlib import Path

import cv2 as cv
import numpy as np


def main() -> None:
    image_path = Path("./images/image.png")

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    haar_cascade_path = Path("./models/haarcascade_frontalface_default.xml")

    if not haar_cascade_path.is_file():
        raise FileNotFoundError(f"Haar cascade not found: {haar_cascade_path}")

    caffe_model = Path("./models/dex_chalearn_iccv2015.caffemodel")

    if not caffe_model.is_file():
        raise FileNotFoundError(f"Caffe model not found: {caffe_model}")

    age_model = Path("./models/age.prototxt")

    if not age_model.is_file():
        raise FileNotFoundError(f"Age model not found: {age_model}")

    image = cv.imread(str(image_path))

    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")

    face_detector = cv.CascadeClassifier(str(haar_cascade_path))

    faces = detect_face(image, face_detector)

    if not len(faces):
        raise ValueError("No faces detected in the image.")

    for x, y, w, h in faces:
        cropped_face = image[y : y + h, x : x + w]
        resized_face = cv.resize(cropped_face, (224, 224))

        # Converted into a format suitable for the neural network
        blob = cv.dnn.blobFromImage(resized_face)
        model = cv.dnn.readNetFromCaffe(str(age_model), str(caffe_model))
        model.setInput(blob)
        probabilities = model.forward()

        ages = np.arange(101)
        estimage_age = np.sum(probabilities * ages)
        print(f"Estimated age for face at ({x}, {y}): {estimage_age}")

        save_path = Path(f"./cropped_faces/face_{x}_{y}.png")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv.imwrite(str(save_path), resized_face)


def detect_face(img, detector) -> list:
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray)
    return faces
