from pathlib import Path

import cv2 as cv


def main() -> None:
    image_path = Path("./images/img_0001.png")

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv.imread(str(image_path))

    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")
    
    haar_cascade_path = Path("./models/haarcascade_frontalface_default.xml")

    if not haar_cascade_path.is_file():
        raise FileNotFoundError(f"Haar cascade not found: {haar_cascade_path}")

    face_detector = cv.CascadeClassifier(str(haar_cascade_path))

    faces = detect_face(image, face_detector)

    if not len(faces):
        raise ValueError("No faces detected in the image.")
    
    for (x, y, w, h) in faces:
        cropped_face = image[y:y+h, x:x+w]
        resized_face = cv.resize(cropped_face, (224, 224))
        blob = cv.dnn.blobFromImage(resized_face)

        print(blob)

        save_path = Path(f"./cropped_faces/face_{x}_{y}.png")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv.imwrite(str(save_path), resized_face)



def detect_face(img, detector) -> list:
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray)
    return faces