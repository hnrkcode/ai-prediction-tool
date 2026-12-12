import logging
from pathlib import Path
from typing import Annotated

import cv2 as cv
import numpy as np
import typer

logger = logging.getLogger(__name__)
app = typer.Typer()


def main() -> None:
    logging.basicConfig(format="%(message)s", level=logging.INFO)
    app()


@app.command()
def predict(
    image_path: Annotated[
        Path,
        typer.Option("--file", "-f", exists=True, dir_okay=False, readable=True, help="Path to the input image."),
    ],
) -> None:
    """Estimate the age of each face in an image."""
    image: np.ndarray | None = cv.imread(str(image_path))
    if image is None:
        message = f"Could not decode image: {image_path}"
        raise typer.BadParameter(message, param_hint="--file / -f")

    haar_cascade_path = Path("./models/haarcascade_frontalface_default.xml")

    if not haar_cascade_path.is_file():
        raise FileNotFoundError

    caffe_model = Path("./models/dex_chalearn_iccv2015.caffemodel")

    if not caffe_model.is_file():
        raise FileNotFoundError

    age_model = Path("./models/age.prototxt")

    if not age_model.is_file():
        raise FileNotFoundError

    face_detector: cv.CascadeClassifier = cv.CascadeClassifier(str(haar_cascade_path))

    faces: np.ndarray = detect_face(image, face_detector)

    if not len(faces):
        raise ValueError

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
        logger.info("Estimated age for face at (%d, %d): %.2f", x, y, estimage_age)

        save_path = Path(f"./cropped_faces/face_{x}_{y}.png")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv.imwrite(str(save_path), resized_face)


def detect_face(img: np.ndarray, detector: cv.CascadeClassifier) -> np.ndarray:
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray)
    return np.array(faces)
