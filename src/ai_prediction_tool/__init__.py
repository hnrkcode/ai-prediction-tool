import logging
from pathlib import Path
from typing import Annotated

import cv2 as cv
import numpy as np
import typer

from .config import (
    AGE_MODEL,
    AGE_MODEL_URL,
    CAFFE_MODEL,
    CAFFE_MODEL_URL,
)
from .face_detection import FaceDetection, FaceDetectionModel, HaarCascadeFaceDetection, YuNetFaceDetection
from .utils import ensure_model

logger = logging.getLogger(__name__)
app = typer.Typer()


FACE_DETECTORS: dict[FaceDetectionModel, type[FaceDetection]] = {
    FaceDetectionModel.HAAR: HaarCascadeFaceDetection,
    FaceDetectionModel.YUNET: YuNetFaceDetection,
}


def main() -> None:
    logging.basicConfig(format="%(message)s", level=logging.INFO)
    app()


@app.callback()
def cli() -> None:
    """Run image predictions."""


@app.command("age")
def predict_age(
    image_path: Annotated[
        Path,
        typer.Option("--file", "-f", exists=True, dir_okay=False, readable=True, help="Path to the input image."),
    ],
    detection_model: Annotated[
        FaceDetectionModel,
        typer.Option("--model", "-m", help="Face detection model."),
    ] = FaceDetectionModel.YUNET,
) -> None:
    """Estimate the age of each face in an image."""

    image: np.ndarray | None = cv.imread(str(image_path))

    if image is None:
        message = f"Could not decode image: {image_path}"
        raise typer.BadParameter(message, param_hint="--file / -f")

    caffe_model = ensure_model(CAFFE_MODEL, CAFFE_MODEL_URL)
    age_model = ensure_model(AGE_MODEL, AGE_MODEL_URL)

    face_detector = FACE_DETECTORS[detection_model]()
    faces = face_detector.detect(image)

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
