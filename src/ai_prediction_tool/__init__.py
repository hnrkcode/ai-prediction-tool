import logging
from datetime import UTC, datetime
from pathlib import Path  # noqa: TC003 - Typer resolves this annotation at runtime.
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

    annotated_image = image.copy()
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

        cv.rectangle(annotated_image, (x, y), (x + w - 1, y + h - 1), (0, 255, 0), 2)

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S-%fZ")
    save_path = Path("./output").joinpath(f"{image_path.stem}_{detection_model.value}_{timestamp}.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv.imwrite(str(save_path), annotated_image):
        typer.echo(f"Could not save annotated image to {save_path}", err=True)
        raise typer.Exit(1)

    logger.info("Saved annotated image to %s", save_path)
