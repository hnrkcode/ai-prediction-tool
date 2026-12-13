import logging
from datetime import UTC, datetime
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

    estimated_ages: list[float] = []
    for x, y, w, h in faces:
        cropped_face = image[y : y + h, x : x + w]
        resized_face = cv.resize(cropped_face, (224, 224))

        # Converted into a format suitable for the neural network
        blob = cv.dnn.blobFromImage(resized_face)
        model = cv.dnn.readNetFromCaffe(str(age_model), str(caffe_model))
        model.setInput(blob)
        probabilities = model.forward()

        ages = np.arange(101)
        estimated_age = float(np.sum(probabilities * ages))
        logger.info("Estimated age for face at (%d, %d): %.2f", x, y, estimated_age)

        estimated_ages.append(estimated_age)

    annotated_image = image.copy()
    _draw_face_annotations(annotated_image, faces, estimated_ages)

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S-%fZ")
    save_path = Path("./output").joinpath(f"{image_path.stem}_{detection_model.value}_{timestamp}.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv.imwrite(str(save_path), annotated_image):
        typer.echo(f"Could not save annotated image to {save_path}", err=True)
        raise typer.Exit(1)

    logger.info("Saved annotated image to %s", save_path)


type Rect = tuple[int, int, int, int]


def _overlap_area(first: Rect, second: Rect) -> int:
    x, y, w, h = first
    other_x, other_y, other_w, other_h = second
    width = max(0, min(x + w, other_x + other_w) - max(x, other_x))
    height = max(0, min(y + h, other_y + other_h) - max(y, other_y))
    return width * height


def _draw_face_annotations(image: np.ndarray, faces: np.ndarray, ages: list[float]) -> None:
    image_height, image_width = image.shape[:2]
    default_scale = max(0.42, min(image_height, image_width) / 1400)
    border_thickness = max(1, round(4 * default_scale))
    green = (0, 128, 0)
    font = cv.FONT_HERSHEY_DUPLEX

    boxes: list[Rect] = [(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]
    for box in boxes:
        cv.rectangle(image, box, green, border_thickness, cv.LINE_AA)

    placed: list[Rect] = []
    for (x, y, w, h), age in zip(boxes, ages, strict=True):
        left = max(0, x)
        width = min(image_width, x + w) - left
        if width <= 0:
            continue

        label = f"{age:.0f} yrs"
        (unit_width, _), _ = cv.getTextSize(label, font, 1, 1)
        padding = min(max(2, round(7 * default_scale)), width // 8)
        scale = min(default_scale, max(1, width - 2 * padding - 1) / unit_width)
        thickness = max(1, round(2 * scale))
        (text_width, text_height), baseline = cv.getTextSize(label, font, scale, thickness)
        height = text_height + baseline + 2 * padding

        # Try both sides of the top and bottom edges to keep labels attached in group photos.
        candidates = []
        for top in (y - height, y + h, y, y + h - height):
            rect = (left, max(0, min(top, image_height - height)), width, height)
            label_overlap = sum(_overlap_area(rect, other) for other in placed)
            face_overlap = sum(_overlap_area(rect, face) for face in boxes)
            candidates.append((label_overlap, face_overlap, rect))

        _, _, tag = min(candidates, key=lambda candidate: candidate[:2])
        placed.append(tag)
        left, top, _, _ = tag
        cv.rectangle(image, tag, green, cv.FILLED, cv.LINE_AA)
        origin = (left + (width - text_width) // 2, top + padding + text_height)
        cv.putText(image, label, origin, font, scale, (255, 255, 255), thickness, cv.LINE_AA)
