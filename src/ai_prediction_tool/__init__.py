import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import cv2 as cv
import typer

from .age_prediction import AGE_PREDICTORS, AgePredictionModel
from .face_detection import (
    FACE_DETECTORS,
    FaceDetectionModel,
)

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)
app = typer.Typer()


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
        typer.Option("--detector", help="Face detection model."),
    ] = FaceDetectionModel.YUNET,
    age_model: Annotated[
        AgePredictionModel,
        typer.Option("--age-model", help="Age prediction model."),
    ] = AgePredictionModel.MIVOLO_V2,
) -> None:
    """Estimate the age of each face in an image."""

    image: np.ndarray | None = cv.imread(str(image_path))

    if image is None:
        message = f"Could not decode image: {image_path}"
        raise typer.BadParameter(message, param_hint="--file / -f")

    face_detector = FACE_DETECTORS[detection_model]()
    faces = face_detector.detect(image)

    if not len(faces):
        raise ValueError

    predictor = AGE_PREDICTORS[age_model]()
    estimated_ages: list[float] = []
    for x, y, w, h in faces:
        cropped_face = image[y : y + h, x : x + w]
        estimated_age = predictor.predict(cropped_face)
        logger.info("Estimated age for face at (%d, %d): %.2f", x, y, estimated_age)

        estimated_ages.append(estimated_age)

    annotated_image = image.copy()
    _draw_face_annotations(annotated_image, faces, estimated_ages)
    annotated_image = _add_model_footer(annotated_image, detection_model, age_model)

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S-%fZ")
    save_path = Path("output") / f"{image_path.stem}_{detection_model.value}_{age_model.value}_{timestamp}.png"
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


def _add_model_footer(
    image: np.ndarray,
    detection_model: FaceDetectionModel,
    age_model: AgePredictionModel,
) -> np.ndarray:
    image_height, image_width = image.shape[:2]
    label = f"Face detector: {detection_model.value}  |  Age model: {age_model.value}"
    font = cv.FONT_HERSHEY_DUPLEX
    default_scale = max(0.55, min(image_height, image_width) / 1000)
    padding = min(max(4, round(12 * default_scale)), image_width // 8)
    (unit_width, _), _ = cv.getTextSize(label, font, 1, 1)
    scale = min(default_scale, max(1, image_width - 2 * padding - 2) / unit_width)
    thickness = max(1, round(2 * scale))
    (_, text_height), baseline = cv.getTextSize(label, font, scale, thickness)
    footer_height = text_height + baseline + 2 * padding

    output = cv.copyMakeBorder(image, 0, footer_height, 0, 0, cv.BORDER_CONSTANT, value=(32, 32, 32))
    origin = (padding, image_height + padding + text_height)
    cv.putText(output, label, origin, font, scale, (255, 255, 255), thickness, cv.LINE_AA)
    return output
