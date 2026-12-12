import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated
from urllib.request import urlretrieve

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

    dex_model_url = "https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/static"
    haar_cascade_path = ensure_model(
        "haarcascade_frontalface_default.xml",
        "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/haarcascade_frontalface_default.xml",
    )
    caffe_model = ensure_model("dex_chalearn_iccv2015.caffemodel", f"{dex_model_url}/dex_chalearn_iccv2015.caffemodel")
    age_model = ensure_model("age.prototxt", f"{dex_model_url}/age.prototxt")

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


def ensure_model(filename: str, url: str) -> Path:
    model_path = Path("models") / filename
    if model_path.is_file():
        return model_path

    logger.info("Downloading %s", filename)
    try:
        model_path.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=model_path.parent) as temp_dir:
            download_path = Path(temp_dir) / filename
            urlretrieve(url, download_path)  # noqa: S310 - URLs are fixed HTTPS sources.
            download_path.replace(model_path)
    except OSError as exc:
        typer.echo(f"Could not download {filename}: {exc}", err=True)
        raise typer.Exit(1) from exc

    return model_path


def detect_face(img: np.ndarray, detector: cv.CascadeClassifier) -> np.ndarray:
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray)
    return np.array(faces)
