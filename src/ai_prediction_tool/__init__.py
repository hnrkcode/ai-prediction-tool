import logging
from abc import ABC, abstractmethod
from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, override

import cv2 as cv
import httpx
import numpy as np
import typer
from rich.progress import Progress

logger = logging.getLogger(__name__)
app = typer.Typer()

HAAR_CASCADE_MODEL = "haarcascade_frontalface_default.xml"
CAFFE_MODEL = "dex_chalearn_iccv2015.caffemodel"
AGE_MODEL = "age.prototxt"
HAAR_CASCADE_URL = f"https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/{HAAR_CASCADE_MODEL}"
CAFFE_MODEL_URL = f"https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/static/{CAFFE_MODEL}"
AGE_MODEL_URL = f"https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/static/{AGE_MODEL}"

YUNET_MODEL = "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_URL = "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"


class FaceDetectionModel(StrEnum):
    HAAR = "haar"
    YUNET = "yunet"


class FaceDetection(ABC):
    @abstractmethod
    def detect(self, image: np.ndarray) -> np.ndarray:
        """Return face bounding boxes as rows of (x, y, width, height)."""


class HaarCascadeFaceDetection(FaceDetection):
    def __init__(self) -> None:
        path = ensure_model(HAAR_CASCADE_MODEL, HAAR_CASCADE_URL)
        self._detector = cv.CascadeClassifier(str(path))

    @override
    def detect(self, image: np.ndarray) -> np.ndarray:
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        faces = self._detector.detectMultiScale(gray)
        return np.asarray(faces, dtype=int).reshape(-1, 4)


class YuNetFaceDetection(FaceDetection):
    def __init__(self) -> None:
        path = ensure_model(YUNET_MODEL, YUNET_MODEL_URL)
        self._detector = cv.FaceDetectorYN.create(
            model=str(path),
            config="",
            input_size=(320, 320),
            score_threshold=0.8,
            nms_threshold=0.3,
            top_k=5000,
        )

    @override
    def detect(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        self._detector.setInputSize((width, height))
        _, faces = self._detector.detect(image)
        if faces is None:
            return np.empty((0, 4), dtype=int)

        return faces[:, :4].astype(int)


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


def ensure_model(filename: str, url: str) -> Path:
    model_path = Path("models") / filename
    if model_path.is_file():
        return model_path

    logger.info("Downloading %s", filename)
    try:
        model_path.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=model_path.parent) as temp_dir:
            download_path = Path(temp_dir) / filename
            with httpx.stream("GET", url, follow_redirects=True) as response:
                response.raise_for_status()
                length = response.headers.get("content-length")
                total = int(length) if length else None

                with Progress() as progress:
                    task = progress.add_task("Downloading...", total=total)
                    with download_path.open("wb") as download:
                        for chunk in response.iter_bytes():
                            download.write(chunk)
                            progress.update(task, completed=response.num_bytes_downloaded)
            download_path.replace(model_path)
    except (httpx.HTTPError, OSError) as exc:
        typer.echo(f"Could not download {filename}: {exc}", err=True)
        raise typer.Exit(1) from exc

    return model_path
