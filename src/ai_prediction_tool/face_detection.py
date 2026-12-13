from abc import ABC, abstractmethod
from enum import StrEnum
from typing import override

import cv2 as cv
import numpy as np

from .config import HAAR_CASCADE_MODEL, HAAR_CASCADE_URL, YUNET_MODEL, YUNET_MODEL_URL
from .utils import ensure_model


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
        return faces[:, :4].astype(int)


FACE_DETECTORS: dict[FaceDetectionModel, type[FaceDetection]] = {
    FaceDetectionModel.HAAR: HaarCascadeFaceDetection,
    FaceDetectionModel.YUNET: YuNetFaceDetection,
}
