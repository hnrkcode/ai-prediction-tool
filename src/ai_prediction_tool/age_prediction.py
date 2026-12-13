from abc import ABC, abstractmethod
from enum import StrEnum
from typing import override

import cv2 as cv
import numpy as np
lazy from openvino import Core

from .config import AGE_MODEL, AGE_MODEL_URL, CAFFE_MODEL, CAFFE_MODEL_URL, MIVOLO_MODEL, MIVOLO_MODEL_URL
from .utils import ensure_model


class AgePredictionModel(StrEnum):
    DEX = "dex"
    MIVOLO_V2 = "mivolo-v2"


class AgePredictor(ABC):
    @abstractmethod
    def predict(self, face: np.ndarray) -> float:
        """Estimate age in years from a single unresized BGR face crop."""


class DexAgePredictor(AgePredictor):
    def __init__(self) -> None:
        weights = ensure_model(CAFFE_MODEL, CAFFE_MODEL_URL)
        definition = ensure_model(AGE_MODEL, AGE_MODEL_URL)
        self._net = cv.dnn.readNetFromCaffe(str(definition), str(weights))

    @override
    def predict(self, face: np.ndarray) -> float:
        resized_face = cv.resize(face, (224, 224))
        self._net.setInput(cv.dnn.blobFromImage(resized_face))
        probabilities = self._net.forward()
        return float(np.sum(probabilities * np.arange(101)))


class MiVOLOAgePredictor(AgePredictor):
    def __init__(self) -> None:
        path = ensure_model(MIVOLO_MODEL, MIVOLO_MODEL_URL)
        self._model = Core().compile_model(str(path), "CPU")
        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self._std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    @override
    def predict(self, face: np.ndarray) -> float:
        inputs = self._prepare_input(face)
        return float(self._model(inputs)["age"].item())

    def _prepare_input(self, face: np.ndarray) -> np.ndarray:
        size = 384
        height, width = face.shape[:2]
        scale = size / max(height, width)
        width, height = max(1, round(width * scale)), max(1, round(height * scale))
        resized = cv.resize(face, (width, height))
        top, left = (size - height) // 2, (size - width) // 2

        # MiVOLO expects a letterboxed face and a black body image for face-only prediction.
        crops = np.zeros((2, size, size, 3), dtype=np.uint8)
        crops[0, top : top + height, left : left + width] = cv.cvtColor(resized, cv.COLOR_BGR2RGB)
        normalized = (crops.astype(np.float32) / 255 - self._mean) / self._std
        return normalized.transpose(0, 3, 1, 2).reshape(1, 6, size, size)


AGE_PREDICTORS: dict[AgePredictionModel, type[AgePredictor]] = {
    AgePredictionModel.DEX: DexAgePredictor,
    AgePredictionModel.MIVOLO_V2: MiVOLOAgePredictor,
}
