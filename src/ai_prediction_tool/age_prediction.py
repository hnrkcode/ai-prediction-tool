from abc import ABC, abstractmethod
from enum import StrEnum
from typing import override

import cv2 as cv
import numpy as np

from .config import AGE_MODEL, AGE_MODEL_URL, CAFFE_MODEL, CAFFE_MODEL_URL
from .utils import ensure_model


class AgePredictionModel(StrEnum):
    DEX = "dex"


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


AGE_PREDICTORS: dict[AgePredictionModel, type[AgePredictor]] = {
    AgePredictionModel.DEX: DexAgePredictor,
}
