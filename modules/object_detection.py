"""
object_detection.py
-------------------
AI Object Detection Module — YOLOv8 (Ultralytics)
Runs YOLO inference on frames and returns structured detection results.

How YOLO works (simplified for students):
  - YOLO divides each image into a grid.
  - Each grid cell predicts multiple bounding boxes AND a class label.
  - A confidence score (0–1) reflects how certain the model is.
  - Non-Maximum Suppression (NMS) removes duplicate overlapping boxes.
  - YOLOv8 nano (yolov8n.pt) is ~6 MB and fast enough for edge devices.

Detectable classes we care about (COCO dataset subset):
  person, car, truck, motorcycle, bicycle, bus, bird, cat, dog, horse, sheep, cow
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class Detection:
    """Represents a single object detected in a frame."""
    label: str          # e.g. "person", "car"
    confidence: float   # 0.0 – 1.0
    bbox: tuple         # (x1, y1, x2, y2) in pixels
    category: str       # "human" | "vehicle" | "animal" | "other"

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 3),
            "bbox": list(self.bbox),
            "category": self.category,
        }


@dataclass
class DetectionResult:
    """Aggregated result for one frame."""
    detections: List[Detection] = field(default_factory=list)
    annotated_frame: np.ndarray = field(default=None, repr=False)
    triggered: bool = False          # True if a priority object was found
    primary_label: str = ""          # Highest-confidence priority detection
    primary_confidence: float = 0.0

    @property
    def human_detected(self) -> bool:
        return any(d.category == "human" for d in self.detections)

    @property
    def vehicle_detected(self) -> bool:
        return any(d.category == "vehicle" for d in self.detections)

    @property
    def animal_detected(self) -> bool:
        return any(d.category == "animal" for d in self.detections)


# ── Category mapping ──────────────────────────────────────────────────────────

HUMAN_LABELS = {"person"}
VEHICLE_LABELS = {"car", "truck", "bus", "motorcycle", "bicycle", "train", "boat"}
ANIMAL_LABELS = {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant",
                 "bear", "zebra", "giraffe"}

# Which categories trigger recording (priority order)
PRIORITY_CATEGORIES = {"human", "vehicle", "animal"}

# Box colours per category
CATEGORY_COLOURS = {
    "human":   (0, 0, 255),    # Red
    "vehicle": (255, 165, 0),  # Orange
    "animal":  (0, 255, 255),  # Yellow
    "other":   (200, 200, 200),
}


def _label_to_category(label: str) -> str:
    if label in HUMAN_LABELS:
        return "human"
    if label in VEHICLE_LABELS:
        return "vehicle"
    if label in ANIMAL_LABELS:
        return "animal"
    return "other"


# ── Main class ────────────────────────────────────────────────────────────────

class ObjectDetector:
    """
    Wraps YOLOv8 for drone surveillance object detection.

    Usage:
        detector = ObjectDetector(model_path="yolov8n.pt", confidence=0.45)
        result   = detector.detect(frame)
        if result.triggered:
            print(result.primary_label, result.primary_confidence)
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.40,
        iou_threshold: float = 0.45,
        device: str = "cpu",          # "cpu" or "cuda" if GPU available
    ):
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.model = None
        self._load_model(model_path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> DetectionResult:
        """
        Run inference on a single BGR frame.

        Returns a DetectionResult with all detections + annotated frame.
        Sets `triggered=True` if any priority object (human/vehicle/animal)
        is found above the confidence threshold.
        """
        if self.model is None:
            return self._empty_result(frame)

        try:
            results = self.model(
                frame,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                verbose=False,
            )
        except Exception as exc:
            logger.error("YOLO inference error: %s", exc)
            return self._empty_result(frame)

        detections = self._parse_results(results)
        annotated = self._annotate(frame.copy(), detections)

        # Find the highest-confidence priority detection
        priority = [d for d in detections if d.category in PRIORITY_CATEGORIES]
        triggered = len(priority) > 0

        primary_label = ""
        primary_conf = 0.0
        if priority:
            best = max(priority, key=lambda d: d.confidence)
            primary_label = best.label
            primary_conf = best.confidence

        return DetectionResult(
            detections=detections,
            annotated_frame=annotated,
            triggered=triggered,
            primary_label=primary_label,
            primary_confidence=primary_conf,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_model(self, model_path: str):
        """Load YOLOv8 model. Downloads automatically on first run."""
        try:
            from ultralytics import YOLO          # noqa: PLC0415
            self.model = YOLO(model_path)
            self.model.to(self.device)
            logger.info("YOLOv8 model loaded: %s (device=%s)", model_path, self.device)
        except ImportError:
            logger.warning(
                "ultralytics not installed — running in SIMULATION mode. "
                "Install with: pip install ultralytics"
            )
            self.model = None
        except Exception as exc:
            logger.error("Failed to load model '%s': %s", model_path, exc)
            self.model = None

    def _parse_results(self, results) -> List[Detection]:
        """Convert raw YOLO output into Detection objects."""
        detections: List[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                label = result.names[cls_id]
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])
                category = _label_to_category(label)

                detections.append(
                    Detection(
                        label=label,
                        confidence=conf,
                        bbox=(x1, y1, x2, y2),
                        category=category,
                    )
                )
        return detections

    @staticmethod
    def _annotate(frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """Draw labelled bounding boxes on the frame."""
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            colour = CATEGORY_COLOURS.get(det.category, (200, 200, 200))
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)

            label_text = f"{det.label.upper()} {det.confidence:.0%}"
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)

            # Filled background behind label for readability
            cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), colour, -1)
            cv2.putText(
                frame,
                label_text,
                (x1 + 3, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )
        return frame

    @staticmethod
    def _empty_result(frame: np.ndarray) -> DetectionResult:
        return DetectionResult(annotated_frame=frame.copy())


# ── Simulation helper (used when YOLO unavailable) ────────────────────────────

class SimulatedDetector:
    """
    Fake detector for testing without a real model.
    Cycles through preset scenarios every N frames.
    """
    SCENARIOS = [
        ("person",     0.91, "human",   (100, 80, 280, 400)),
        ("car",        0.85, "vehicle", (300, 150, 580, 350)),
        ("dog",        0.78, "animal",  (50, 200, 200, 380)),
        None,   # no detection
        None,
    ]

    def __init__(self):
        self._idx = 0

    def detect(self, frame: np.ndarray) -> DetectionResult:
        scenario = self.SCENARIOS[self._idx % len(self.SCENARIOS)]
        self._idx += 1

        if scenario is None:
            return DetectionResult(annotated_frame=frame.copy())

        label, conf, category, bbox = scenario
        det = Detection(label=label, confidence=conf, bbox=bbox, category=category)
        annotated = ObjectDetector._annotate(frame.copy(), [det])
        return DetectionResult(
            detections=[det],
            annotated_frame=annotated,
            triggered=True,
            primary_label=label,
            primary_confidence=conf,
        )
