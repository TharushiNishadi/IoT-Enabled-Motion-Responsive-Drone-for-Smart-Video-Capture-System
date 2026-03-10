"""
motion_detection.py
-------------------
Motion Detection Module for IoT-Enabled Drone System
Uses frame differencing (OpenCV) to detect motion between consecutive frames.
Returns a boolean trigger and annotated frame for downstream processing.
"""

import cv2
import numpy as np


class MotionDetector:
    """
    Detects motion between video frames using background subtraction.

    How it works:
    1. Convert each frame to grayscale and apply Gaussian blur (removes noise).
    2. Compute absolute pixel difference between current and previous frame.
    3. Apply a binary threshold — pixels that changed a lot become white.
    4. Find contours (connected white blobs) in the threshold image.
    5. If any contour is large enough (> min_area), motion is declared.

    Parameters:
        min_area (int):        Minimum contour area in pixels to count as motion.
        threshold_value (int): Pixel-difference intensity to count as "changed".
        blur_size (int):       Gaussian blur kernel size (must be odd).
        history (int):         Number of frames for background model (MOG2).
    """

    def __init__(
        self,
        min_area: int = 3000,
        threshold_value: int = 25,
        blur_size: int = 21,
        use_mog2: bool = False,
    ):
        self.min_area = min_area
        self.threshold_value = threshold_value
        self.blur_size = blur_size
        self.use_mog2 = use_mog2

        self._prev_frame = None

        # Optional: MOG2 background subtractor (better for outdoor/dynamic scenes)
        self._mog2 = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=50, detectShadows=False
        ) if use_mog2 else None

        # Morphological kernel to clean up noise in mask
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> dict:
        """
        Analyse a single frame for motion.

        Args:
            frame: BGR image as numpy array (from cv2.VideoCapture.read()).

        Returns:
            dict with keys:
                motion_detected (bool)  — True if significant motion found
                contours        (list)  — detected contour rectangles [(x,y,w,h), ...]
                annotated_frame (ndarray) — frame with green bounding boxes drawn
                motion_score    (float) — ratio of changed pixels (0.0–1.0)
        """
        gray = self._preprocess(frame)

        if self.use_mog2:
            mask = self._mog2_mask(gray)
        else:
            mask = self._frame_diff_mask(gray)

        contours_raw, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        significant_contours = [
            cv2.boundingRect(c)
            for c in contours_raw
            if cv2.contourArea(c) > self.min_area
        ]

        motion_detected = len(significant_contours) > 0
        motion_score = float(np.count_nonzero(mask)) / float(mask.size)

        annotated = self._draw_boxes(frame.copy(), significant_contours)

        return {
            "motion_detected": motion_detected,
            "contours": significant_contours,
            "annotated_frame": annotated,
            "motion_score": round(motion_score, 4),
        }

    def reset(self):
        """Reset stored previous frame (call when changing video source)."""
        self._prev_frame = None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Convert to grayscale and blur to reduce sensor noise."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (self.blur_size, self.blur_size), 0)

    def _frame_diff_mask(self, gray: np.ndarray) -> np.ndarray:
        """Simple absolute frame differencing."""
        if self._prev_frame is None:
            self._prev_frame = gray
            return np.zeros_like(gray)

        diff = cv2.absdiff(self._prev_frame, gray)
        self._prev_frame = gray

        _, thresh = cv2.threshold(diff, self.threshold_value, 255, cv2.THRESH_BINARY)
        # Dilate to fill small gaps between blobs
        return cv2.dilate(thresh, self._kernel, iterations=2)

    def _mog2_mask(self, gray: np.ndarray) -> np.ndarray:
        """Background subtraction using MOG2 (more robust in changing light)."""
        mask = self._mog2.apply(gray)
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)

    @staticmethod
    def _draw_boxes(
        frame: np.ndarray, contours: list
    ) -> np.ndarray:
        """Draw green bounding boxes around detected motion areas."""
        for x, y, w, h in contours:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                "MOTION",
                (x, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )
        return frame
