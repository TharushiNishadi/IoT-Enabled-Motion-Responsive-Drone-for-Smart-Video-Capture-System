"""
video_recorder.py
-----------------
Video Recording Module
Writes annotated frames to .avi video files when triggered by detection events.

Design decisions:
  - Each detection event creates a NEW video file (timestamped name).
  - Records a configurable number of seconds AFTER the last motion frame
    (so the object doesn't just appear and disappear instantly).
  - Uses XVID codec (widely supported, no dependencies needed).
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class VideoRecorder:
    """
    Manages writing video clips to disk.

    States:
        IDLE      — not recording
        RECORDING — actively writing frames to file
        COOLDOWN  — last trigger seen; keep recording for `post_trigger_secs`

    Usage:
        recorder = VideoRecorder(output_dir="videos/")
        # In camera loop:
        recorder.update(frame, triggered=result.triggered, label=result.primary_label)
        # At program exit:
        recorder.stop()
    """

    IDLE = "IDLE"
    RECORDING = "RECORDING"
    COOLDOWN = "COOLDOWN"

    def __init__(
        self,
        output_dir: str = "videos",
        fps: float = 20.0,
        post_trigger_secs: float = 3.0,
        max_clip_secs: float = 60.0,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.fps = fps
        self.post_trigger_secs = post_trigger_secs
        self.max_clip_secs = max_clip_secs

        self._state: str = self.IDLE
        self._writer: Optional[cv2.VideoWriter] = None
        self._current_path: str = ""
        self._last_trigger_time: float = 0.0
        self._clip_start_time: float = 0.0

        self.clips_saved: list[str] = []    # paths of all finished clips

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def is_recording(self) -> bool:
        return self._state in (self.RECORDING, self.COOLDOWN)

    @property
    def state(self) -> str:
        return self._state

    @property
    def current_clip(self) -> str:
        return self._current_path

    def update(
        self,
        frame: np.ndarray,
        triggered: bool,
        label: str = "",
    ) -> Optional[str]:
        """
        Call this once per frame.

        Args:
            frame:     BGR frame to (possibly) write.
            triggered: Whether the AI detected a priority object this frame.
            label:     Object label for file naming (e.g. "person").

        Returns:
            Path to completed clip if a clip was just finished, else None.
        """
        now = time.time()
        finished_clip: Optional[str] = None

        if triggered:
            self._last_trigger_time = now
            if self._state == self.IDLE:
                self._start_recording(frame, label, now)
            elif self._state == self.COOLDOWN:
                self._state = self.RECORDING   # extend recording

        # Determine state transitions
        if self._state == self.RECORDING:
            # Check if max clip length reached
            if now - self._clip_start_time >= self.max_clip_secs:
                finished_clip = self._stop_recording()
            elif not triggered:
                self._state = self.COOLDOWN

        elif self._state == self.COOLDOWN:
            elapsed_since_trigger = now - self._last_trigger_time
            if elapsed_since_trigger >= self.post_trigger_secs:
                finished_clip = self._stop_recording()

        # Write frame if actively recording
        if self._state in (self.RECORDING, self.COOLDOWN) and self._writer:
            self._writer.write(frame)

        return finished_clip

    def stop(self) -> Optional[str]:
        """Force-stop recording. Call on program exit."""
        if self._writer:
            return self._stop_recording()
        return None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _start_recording(self, frame: np.ndarray, label: str, now: float):
        h, w = frame.shape[:2]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_label = label.replace(" ", "_") if label else "event"
        filename = f"event_{safe_label}_{timestamp}.avi"
        path = str(self.output_dir / filename)

        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        self._writer = cv2.VideoWriter(path, fourcc, self.fps, (w, h))

        if not self._writer.isOpened():
            logger.error("Failed to open VideoWriter for: %s", path)
            self._writer = None
            return

        self._current_path = path
        self._clip_start_time = now
        self._state = self.RECORDING
        logger.info("[RECORDER] Started recording → %s", filename)

    def _stop_recording(self) -> str:
        path = self._current_path
        if self._writer:
            self._writer.release()
            self._writer = None

        self._state = self.IDLE
        self._current_path = ""

        if path and os.path.exists(path) and os.path.getsize(path) > 0:
            self.clips_saved.append(path)
            logger.info("[RECORDER] Saved clip → %s", path)
        else:
            logger.warning("[RECORDER] Clip was empty or missing: %s", path)
            path = ""

        return path
