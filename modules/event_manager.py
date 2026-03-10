"""
event_manager.py
----------------
Event Logging & IoT Simulation Layer

Responsibilities:
  1. Write detection events to a structured JSON log file.
  2. Simulate sending data to a cloud IoT service (prints to console / mock HTTP).
  3. Provide query functions for the dashboard.

In a real deployment, the `_send_to_cloud()` method would use:
  - MQTT (paho-mqtt) → AWS IoT Core / Google Firebase
  - REST API         → custom backend
  - Firebase SDK     → Realtime Database

For this prototype, we write to a local JSON file and simulate cloud upload.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class EventManager:
    """
    Thread-safe event logger with IoT cloud simulation.

    Usage:
        em = EventManager(log_path="logs/events.json")
        em.log_event(label="person", confidence=0.91, video_path="videos/clip.avi")
        recent = em.get_recent_events(10)
    """

    def __init__(
        self,
        log_path: str = "logs/events.json",
        cloud_simulate: bool = True,
        cloud_delay_ms: float = 80.0,      # simulated network latency
    ):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.cloud_simulate = cloud_simulate
        self.cloud_delay_ms = cloud_delay_ms

        self._lock = threading.Lock()
        self._events: List[Dict[str, Any]] = []
        self._load_existing()

        self.total_events: int = len(self._events)
        self.total_humans: int   = sum(1 for e in self._events if e.get("category") == "human")
        self.total_vehicles: int = sum(1 for e in self._events if e.get("category") == "vehicle")
        self.total_animals: int  = sum(1 for e in self._events if e.get("category") == "animal")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def log_event(
        self,
        label: str,
        confidence: float,
        category: str = "",
        video_path: str = "",
        motion_score: float = 0.0,
        extra: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Record a detection event.

        Args:
            label:        YOLO class name (e.g. "person").
            confidence:   Detection confidence 0–1.
            category:     "human" | "vehicle" | "animal" | "other".
            video_path:   Path to saved video clip (empty if not yet saved).
            motion_score: Motion intensity from motion detector.
            extra:        Any additional metadata dict.

        Returns:
            The event dict that was logged.
        """
        timestamp = datetime.now().isoformat()
        event: Dict[str, Any] = {
            "id":           self.total_events + 1,
            "timestamp":    timestamp,
            "label":        label,
            "confidence":   round(confidence, 3),
            "category":     category or self._infer_category(label),
            "motion_score": round(motion_score, 4),
            "video_path":   os.path.basename(video_path) if video_path else "",
            "extra":        extra or {},
        }

        with self._lock:
            self._events.append(event)
            self._update_counters(event)
            self._persist()

        logger.info(
            "[EVENT] #%d %s (%.0f%%) — %s",
            event["id"], label, confidence * 100, timestamp,
        )

        # Cloud upload runs in background thread so it doesn't block the camera loop
        if self.cloud_simulate:
            threading.Thread(
                target=self._send_to_cloud,
                args=(event,),
                daemon=True,
            ).start()

        return event

    def update_video_path(self, event_id: int, video_path: str):
        """
        Once a clip finishes recording, update the saved event with its path.
        Called by the main loop after VideoRecorder finishes a clip.
        """
        with self._lock:
            for ev in self._events:
                if ev["id"] == event_id:
                    ev["video_path"] = os.path.basename(video_path)
                    self._persist()
                    return

    def get_recent_events(self, n: int = 20) -> List[Dict[str, Any]]:
        """Return the N most recent events (newest first)."""
        with self._lock:
            return list(reversed(self._events[-n:]))

    def get_all_events(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(reversed(self._events))

    def get_stats(self) -> Dict[str, Any]:
        """Summary statistics for the dashboard."""
        with self._lock:
            return {
                "total_events":    self.total_events,
                "total_humans":    self.total_humans,
                "total_vehicles":  self.total_vehicles,
                "total_animals":   self.total_animals,
                "last_event_time": self._events[-1]["timestamp"] if self._events else "—",
            }

    def clear_events(self):
        """Wipe all events (useful for testing)."""
        with self._lock:
            self._events.clear()
            self.total_events = 0
            self.total_humans = 0
            self.total_vehicles = 0
            self.total_animals = 0
            self._persist()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_existing(self):
        """Load previously saved events from disk on startup."""
        if self.log_path.exists():
            try:
                with open(self.log_path, "r") as f:
                    self._events = json.load(f)
                logger.info("Loaded %d existing events from %s", len(self._events), self.log_path)
            except (json.JSONDecodeError, IOError) as exc:
                logger.warning("Could not read event log (%s), starting fresh.", exc)
                self._events = []
        else:
            self._events = []

    def _persist(self):
        """Write events to disk (called inside lock)."""
        try:
            with open(self.log_path, "w") as f:
                json.dump(self._events, f, indent=2)
        except IOError as exc:
            logger.error("Failed to write event log: %s", exc)

    def _update_counters(self, event: Dict):
        self.total_events += 1
        cat = event.get("category", "")
        if cat == "human":
            self.total_humans += 1
        elif cat == "vehicle":
            self.total_vehicles += 1
        elif cat == "animal":
            self.total_animals += 1

    def _send_to_cloud(self, event: Dict):
        """
        Simulated cloud upload.

        In production this would be:
            import paho.mqtt.publish as mqtt_pub
            mqtt_pub.single(topic, json.dumps(event), hostname=MQTT_BROKER)
        or:
            requests.post(FIREBASE_URL + "/events.json", json=event)
        """
        time.sleep(self.cloud_delay_ms / 1000.0)   # simulate network delay
        logger.debug(
            "[CLOUD-SIM] Event #%d uploaded — label=%s conf=%.2f",
            event["id"], event["label"], event["confidence"],
        )

    @staticmethod
    def _infer_category(label: str) -> str:
        if label in {"person"}:
            return "human"
        if label in {"car", "truck", "bus", "motorcycle", "bicycle"}:
            return "vehicle"
        if label in {"bird", "cat", "dog", "horse", "sheep", "cow"}:
            return "animal"
        return "other"
