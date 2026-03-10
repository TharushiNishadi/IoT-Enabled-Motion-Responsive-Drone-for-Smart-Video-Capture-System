"""
decision_engine.py
------------------
Decision Logic Layer

The Decision Engine sits between the AI detector and the recorder/logger.
It applies filtering rules to avoid:
  - False positives (low-confidence detections)
  - Flooding the log with duplicate events for the same continuous detection
  - Logging insignificant movement with no identifiable object

Rules:
  1. Only trigger if BOTH motion AND object detection agree.
  2. Enforce a minimum confidence threshold per category.
  3. Apply a cooldown between logging events for the same object category
     (prevents 100 log entries for one person walking past).
  4. Optionally require N consecutive triggered frames before acting
     (reduces brief false positives from lighting changes).
"""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import Deque, Dict, Optional

logger = logging.getLogger(__name__)


# Per-category confidence thresholds (can be tuned)
DEFAULT_THRESHOLDS: Dict[str, float] = {
    "human":   0.45,
    "vehicle": 0.40,
    "animal":  0.40,
    "other":   0.60,
}

# Cooldown in seconds per category (don't re-log the same thing repeatedly)
DEFAULT_COOLDOWNS: Dict[str, float] = {
    "human":   8.0,
    "vehicle": 6.0,
    "animal":  8.0,
    "other":   15.0,
}


class DecisionEngine:
    """
    Applies business logic to decide whether to record and log an event.

    Args:
        require_motion:         If True, AI trigger is ignored unless motion
                                was also detected in the same frame.
        consecutive_frames:     Number of consecutive triggered frames required
                                before an event is raised (1 = instant).
        confidence_thresholds:  Dict of category → min confidence.
        event_cooldowns:        Dict of category → seconds before re-logging.
    """

    def __init__(
        self,
        require_motion: bool = True,
        consecutive_frames: int = 2,
        confidence_thresholds: Optional[Dict[str, float]] = None,
        event_cooldowns: Optional[Dict[str, float]] = None,
    ):
        self.require_motion = require_motion
        self.consecutive_frames = consecutive_frames
        self.thresholds = confidence_thresholds or DEFAULT_THRESHOLDS
        self.cooldowns = event_cooldowns or DEFAULT_COOLDOWNS

        # Rolling window of recent trigger states
        self._trigger_window: Deque[bool] = deque(maxlen=consecutive_frames)

        # Track last log time per category
        self._last_logged: Dict[str, float] = {}

        self.total_decisions = 0
        self.total_triggered = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        motion_detected: bool,
        ai_triggered: bool,
        primary_label: str,
        primary_confidence: float,
        primary_category: str,
    ) -> "Decision":
        """
        Evaluate whether this frame should trigger a recording/log event.

        Returns a Decision namedtuple-like object.
        """
        self.total_decisions += 1

        # Rule 1 — both layers must agree
        if self.require_motion and not motion_detected:
            return self._no("no_motion")

        if not ai_triggered:
            self._trigger_window.append(False)
            return self._no("no_detection")

        # Rule 2 — confidence gate
        threshold = self.thresholds.get(primary_category, 0.5)
        if primary_confidence < threshold:
            return self._no(f"low_confidence({primary_confidence:.2f}<{threshold:.2f})")

        # Rule 3 — consecutive frame requirement
        self._trigger_window.append(True)
        if self._trigger_window.count(True) < self.consecutive_frames:
            return self._no("awaiting_consecutive_frames")

        # Rule 4 — cooldown per category
        now = time.time()
        last = self._last_logged.get(primary_category, 0.0)
        cooldown = self.cooldowns.get(primary_category, 10.0)
        if now - last < cooldown:
            # Still recording (don't log again), but keep recorder alive
            return Decision(
                should_record=True,
                should_log=False,
                reason="cooldown_active",
                label=primary_label,
                confidence=primary_confidence,
                category=primary_category,
            )

        # ✅ All rules passed — trigger event
        self._last_logged[primary_category] = now
        self.total_triggered += 1
        logger.info(
            "[DECISION] ✅ TRIGGER — %s (%.0f%%) cat=%s",
            primary_label, primary_confidence * 100, primary_category,
        )
        return Decision(
            should_record=True,
            should_log=True,
            reason="all_rules_passed",
            label=primary_label,
            confidence=primary_confidence,
            category=primary_category,
        )

    def reset_cooldown(self, category: str):
        """Manually reset cooldown for a category (e.g., for testing)."""
        self._last_logged.pop(category, None)

    def stats(self) -> Dict:
        return {
            "total_frames_evaluated": self.total_decisions,
            "events_triggered":       self.total_triggered,
            "trigger_rate":           (
                f"{self.total_triggered / max(1, self.total_decisions):.1%}"
            ),
        }

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    @staticmethod
    def _no(reason: str) -> "Decision":
        return Decision(
            should_record=False,
            should_log=False,
            reason=reason,
            label="",
            confidence=0.0,
            category="",
        )


class Decision:
    """Result object returned by DecisionEngine.evaluate()."""
    __slots__ = ("should_record", "should_log", "reason", "label", "confidence", "category")

    def __init__(
        self,
        should_record: bool,
        should_log: bool,
        reason: str,
        label: str,
        confidence: float,
        category: str,
    ):
        self.should_record = should_record
        self.should_log = should_log
        self.reason = reason
        self.label = label
        self.confidence = confidence
        self.category = category

    def __repr__(self) -> str:
        return (
            f"Decision(record={self.should_record}, log={self.should_log}, "
            f"label={self.label!r}, reason={self.reason!r})"
        )
