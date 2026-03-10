"""
esp32cam_yolo_detect.py
-----------------------
ESP32-CAM Stream + YOLOv8 Object Detection
===========================================

ESP32-CAM  →  WiFi Stream  →  Python reads frames  →  YOLOv8 detects objects
                                                     →  Video Recorder saves clips
                                                     →  Event Logger saves JSON
                                                     →  Dashboard shows results

Usage:
    python esp32cam_yolo_detect.py --ip 192.168.1.100
    python esp32cam_yolo_detect.py --ip 192.168.1.100 --stream-port 81
    python esp32cam_yolo_detect.py --ip 192.168.1.100 --no-display

IMPORTANT:
    - ESP32-CAM must be connected to same WiFi as your laptop
    - Find ESP32 IP address from Serial Monitor (e.g. 192.168.1.100)
    - Stream URL format: http://<IP>:81/stream
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ESP32-YOLO")


# ══════════════════════════════════════════════════════════════════════════════
# ESP32-CAM STREAM READER
# ══════════════════════════════════════════════════════════════════════════════

class ESP32CamStream:
    """
    Reads MJPEG stream from ESP32-CAM.

    ESP32-CAM's built-in web server streams MJPEG at:
        http://<IP>:81/stream

    MJPEG = sequence of JPEG images separated by boundary markers.
    We parse the raw bytes to extract each JPEG frame.
    """

    STREAM_BOUNDARY = b"--123456789000000000000987654321"

    def __init__(self, ip: str, port: int = 81, timeout: int = 10):
        self.stream_url = f"http://{ip}:{port}/stream"
        self.timeout = timeout
        self._stream = None
        self._connected = False
        self._latest_frame = None
        self._lock = threading.Lock()
        self._running = False
        self._thread = None

    def connect(self) -> bool:
        """Open connection to ESP32-CAM stream."""
        try:
            logger.info("Connecting to ESP32-CAM at: %s", self.stream_url)
            self._stream = urllib.request.urlopen(
                self.stream_url, timeout=self.timeout
            )
            self._connected = True
            logger.info("✅ Connected to ESP32-CAM stream!")
            return True
        except Exception as e:
            logger.error("❌ Cannot connect to ESP32-CAM: %s", e)
            logger.error("   Check: Is ESP32-CAM powered on and on same WiFi?")
            logger.error("   Check: IP correct? Use Serial Monitor to find IP.")
            return False

    def start(self):
        """Start background thread to continuously read frames."""
        if not self._connected:
            if not self.connect():
                return False
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()
        return True

    def read(self):
        """
        Get the latest frame.
        Returns: (True, frame) or (False, None)
        """
        with self._lock:
            if self._latest_frame is not None:
                return True, self._latest_frame.copy()
        return False, None

    def stop(self):
        self._running = False
        if self._stream:
            try:
                self._stream.close()
            except Exception:
                pass

    def _read_loop(self):
        """
        Parse MJPEG stream bytes.

        MJPEG boundary format:
            --boundary\\r\\n
            Content-Type: image/jpeg\\r\\n
            Content-Length: <size>\\r\\n
            \\r\\n
            <JPEG bytes>
            \\r\\n
        """
        buffer = bytes()
        while self._running:
            try:
                chunk = self._stream.read(4096)
                if not chunk:
                    break
                buffer += chunk

                # Find JPEG start (FF D8) and end (FF D9) markers
                start = buffer.find(b'\xff\xd8')
                end   = buffer.find(b'\xff\xd9')

                if start != -1 and end != -1 and end > start:
                    jpg_bytes = buffer[start:end + 2]
                    buffer = buffer[end + 2:]

                    # Decode JPEG bytes to OpenCV BGR frame
                    frame = cv2.imdecode(
                        np.frombuffer(jpg_bytes, dtype=np.uint8),
                        cv2.IMREAD_COLOR
                    )
                    if frame is not None:
                        with self._lock:
                            self._latest_frame = frame

            except Exception as e:
                if self._running:
                    logger.warning("Stream read error: %s — retrying...", e)
                    time.sleep(0.5)
                break


# ══════════════════════════════════════════════════════════════════════════════
# YOLO DETECTOR
# ══════════════════════════════════════════════════════════════════════════════

class YOLODetector:
    """
    YOLOv8 object detector.

    Runs on LAPTOP (not ESP32) because:
      - YOLOv8 needs ~200MB RAM minimum
      - ESP32-CAM has only 520KB SRAM + 4MB PSRAM
      - Inference on CPU laptop: ~80 FPS (yolov8n)
      - Inference on ESP32: not possible with full YOLO
    """

    # Objects we care about for surveillance
    PRIORITY_LABELS = {
        "person":     ("human",   (0, 0, 255)),     # Red
        "car":        ("vehicle", (0, 165, 255)),    # Orange
        "truck":      ("vehicle", (0, 165, 255)),
        "bus":        ("vehicle", (0, 165, 255)),
        "motorcycle": ("vehicle", (0, 165, 255)),
        "bicycle":    ("vehicle", (0, 165, 255)),
        "dog":        ("animal",  (0, 255, 255)),    # Yellow
        "cat":        ("animal",  (0, 255, 255)),
        "bird":       ("animal",  (0, 255, 255)),
        "elephant":   ("animal",  (0, 200, 100)),    # Green — special
        "horse":      ("animal",  (0, 255, 255)),
        "cow":        ("animal",  (0, 255, 255)),
    }

    def __init__(self, model_path: str = "yolov8n.pt", conf: float = 0.40):
        self.conf = conf
        self.model = None
        self._load(model_path)

    def _load(self, model_path: str):
        try:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            logger.info("✅ YOLOv8 model loaded: %s", model_path)
        except ImportError:
            logger.warning("ultralytics not installed! Run: pip install ultralytics")
        except Exception as e:
            logger.error("Model load failed: %s", e)

    def detect(self, frame: np.ndarray) -> dict:
        """
        Run inference on a frame.

        Returns dict:
            triggered     (bool)   — any priority object found
            detections    (list)   — list of detection dicts
            annotated     (ndarray)— frame with boxes drawn
            primary_label (str)    — highest-conf detection label
            primary_conf  (float)  — confidence of primary detection
            category      (str)    — human/vehicle/animal/other
        """
        if self.model is None:
            return self._empty(frame)

        results = self.model(frame, conf=self.conf, verbose=False)
        detections = []

        for result in results:
            for box in (result.boxes or []):
                label = result.names[int(box.cls[0])]
                conf  = float(box.conf[0])
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])

                category, colour = self.PRIORITY_LABELS.get(
                    label, ("other", (180, 180, 180))
                )
                detections.append({
                    "label": label, "conf": conf,
                    "bbox": (x1, y1, x2, y2),
                    "category": category, "colour": colour
                })

        # Draw boxes
        annotated = frame.copy()
        for d in detections:
            x1, y1, x2, y2 = d["bbox"]
            colour = d["colour"]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), colour, 2)
            text = f"{d['label'].upper()} {d['conf']:.0%}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(annotated, (x1, y1-th-10), (x1+tw+6, y1), colour, -1)
            cv2.putText(annotated, text, (x1+3, y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)

        # Find best priority detection
        priority = [d for d in detections if d["category"] != "other"]
        triggered = len(priority) > 0
        primary = max(priority, key=lambda d: d["conf"]) if priority else None

        return {
            "triggered":     triggered,
            "detections":    detections,
            "annotated":     annotated,
            "primary_label": primary["label"] if primary else "",
            "primary_conf":  primary["conf"]  if primary else 0.0,
            "category":      primary["category"] if primary else "",
        }

    @staticmethod
    def _empty(frame):
        return {
            "triggered": False, "detections": [],
            "annotated": frame.copy(),
            "primary_label": "", "primary_conf": 0.0, "category": "",
        }


# ══════════════════════════════════════════════════════════════════════════════
# SIMPLE VIDEO RECORDER
# ══════════════════════════════════════════════════════════════════════════════

class SimpleRecorder:
    """Saves event clips when triggered."""

    def __init__(self, output_dir: str = "videos", post_secs: float = 4.0):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.post_secs = post_secs

        self._writer = None
        self._recording = False
        self._last_trigger = 0.0
        self._clip_path = ""
        self.clips = []

    @property
    def is_recording(self):
        return self._recording

    def update(self, frame: np.ndarray, triggered: bool, label: str = ""):
        now = time.time()
        finished = None

        if triggered:
            self._last_trigger = now
            if not self._recording:
                self._start(frame, label)

        if self._recording:
            if self._writer:
                self._writer.write(frame)
            if not triggered and (now - self._last_trigger) > self.post_secs:
                finished = self._stop()

        return finished

    def _start(self, frame, label):
        h, w = frame.shape[:2]
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = f"event_{label}_{ts}.avi"
        path = str(self.output_dir / name)
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        self._writer = cv2.VideoWriter(path, fourcc, 15.0, (w, h))
        self._clip_path = path
        self._recording = True
        logger.info("[REC] Started → %s", name)

    def _stop(self):
        path = self._clip_path
        if self._writer:
            self._writer.release()
            self._writer = None
        self._recording = False
        self._clip_path = ""
        self.clips.append(path)
        logger.info("[REC] Saved → %s", path)
        return path

    def stop(self):
        if self._recording:
            self._stop()


# ══════════════════════════════════════════════════════════════════════════════
# SIMPLE EVENT LOGGER
# ══════════════════════════════════════════════════════════════════════════════

import json

class EventLogger:
    """Logs detection events to JSON file."""

    def __init__(self, log_path: str = "logs/events.json"):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(exist_ok=True)
        self.events = []
        self._cooldowns = {}  # category → last log time
        self.COOLDOWN = {"human": 8, "vehicle": 6, "animal": 8, "other": 15}

    def log(self, label: str, conf: float, category: str,
            video_path: str = "", motion_score: float = 0.0) -> bool:
        """
        Log an event. Returns True if logged (not in cooldown).
        """
        now = time.time()
        last = self._cooldowns.get(category, 0)
        cooldown = self.COOLDOWN.get(category, 10)

        if now - last < cooldown:
            return False  # still in cooldown

        self._cooldowns[category] = now
        event = {
            "id":         len(self.events) + 1,
            "timestamp":  datetime.now().isoformat(),
            "label":      label,
            "confidence": round(conf, 3),
            "category":   category,
            "video_path": Path(video_path).name if video_path else "",
            "motion_score": round(motion_score, 4),
        }
        self.events.append(event)
        self._save()

        logger.info("🚨 EVENT #%d — %s (%.0f%%) [%s]",
                    event["id"], label.upper(), conf*100, category)
        return True

    def _save(self):
        with open(self.log_path, "w") as f:
            json.dump(self.events, f, indent=2)

    def stats(self):
        cats = [e["category"] for e in self.events]
        return {
            "total":    len(self.events),
            "humans":   cats.count("human"),
            "vehicles": cats.count("vehicle"),
            "animals":  cats.count("animal"),
        }


# ══════════════════════════════════════════════════════════════════════════════
# OSD OVERLAY
# ══════════════════════════════════════════════════════════════════════════════

def draw_osd(frame: np.ndarray, info: dict):
    """Draw On-Screen Display on frame."""
    h, w = frame.shape[:2]

    # Top-left stats panel
    lines = [
        f"SOURCE: ESP32-CAM",
        f"FPS:    {info.get('fps', 0):.1f}",
        f"Events: {info.get('events', 0)}",
        f"REC:    {'● ON' if info.get('recording') else '○ OFF'}",
    ]
    for i, line in enumerate(lines):
        colour = (0, 255, 0) if "ON" in line else (0, 220, 180)
        cv2.putText(frame, line, (10, 22 + i*22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)

    # Recording indicator
    if info.get("recording"):
        cv2.circle(frame, (w-20, 20), 10, (0, 0, 255), -1)
        cv2.putText(frame, "REC", (w-60, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

    # Timestamp bottom
    ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    cv2.putText(frame, ts, (10, h-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160,160,160), 1)

    # Source label
    cv2.putText(frame, "ESP32-CAM | YOLO on Laptop", (w//2-140, h-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100,200,255), 1)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APPLICATION
# ══════════════════════════════════════════════════════════════════════════════

class FPSTracker:
    def __init__(self, window=20):
        self._t = []
        self._w = window
        self.fps = 0.0

    def tick(self):
        now = time.time()
        self._t.append(now)
        if len(self._t) > self._w:
            self._t.pop(0)
        if len(self._t) > 1:
            self.fps = (len(self._t)-1) / (self._t[-1] - self._t[0])


def run(args):
    Path(args.videos_dir).mkdir(exist_ok=True)
    Path(args.logs_dir).mkdir(exist_ok=True)

    # ── Initialise components ─────────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("  IoT Drone — ESP32-CAM + YOLOv8 Detection System")
    logger.info("=" * 55)

    # Camera source: ESP32-CAM stream OR fallback to webcam/file
    if args.esp32_ip:
        cam = ESP32CamStream(ip=args.esp32_ip, port=args.stream_port)
        if not cam.start():
            logger.error("Cannot connect to ESP32-CAM. Exiting.")
            sys.exit(1)
        # Give stream a moment to buffer first frame
        logger.info("Waiting for first frame from ESP32-CAM...")
        time.sleep(2)
    else:
        # Fallback: use webcam or video file
        logger.warning("No ESP32 IP given — using source: %s", args.source)
        cam = None
        cap = cv2.VideoCapture(
            int(args.source) if args.source.isdigit() else args.source
        )

    detector  = YOLODetector(model_path=args.model, conf=args.conf)
    recorder  = SimpleRecorder(output_dir=args.videos_dir, post_secs=4.0)
    ev_logger = EventLogger(log_path=f"{args.logs_dir}/events.json")
    fps_track = FPSTracker()

    frame_n = 0
    YOLO_EVERY = 3   # Run YOLO every N frames to save CPU

    logger.info("Press Q to quit | Dashboard: http://localhost:5000")
    logger.info("-" * 55)

    try:
        while True:
            # ── Read frame ────────────────────────────────────────────
            if cam:
                ok, frame = cam.read()
                if not ok:
                    time.sleep(0.03)
                    continue
            else:
                ok, frame = cap.read()
                if not ok:
                    break

            frame_n += 1
            fps_track.tick()

            # ── YOLO detection (every YOLO_EVERY frames) ──────────────
            if frame_n % YOLO_EVERY == 0:
                result = detector.detect(frame)
            else:
                result = detector._empty(frame)

            display = result["annotated"]

            # ── Record if triggered ────────────────────────────────────
            finished_clip = recorder.update(
                frame=display,
                triggered=result["triggered"],
                label=result["primary_label"]
            )

            # ── Log event ─────────────────────────────────────────────
            if result["triggered"]:
                logged = ev_logger.log(
                    label=result["primary_label"],
                    conf=result["primary_conf"],
                    category=result["category"],
                    video_path=finished_clip or "",
                )
                if logged:
                    print(f"\n  🚨 ALERT: {result['primary_label'].upper()} detected "
                          f"({result['primary_conf']:.0%} confidence)\n")

            # ── OSD overlay ───────────────────────────────────────────
            draw_osd(display, {
                "fps":       fps_track.fps,
                "events":    len(ev_logger.events),
                "recording": recorder.is_recording,
            })

            # ── Display window ────────────────────────────────────────
            if not args.no_display:
                cv2.imshow("ESP32-CAM | YOLOv8 Detection", display)
                if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                    break

    except KeyboardInterrupt:
        logger.info("Stopped by user.")
    finally:
        if cam:
            cam.stop()
        elif cap:
            cap.release()
        recorder.stop()
        cv2.destroyAllWindows()

        stats = ev_logger.stats()
        logger.info("─" * 40)
        logger.info("SESSION SUMMARY")
        logger.info("  Frames processed : %d", frame_n)
        logger.info("  Total events     : %d", stats["total"])
        logger.info("  Humans           : %d", stats["humans"])
        logger.info("  Vehicles         : %d", stats["vehicles"])
        logger.info("  Animals          : %d", stats["animals"])
        logger.info("  Clips saved      : %d", len(recorder.clips))
        logger.info("─" * 40)


def parse_args():
    p = argparse.ArgumentParser(description="ESP32-CAM + YOLOv8 Drone Detection")
    p.add_argument("--esp32-ip",     default="",       help="ESP32-CAM IP address (e.g. 192.168.1.100)")
    p.add_argument("--stream-port",  default=81, type=int, help="ESP32 stream port (default: 81)")
    p.add_argument("--source",       default="0",      help="Fallback source if no ESP32 IP given")
    p.add_argument("--model",        default="yolov8n.pt", help="YOLO model path")
    p.add_argument("--conf",         default=0.40, type=float, help="Confidence threshold")
    p.add_argument("--no-display",   action="store_true", help="Headless mode (no window)")
    p.add_argument("--videos-dir",   default="videos", help="Folder to save clips")
    p.add_argument("--logs-dir",     default="logs",   help="Folder for event logs")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args)