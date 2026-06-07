from __future__ import annotations

import os
import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Generator, List, Optional

import cv2
import numpy as np

from backend.alerts import send_email_alert, send_sms_alert
from backend.event_bus import BUS
from backend.logger import get_logger
from database.db_manager import (
    close_session,
    create_session,
    get_camera,
    get_config,
    get_connection,
    get_system_events,
    get_unissued_violations,
    get_violation_stats,
    insert_speed_record,
    insert_violation,
    list_zones,
    log_system_event,
    queue_alert,
    update_session_progress,
    upsert_stream_status,
    upsert_vehicle,
)
from detection.npr import NumberPlateRecognizer
from detection.multi_tracker import HybridTracker, TrackResult
from detection.speed_estimator import SpeedEstimator
from detection.zone_utils import find_matching_zone, zone_from_record

logger = get_logger("pipeline")
SNAPSHOT_DIR = Path(__file__).resolve().parents[1] / "snapshots"
SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
CLASS_COLORS = {"car": (0, 255, 0), "bus": (255, 165, 0), "truck": (255, 0, 0), "bike": (0, 255, 255), "unknown": (180, 180, 180)}
SEV_COLORS = {"low": (0, 255, 255), "medium": (0, 165, 255), "high": (0, 0, 255), "extreme": (128, 0, 128)}


class CaptureWorker(threading.Thread):
    def __init__(self, source: str, frame_queue: queue.Queue, stop_event: threading.Event, source_type: str = "file") -> None:
        super().__init__(daemon=True)
        self.source = source
        self.source_type = source_type
        self.frame_queue = frame_queue
        self.stop_event = stop_event
        self.cap: Optional[cv2.VideoCapture] = None

    def _open(self) -> Optional[cv2.VideoCapture]:
        cap = cv2.VideoCapture(int(self.source) if str(self.source).isdigit() else self.source)
        return cap if cap.isOpened() else None

    def run(self) -> None:
        reconnects = 0
        self.cap = self._open()
        while not self.stop_event.is_set():
            if self.cap is None:
                if self.source_type == "rtsp" and reconnects < 5:
                    time.sleep(1.0)
                    reconnects += 1
                    self.cap = self._open()
                    continue
                break
            ok, frame = self.cap.read()
            if not ok:
                if self.source_type == "rtsp" and reconnects < 5:
                    reconnects += 1
                    time.sleep(0.5)
                    self.cap.release()
                    self.cap = self._open()
                    continue
                break
            try:
                self.frame_queue.put(frame, timeout=0.5)
            except queue.Full:
                continue
        if self.cap is not None:
            self.cap.release()


@dataclass
class PipelineResult:
    frame_index: int
    tracked: int
    violations: int
    fps: float
    annotated_frame: Optional[np.ndarray]
    latest_records: List[Dict]
    latest_events: List[Dict]
    latest_violation: Optional[Dict]


# Indian-format demo plates, assigned deterministically per tracker id so the same
# vehicle keeps the same plate across frames (used only when demo_plate_mode is on and
# ANPR could not read a real plate — e.g. distant CCTV footage).
_DEMO_STATES = ["MH", "DL", "KA", "GJ", "TN", "UP", "RJ", "WB"]
_DEMO_SERIES = ["AB", "CD", "EF", "GH", "JK", "LM", "PQ", "RS"]


def _cuda_available() -> bool:
    """True only if a CUDA GPU is actually usable. Prevents 'cuda:0' device crashes
    on machines without an NVIDIA GPU (the common case for student laptops)."""
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _demo_plate_for(tracker_id) -> str:
    h = abs(hash(str(tracker_id)))
    st_ = _DEMO_STATES[h % len(_DEMO_STATES)]
    rto = (h // 7) % 99 + 1
    ser = _DEMO_SERIES[(h // 13) % len(_DEMO_SERIES)]
    num = (h // 17) % 9000 + 1000
    return f"{st_}{rto:02d}{ser}{num}"


class AdvancedOverspeedPipeline:
    def __init__(
        self,
        camera_id: int,
        source: str,
        source_type: str = "file",
        model_path: str = "yolov8n.pt",
        event_callback: Optional[Callable[[dict], None]] = None,
        tracker_mode: Optional[str] = None,
        enable_npr: Optional[bool] = None,
        gpu_enabled: Optional[bool] = None,
        frame_skip: Optional[int] = None,
        batch_mode: Optional[bool] = None,
        resize_width: Optional[int] = None,
        demo_plate_mode: bool = False,
    ) -> None:
        self.camera_id = camera_id
        self.source = source
        self.source_type = source_type
        self.event_callback = event_callback or BUS.publish
        self.resize_width = resize_width
        self.demo_plate_mode = demo_plate_mode
        cfg = get_config(camera_id) or {}
        self.speed_limit = float(cfg.get("speed_limit", 60.0))
        self.pixel_scale = float(cfg.get("pixel_to_meter_scale", 0.045))
        self.tracker_mode = tracker_mode or cfg.get("tracker_mode", "bytetrack")
        self.enable_npr = bool(cfg.get("enable_npr", 0) if enable_npr is None else enable_npr)
        requested_gpu = bool(cfg.get("gpu_enabled", 0) if gpu_enabled is None else gpu_enabled)
        # Only use the GPU if CUDA is actually available — otherwise YOLO crashes with a
        # device error on machines without an NVIDIA GPU. Fall back to CPU silently.
        self.gpu_enabled = requested_gpu and _cuda_available()
        if requested_gpu and not self.gpu_enabled:
            logger.warning("GPU requested but no CUDA device found — running on CPU instead.")
        self.frame_skip = max(1, int(cfg.get("frame_skip", 1) if frame_skip is None else frame_skip))
        self.batch_mode = bool(cfg.get("batch_mode", 0) if batch_mode is None else batch_mode)
        self.zones = [zone_from_record(r) for r in list_zones(camera_id)]
        self.tracker = HybridTracker(model_path=model_path, device=("cuda:0" if self.gpu_enabled else "cpu"), tracker_mode=self.tracker_mode)
        self.npr = NumberPlateRecognizer(use_gpu=self.gpu_enabled) if self.enable_npr else None
        # Per-tracker-id history (fallback when no plate known yet)
        self.speed_estimators: Dict[str, SpeedEstimator] = {}
        self.track_histories: Dict[str, List[tuple]] = {}
        # Per-PLATE history and estimators — used once a plate is confirmed so the
        # same physical vehicle keeps its history even if the tracker reassigns a new id.
        self.plate_histories: Dict[str, List[tuple]] = {}
        self.plate_speed_estimators: Dict[str, SpeedEstimator] = {}
        # Maps tracker_id → confirmed plate text (this session)
        self.tracker_to_plate: Dict[str, str] = {}
        # Per-tracker OCR attempt counter (throttle OCR for speed)
        self._ocr_tick: Dict[str, int] = {}
        # Violations: keyed by plate when known, else (session_id, tracker_id)
        self.logged_violations: set = set()
        self.stop_event = threading.Event()
        self.frame_queue: queue.Queue = queue.Queue(maxsize=8)
        self.capture_worker: Optional[CaptureWorker] = None
        self.session_id: Optional[int] = None
        self.frame_count = 0
        self.violation_count = 0
        self.last_fps = 0.0

    def request_stop(self) -> None:
        self.stop_event.set()

    def _publish(self, event: dict) -> None:
        try:
            self.event_callback(event)
        except Exception:
            pass

    def _save_snapshot(self, frame: np.ndarray, tracker_id: str) -> str:
        out = SNAPSHOT_DIR / f"cam{self.camera_id}_v{tracker_id}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
        cv2.imwrite(str(out), frame)
        return str(out)

    def _zone_for_centroid(self, centroid):
        return find_matching_zone(self.zones, centroid)

    def _get_estimator(self, tracker_id: str, pixel_scale: float, fps: float,
                       plate: Optional[str] = None) -> SpeedEstimator:
        """Return the SpeedEstimator for this vehicle. When a confirmed plate is
        available, use the plate-keyed pool so history persists across tracker-id
        reassignments (the same physical vehicle keeps its velocity history)."""
        if plate:
            key = plate.upper().strip()
            if key not in self.plate_speed_estimators:
                # If the tracker pool already has an estimator, migrate it.
                old = self.speed_estimators.get(tracker_id)
                if old:
                    self.plate_speed_estimators[key] = old
                else:
                    self.plate_speed_estimators[key] = SpeedEstimator(fps=fps, pixel_to_meter=pixel_scale, smoothing_window=5)
            est = self.plate_speed_estimators[key]
        else:
            if tracker_id not in self.speed_estimators:
                self.speed_estimators[tracker_id] = SpeedEstimator(fps=fps, pixel_to_meter=pixel_scale, smoothing_window=5)
            est = self.speed_estimators[tracker_id]
        est.fps = fps
        est.pixel_to_meter = pixel_scale
        return est

    def _draw_annotations(self, frame: np.ndarray, tracks: List[TrackResult], speeds: Dict[str, float], latest_meta: Dict[str, dict]) -> np.ndarray:
        overlay = frame.copy()
        for zone in self.zones:
            color = (64, 255, 196) if zone.is_active else (128, 128, 128)
            cv2.rectangle(overlay, (zone.x1, zone.y1), (zone.x2, zone.y2), color, 2)
            cv2.putText(overlay, f"{zone.name} | {zone.speed_limit} km/h", (zone.x1 + 4, max(18, zone.y1 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        for tr in tracks:
            x1, y1, x2, y2 = tr.bbox
            speed = speeds.get(tr.tracker_id)
            color = CLASS_COLORS.get(tr.vehicle_type, (0, 255, 0))
            label = f"V{tr.tracker_id} [{tr.vehicle_type}]"
            if speed is not None:
                label += f" {speed:.1f} km/h"
            meta = latest_meta.get(tr.tracker_id, {})
            if meta.get("severity"):
                color = SEV_COLORS[meta["severity"]]
                label += " !"
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            cv2.circle(overlay, (int(tr.centroid[0]), int(tr.centroid[1])), 5, color, -1)
            if meta.get("plate_text"):
                label += f" | {meta['plate_text']}"
            cv2.putText(overlay, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        cv2.rectangle(overlay, (0, 0), (overlay.shape[1], 36), (0, 0, 0), -1)
        cv2.putText(overlay, f"Frame: {self.frame_count} | FPS: {self.last_fps:.1f} | Tracked: {len(tracks)} | Violations: {self.violation_count} | Speed Limit: {self.speed_limit} km/h", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        return overlay

    def _frames_from_directory(self) -> Generator[np.ndarray, None, None]:
        files = sorted([p for p in Path(self.source).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        for path in files:
            if self.stop_event.is_set():
                break
            frame = cv2.imread(str(path))
            if frame is not None:
                yield frame

    def _iter_frames(self):
        if os.path.isdir(self.source):
            yield from self._frames_from_directory()
            return
        self.capture_worker = CaptureWorker(self.source, self.frame_queue, self.stop_event, self.source_type)
        self.capture_worker.start()
        while not self.stop_event.is_set():
            try:
                frame = self.frame_queue.get(timeout=1.0)
                yield frame
            except queue.Empty:
                if self.capture_worker and not self.capture_worker.is_alive():
                    break
                continue

    def process(self, max_frames: Optional[int] = None) -> List[Dict]:
        list(self.run_generator(max_frames=max_frames))
        return get_unissued_violations(10)

    def run_generator(self, max_frames: Optional[int] = None) -> Generator[PipelineResult, None, None]:
        source_name = self.source if self.source_type != "webcam" else "0"
        self.session_id = create_session(self.camera_id, source_name, self.source_type)
        logger.info("Session %s started", self.session_id)
        self._publish({"type": "session_started", "camera_id": self.camera_id, "session_id": self.session_id, "source": source_name})
        t_start = time.time()
        try:
            for idx, frame in enumerate(self._iter_frames(), start=1):
                if self.stop_event.is_set():
                    break
                # Skip frames FIRST (before any expensive work) — big speed win on 60fps / 4K video
                if idx % self.frame_skip != 0:
                    continue
                # Hard resolution cap: downscale large frames (e.g. 4K) before detection.
                # Detection accuracy doesn't need >1280px wide; this is the main speed lever.
                target_w = self.resize_width or 960
                if frame.shape[1] > target_w:
                    scale = target_w / frame.shape[1]
                    frame = cv2.resize(frame, (target_w, int(frame.shape[0] * scale)),
                                       interpolation=cv2.INTER_AREA)
                self.frame_count += 1
                if max_frames and self.frame_count > max_frames:
                    break
                tick = time.time()
                tracks = self.tracker.track(frame)
                latest_meta: Dict[str, dict] = {}
                latest_violation = None
                for tr in tracks:
                    zone = self._zone_for_centroid(tr.centroid)
                    applicable_limit = float(zone.speed_limit if zone else self.speed_limit)
                    applicable_scale = float(zone.pixel_to_meter_scale if zone and zone.pixel_to_meter_scale else self.pixel_scale)

                    # ---- ANPR: read the plate efficiently ----
                    # Skip OCR entirely once we already have a confirmed plate for this
                    # tracker (no point re-reading), and only attempt OCR every few frames
                    # per vehicle. This is a major speed win — OCR is the most expensive step.
                    plate_text, plate_conf = (None, 0.0)
                    already_known = self.tracker_to_plate.get(tr.tracker_id)
                    if self.npr and not already_known:
                        self._ocr_tick[tr.tracker_id] = self._ocr_tick.get(tr.tracker_id, 0) + 1
                        if self._ocr_tick[tr.tracker_id] % 3 == 0:   # try OCR every 3rd frame seen
                            plate_text, plate_conf = self.npr.read_plate(frame, tr.bbox)
                    # Demo fallback when OCR can't read (far/blurry footage)
                    if not plate_text and not already_known and self.demo_plate_mode:
                        plate_text = _demo_plate_for(tr.tracker_id)
                        plate_conf = 0.0

                    # If we just confirmed a plate for this tracker, record the mapping.
                    if plate_text:
                        norm_plate = plate_text.upper().strip()
                        self.tracker_to_plate[tr.tracker_id] = norm_plate

                    # Use the confirmed plate from previous frames if current frame
                    # didn't return one (plate OCR is intermittent).
                    confirmed_plate = (
                        plate_text or self.tracker_to_plate.get(tr.tracker_id)
                    )

                    # ---- Position history: keyed by plate when known, else tracker ----
                    if confirmed_plate:
                        norm = confirmed_plate.upper().strip()
                        # Migrate tracker history into plate pool if not done yet.
                        if norm not in self.plate_histories and tr.tracker_id in self.track_histories:
                            self.plate_histories[norm] = list(self.track_histories[tr.tracker_id])
                        hist = self.plate_histories.setdefault(norm, [])
                    else:
                        hist = self.track_histories.setdefault(tr.tracker_id, [])

                    hist.append(tr.centroid)
                    hist[:] = hist[-12:]          # keep 12 positions (was 8) for smoother speed

                    positions = (hist if self.tracker.using_bytetrack
                                 else (self.tracker.get_recent_positions(tr.tracker_id, n=12) or hist))

                    # ---- Speed estimator: plate-keyed when plate known ----
                    estimator = self._get_estimator(tr.tracker_id, applicable_scale, 25.0,
                                                    plate=confirmed_plate)
                    speed = estimator.estimate_speed(positions, vehicle_id=-1) if len(positions) > 1 else None

                    # ---- Upsert vehicle with plate ----
                    vehicle_id = upsert_vehicle(self.session_id, tr.tracker_id, tr.vehicle_type,
                                                confirmed_plate, plate_conf if plate_text else None)

                    if speed is not None:
                        speed_id = insert_speed_record(vehicle_id, speed, applicable_limit,
                                                       zone_id=(zone.zone_id if zone else None),
                                                       centroid=tr.centroid, source_fps=25.0)
                        severity = None
                        # Deduplicate violations: by plate if known, else by (session, tracker)
                        vio_key = (confirmed_plate.upper() if confirmed_plate
                                   else (self.session_id, tr.tracker_id))
                        if speed > applicable_limit and vio_key not in self.logged_violations:
                            snapshot = self._save_snapshot(frame, tr.tracker_id)
                            vio_id = insert_violation(speed_id, speed, applicable_limit, snapshot)
                            self.logged_violations.add(vio_key)
                            self.violation_count += 1
                            severity = "low"
                            excess = speed - applicable_limit
                            if excess > 40:
                                severity = "extreme"
                            elif excess > 25:
                                severity = "high"
                            elif excess > 10:
                                severity = "medium"
                            latest_violation = {"violation_id": vio_id, "vehicle_id": vehicle_id,
                                                "tracker_id": tr.tracker_id, "speed": speed,
                                                "severity": severity, "plate_text": confirmed_plate,
                                                "snapshot": snapshot}
                            subject = f"OverSpeedX violation detected: {confirmed_plate or f'V{vehicle_id}'}"
                            body = (f"Vehicle {confirmed_plate or vehicle_id} detected at {speed:.1f} km/h "
                                    f"(limit {applicable_limit:.1f}) at camera {self.camera_id}.")
                            send_email_alert("traffic-authority@local", subject, body)
                            send_sms_alert("authority-device", body)
                            self._publish({"type": "violation", "camera_id": self.camera_id,
                                           "session_id": self.session_id, "violation_id": vio_id,
                                           "speed": speed, "limit": applicable_limit,
                                           "severity": severity, "plate_text": confirmed_plate})
                        latest_meta[tr.tracker_id] = {"speed": speed, "severity": severity,
                                                       "plate_text": confirmed_plate}
                    else:
                        latest_meta[tr.tracker_id] = {"plate_text": confirmed_plate}
                elapsed = time.time() - tick
                self.last_fps = 1.0 / elapsed if elapsed > 0 else 0.0
                update_session_progress(self.session_id, self.frame_count)
                upsert_stream_status(self.camera_id, True, self.frame_count, self.last_fps, elapsed * 1000.0)
                annotated = self._draw_annotations(frame, tracks, {k: v.get("speed") for k, v in latest_meta.items() if v.get("speed") is not None}, latest_meta)
                latest_records = get_unissued_violations(8)
                latest_events = get_system_events(8)
                self._publish({"type": "frame", "camera_id": self.camera_id, "session_id": self.session_id, "frame_index": self.frame_count, "tracked": len(tracks), "violations": self.violation_count, "fps": self.last_fps})
                yield PipelineResult(self.frame_count, len(tracks), self.violation_count, self.last_fps, annotated, latest_records, latest_events, latest_violation)
            close_session(self.session_id, "completed", notes=f"Completed in {time.time()-t_start:.1f}s")
            upsert_stream_status(self.camera_id, False, self.frame_count, self.last_fps, 0.0)
            self._publish({"type": "session_completed", "camera_id": self.camera_id, "session_id": self.session_id, "frames": self.frame_count})
        except Exception as exc:
            logger.exception("Pipeline failed")
            if self.session_id:
                close_session(self.session_id, "error", notes=str(exc))
            upsert_stream_status(self.camera_id, False, self.frame_count, self.last_fps, 0.0, str(exc))
            log_system_event("monitor", f"Monitoring stopped due to error: {exc}", level="error", camera_id=self.camera_id)
            self._publish({"type": "error", "camera_id": self.camera_id, "session_id": self.session_id, "error": str(exc)})
            raise

