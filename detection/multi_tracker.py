from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from detection.centroid_tracker import CentroidTracker
from detection.vehicle_detector import VEHICLE_CLASSES


@dataclass
class TrackResult:
    tracker_id: str
    bbox: Tuple[int, int, int, int]
    centroid: Tuple[float, float]
    vehicle_type: str
    confidence: float


class HybridTracker:
    """ByteTrack via Ultralytics when available, otherwise fallback centroid tracker."""

    def __init__(self, model_path: str = "yolov8n.pt", conf: float = 0.35, device: str = "cpu", tracker_mode: str = "bytetrack") -> None:
        self.conf = conf
        self.device = device
        self.tracker_mode = tracker_mode
        self.model = None
        self.centroid = CentroidTracker(max_disappeared=25, max_distance=100)
        self._load_model(model_path)

    def _load_model(self, model_path: str) -> None:
        try:
            from ultralytics import YOLO

            self.model = YOLO(model_path)
            self.model.to(self.device)
        except Exception:
            self.model = None

    @property
    def using_bytetrack(self) -> bool:
        return self.model is not None and self.tracker_mode == "bytetrack"

    def track(self, frame) -> List[TrackResult]:
        if self.using_bytetrack:
            results = self.model.track(
                frame,
                persist=True,
                verbose=False,
                conf=self.conf,
                imgsz=640,
                tracker="bytetrack.yaml",
                classes=list(VEHICLE_CLASSES.keys()),
            )
            tracks: List[TrackResult] = []
            for result in results:
                ids = result.boxes.id
                if ids is None:
                    continue
                for i, box in enumerate(result.boxes):
                    cls_id = int(box.cls[0])
                    if cls_id not in VEHICLE_CLASSES:
                        continue
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    track_id = str(int(ids[i].item()))
                    centroid = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
                    tracks.append(
                        TrackResult(
                            tracker_id=track_id,
                            bbox=(x1, y1, x2, y2),
                            centroid=centroid,
                            vehicle_type=VEHICLE_CLASSES[cls_id],
                            confidence=float(box.conf[0]),
                        )
                    )
            return tracks

        # Fallback path: detection-only + centroid matching.
        if self.model is None:
            from detection.vehicle_detector import VehicleDetector

            detector = VehicleDetector(model_path := "yolov8n.pt", confidence=self.conf)
            self.model = detector  # type: ignore[assignment]

        # model may be VehicleDetector or ultralytics YOLO; detect compatibly.
        if hasattr(self.model, "detect"):
            bboxes, classes, confs = self.model.detect(frame)
        else:
            results = self.model(frame, verbose=False, conf=self.conf)
            bboxes, classes, confs = [], [], []
            for result in results:
                for box in result.boxes:
                    cls_id = int(box.cls[0])
                    if cls_id in VEHICLE_CLASSES:
                        bboxes.append(tuple(map(int, box.xyxy[0].tolist())))
                        classes.append(VEHICLE_CLASSES[cls_id])
                        confs.append(float(box.conf[0]))
        objects = self.centroid.update(bboxes, classes)
        reverse_bbox = {}
        for bbox, cls, conf in zip(bboxes, classes, confs):
            x1, y1, x2, y2 = bbox
            c = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0])
            reverse_bbox[(float(c[0]), float(c[1]))] = (bbox, cls, conf)
        tracks = []
        for obj_id, c in objects.items():
            key = (float(c[0]), float(c[1]))
            bbox, cls, conf = reverse_bbox.get(key, ((int(c[0]-20), int(c[1]-20), int(c[0]+20), int(c[1]+20)), self.centroid.vehicle_types.get(obj_id, "car"), 0.7))
            tracks.append(TrackResult(str(obj_id), bbox, key, cls, conf))
        return tracks

    def get_recent_positions(self, tracker_id: str, n: int = 8):
        try:
            obj_id = int(tracker_id)
            return self.centroid.get_recent_positions(obj_id, n)
        except Exception:
            return []
