"""Tomato candidate detection: optional YOLO or HSV contour fallback."""
import cv2
import numpy as np
from dataclasses import dataclass

@dataclass
class Detection:
    bbox: tuple
    confidence: float = 1.0
    class_name: str = "tomato"

class TomatoDetector:
    def __init__(self, mode="hsv", model_path=None, confidence=0.25):
        self.mode = mode
        self.confidence = confidence
        self.model = None
        if mode == "yolov8":
            if not model_path:
                raise ValueError("--model is required for --detector yolov8")
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError("Install ultralytics: pip install ultralytics") from exc
            self.model = YOLO(model_path)

    def predict(self, frame):
        if self.mode == "yolov8":
            results = self.model.predict(frame, conf=self.confidence, verbose=False)
            detections = []
            for result in results:
                names = result.names
                if result.boxes is None:
                    continue
                for box in result.boxes:
                    cls_id = int(box.cls.item())
                    name = str(names.get(cls_id, cls_id)).lower()
                    # Custom model may label the class as tomato/tomatoes.
                    if "tomato" not in name:
                        continue
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    detections.append(Detection((x1, y1, x2, y2), float(box.conf.item()), name))
            return detections

        # Fallback: find coloured, reasonably saturated blobs.
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([0, 45, 35]), np.array([179, 255, 255]))
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = frame.shape[:2]
        found = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < max(100, (h*w)*0.00015):
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            # Avoid extremely thin regions and near-full-frame detections.
            if bh == 0 or bw / bh < 0.35 or bw / bh > 2.2:
                continue
            if bw > w * 0.8 or bh > h * 0.8:
                continue
            found.append(Detection((x, y, x+bw, y+bh), 0.50, "candidate"))
        return found
