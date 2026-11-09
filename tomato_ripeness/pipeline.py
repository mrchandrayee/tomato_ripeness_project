"""Detection + per-crop ripeness classification + overlay."""
import cv2
from .detector import TomatoDetector
from .ripeness import classify_ripeness_hsv, RipenessSummary, RIPENESS_COLORS

class TomatoPipeline:
    def __init__(self, detector=None):
        self.detector = detector or TomatoDetector()

    def process(self, frame):
        detections = self.detector.predict(frame)
        summary = RipenessSummary()
        output = frame.copy()
        h, w = frame.shape[:2]

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            crop = frame[y1:y2, x1:x2]
            result = classify_ripeness_hsv(crop)
            if result.label in summary.counts:
                summary.counts[result.label] += 1
            else:
                summary.unknown += 1

            color = RIPENESS_COLORS[result.label]
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            text = f"{result.label} {det.confidence:.2f}"
            cv2.putText(output, text, (x1, max(18, y1-7)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

        cv2.putText(output, summary.hud_line(), (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
        return output, detections, summary
