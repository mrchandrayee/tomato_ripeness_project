"""HSV-based tomato ripeness classification."""
from dataclasses import dataclass, field
from typing import Dict, Tuple
import cv2
import numpy as np

RIPENESS_ORDER = ("green", "yellow", "red")
RIPENESS_COLORS = {
    "green": (0, 200, 0),
    "yellow": (0, 220, 255),
    "red": (0, 80, 255),
    "unknown": (180, 180, 180),
}

@dataclass
class RipenessConfig:
    green_ratio: float = 0.20
    yellow_ratio: float = 0.18
    red_ratio: float = 0.18
    min_pixels: int = 20

@dataclass
class RipenessResult:
    label: str
    green_ratio: float
    yellow_ratio: float
    red_ratio: float

@dataclass
class RipenessSummary:
    counts: Dict[str, int] = field(default_factory=lambda: {k: 0 for k in RIPENESS_ORDER})
    unknown: int = 0

    @property
    def total(self):
        return sum(self.counts.values()) + self.unknown

    def percent(self, label):
        return 100.0 * self.counts.get(label, 0) / self.total if self.total else 0.0

    def hud_line(self):
        counts = " ".join(f"{k}={self.counts[k]}" for k in RIPENESS_ORDER)
        ratios = " ".join(f"{k}={self.percent(k):.0f}%" for k in RIPENESS_ORDER)
        return f"{counts} ({ratios})"

def classify_ripeness_hsv(crop: np.ndarray, config: RipenessConfig = None) -> RipenessResult:
    config = config or RipenessConfig()
    if crop is None or crop.size == 0:
        return RipenessResult("unknown", 0.0, 0.0, 0.0)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    valid = (s >= 45) & (v >= 35)
    total = int(valid.sum())
    if total < config.min_pixels:
        return RipenessResult("unknown", 0.0, 0.0, 0.0)

    # OpenCV hue range: 0..179. Red wraps around zero.
    green = valid & (h >= 30) & (h <= 90)
    yellow = valid & (h >= 18) & (h < 38)
    red = valid & ((h <= 10) | (h >= 170))
    gr, yr, rr = (float(mask.sum()) / total for mask in (green, yellow, red))

    # Dominant colour with a small minimum coverage threshold.
    scores = {"green": gr, "yellow": yr, "red": rr}
    label = max(scores, key=scores.get)
    if scores[label] < 0.08:
        label = "unknown"
    return RipenessResult(label, gr, yr, rr)
