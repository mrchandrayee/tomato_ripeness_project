import argparse
import os
import time
import cv2
from tomato_ripeness.detector import TomatoDetector
from tomato_ripeness.pipeline import TomatoPipeline

def parse_source(value):
    return int(value) if value.isdigit() else value

def main():
    parser = argparse.ArgumentParser(description="Tomato detection and ripeness classification")
    parser.add_argument("--source", default="0", help="camera index, image path, or video path")
    parser.add_argument("--detector", choices=["hsv", "yolov8"], default="hsv")
    parser.add_argument("--model", help="path to tomato-trained YOLO weights")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--output", help="output image path (image input only)")
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()

    detector = TomatoDetector(args.detector, args.model, args.confidence)
    pipeline = TomatoPipeline(detector)
    source = parse_source(args.source)
    os.makedirs("outputs", exist_ok=True)

    # Still image mode
    if isinstance(source, str) and source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
        frame = cv2.imread(source)
        if frame is None:
            raise SystemExit(f"Cannot read image: {source}")
        result, detections, summary = pipeline.process(frame)
        out = args.output or os.path.join("outputs", "result.jpg")
        cv2.imwrite(out, result)
        print(f"Detections: {len(detections)} | {summary.hud_line()} | Saved: {out}")
        if not args.no_display:
            cv2.imshow("Tomato Ripeness", result)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source: {source}")
    writer = None
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frame_count = 0
    started = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result, detections, summary = pipeline.process(frame)
        frame_count += 1
        if writer is None:
            height, width = result.shape[:2]
            writer = cv2.VideoWriter("outputs/processed.mp4",
                cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        writer.write(result)
        if not args.no_display:
            cv2.imshow("Tomato Detection & Ripeness (q to quit)", result)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if writer:
        writer.release()
    if not args.no_display:
        cv2.destroyAllWindows()
    elapsed = max(time.time()-started, 1e-6)
    print(f"Processed {frame_count} frames in {elapsed:.1f}s ({frame_count/elapsed:.2f} FPS)")
    print("Saved video: outputs/processed.mp4")

if __name__ == "__main__":
    main()
