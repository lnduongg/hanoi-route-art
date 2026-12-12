
import argparse
from pathlib import Path

import cv2


INPUT_DIR = Path(__file__).resolve().parent / "data" / "input"
VIDEO_PATH = INPUT_DIR / "bad_apple.mp4"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--time",
        type=float,
        default=30.0
    )

    args = parser.parse_args()

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("Cannot open video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    if fps <= 0:
        cap.release()
        raise RuntimeError("Invalid video FPS.")

    frame_index = int(args.time * fps)

    if not 0 <= frame_index < frame_count:
        cap.release()
        raise ValueError("Timestamp outside video duration.")

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

    success, frame = cap.read()
    cap.release()

    if not success:
        raise RuntimeError("Cannot extract frame.")

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(
        gray, 127, 255, cv2.THRESH_BINARY
    )

    output_path = INPUT_DIR / "bad_apple_frame.png"

    if not cv2.imwrite(str(output_path), binary):
        raise RuntimeError("Cannot save frame.")

    print(f"[VIDEO] FPS: {fps:.2f}")
    print(f"[VIDEO] Frame: {frame_index}")
    print(f"[VIDEO] Timestamp: {args.time:.2f}s")
    print(f"[SUCCESS] Saved: {output_path}")


if __name__ == "__main__":
    main()
