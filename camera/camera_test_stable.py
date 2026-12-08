"""
STABLE CAMERA TEST V4

This test intentionally does NO lid detection and NO dataset processing.
Its only job is to verify that the USB camera stream itself is stable.

If this screen goes black here, the problem is camera/USB/driver/bandwidth,
not the dataset algorithm.
"""

import sys
from pathlib import Path
import time
import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import CAMERA_INDEX, CAM_WIDTH, CAM_HEIGHT, CAM_FPS, CAMERA_FOURCC


WINDOW = "STABLE CAMERA TEST V4"


def open_camera():
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open camera index {CAMERA_INDEX}"
        )

    # IMPORTANT: request compressed MJPG stream.
    fourcc = cv2.VideoWriter_fourcc(*CAMERA_FOURCC)
    cap.set(cv2.CAP_PROP_FOURCC, fourcc)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    return cap


def main():
    cap = open_camera()

    print("=" * 65)
    print(" STABLE CAMERA TEST V4")
    print("=" * 65)
    print("Requested :", CAM_WIDTH, "x", CAM_HEIGHT, "@", CAM_FPS, "FPS")
    print("Codec     :", CAMERA_FOURCC)
    print()
    print("Run this test for at least 2-3 minutes.")
    print("Q / ESC = exit")
    print()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1280, 720)

    total = 0
    failed = 0
    black = 0
    start = time.monotonic()
    last_report = start

    try:
        while True:
            ok, frame = cap.read()

            if not ok or frame is None:
                failed += 1
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                continue

            total += 1

            # Detect genuinely black/near-black frames.
            mean_value = float(frame.mean())
            if mean_value < 5:
                black += 1
                state = "BLACK FRAME"
                state_color = (0, 0, 255)
            else:
                state = "STREAM OK"
                state_color = (0, 255, 0)

            display = frame.copy()

            h, w = display.shape[:2]
            scale = min(1280 / w, 720 / h, 1.0)
            if scale < 1.0:
                display = cv2.resize(
                    display,
                    (int(w * scale), int(h * scale)),
                    interpolation=cv2.INTER_AREA
                )

            cv2.putText(
                display, state, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                state_color, 2, cv2.LINE_AA
            )

            cv2.putText(
                display,
                f"Frames: {total}  Read errors: {failed}  Black: {black}",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 255, 255), 2, cv2.LINE_AA
            )

            cv2.imshow(WINDOW, display)

            now = time.monotonic()
            if now - last_report >= 5:
                elapsed = now - start
                fps = total / elapsed if elapsed > 0 else 0
                print(
                    f"Frames={total} | read_errors={failed} | "
                    f"black={black} | avg_fps={fps:.1f}"
                )
                last_report = now

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print()
    print("FINAL:")
    print("Total frames :", total)
    print("Read errors  :", failed)
    print("Black frames :", black)

    if black or failed:
        print(
            "\nCamera stream is NOT stable. "
            "Check USB cable/port, camera bandwidth, driver and power."
        )
    else:
        print("\nCamera stream remained stable.")


if __name__ == "__main__":
    main()