import sys
from pathlib import Path
import time
import queue
import threading

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from config import DISPLAY_WIDTH, DISPLAY_HEIGHT

from config import (
    CAMERA_INDEX,
    CAM_WIDTH,
    CAM_HEIGHT,
    CAM_FPS,
    CAMERA_FOURCC,
    ROI_CONFIG_PATH,
    ROI_DRAW_MARGIN_PX,
    TRIGGER_MIN_INSIDE_RATIO,
    TRIGGER_EDGE_CLEARANCE_PX,
    MIN_CONTOUR_AREA,
    EXPECTED_LID_DIAMETER_PX,
    DIAMETER_TOLERANCE,
    BRIGHT_PERCENTILE,
    MORPH_CLOSE_SIZE,
    MORPH_CLOSE_ITERATIONS,
    MORPH_OPEN_SIZE,
    MORPH_OPEN_ITERATIONS,
    MIN_ASPECT_RATIO,
    MAX_ASPECT_RATIO,
    MIN_LID_SCORE,
    RAW_FRONT_DIR,
    RAW_BACK_DIR,
    JPEG_QUALITY,
    DUPLICATE_HASH_DISTANCE,
)

from camera.camera_stream import CameraStream
from vision.lid_detector import detect_lid, is_triggered
from vision.roi import load_roi, select_and_save_roi, xywh_to_xyxy


class ImageWriter:
    def __init__(self):
        self.q = queue.Queue(maxsize=20)
        self.running = True
        self.thread = threading.Thread(
            target=self._worker,
            daemon=True,
        )
        self.thread.start()

    def _worker(self):
        while self.running or not self.q.empty():
            try:
                path, frame = self.q.get(timeout=0.1)
            except queue.Empty:
                continue

            try:
                ok = cv2.imwrite(
                    str(path),
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
                )
                if not ok:
                    print(f"[ERROR] Could not save {path}")
            finally:
                self.q.task_done()

    def save(self, path, frame):
        try:
            self.q.put_nowait((path, frame.copy()))
            return True
        except queue.Full:
            print("[ERROR] Save queue full.")
            return False

    def close(self):
        self.running = False
        self.q.join()
        self.thread.join(timeout=2)


def dhash(frame, size=16):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size + 1, size))
    diff = small[:, 1:] > small[:, :-1]

    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bit)

    return value


def hamming(a, b):
    return (a ^ b).bit_count()


def next_filename(directory, prefix):
    directory.mkdir(parents=True, exist_ok=True)

    number = 1

    while (
        directory / f"{prefix}_{number:05d}.jpg"
    ).exists():
        number += 1

    return directory / f"{prefix}_{number:05d}.jpg"


def main():
    RAW_FRONT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_BACK_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("STATIONARY DATASET CAPTURE - ROI TRIGGER")
    print("=" * 72)
    print(f"Project : {PROJECT_ROOT}")
    print(f"ROI file: {ROI_CONFIG_PATH}")
    print()
    print("F = FRONT")
    print("B = BACK")
    print("A = AUTO capture one image")
    print("S = manual capture")
    print("C = clear duplicate memory")
    print("R = redraw / replace fixed ROI")
    print("Q / ESC = exit")
    print()
    print("First run: draw ROI around the complete lid, then press ENTER.")
    print("Press R anytime to redraw and replace the fixed ROI.")
    print("Keep the lid stationary and place it inside the blue ROI.")
    print("=" * 72)

    cam = CameraStream(
        CAMERA_INDEX,
        CAM_WIDTH,
        CAM_HEIGHT,
        CAM_FPS,
        CAMERA_FOURCC,
    ).start()

    # --------------------------------------------------------
    # FIRST RUN: DRAW ROI
    # NEXT RUNS: LOAD THE SAME FIXED ROI
    # --------------------------------------------------------
    roi_xywh = load_roi(ROI_CONFIG_PATH)

    if roi_xywh is None:
        first_frame = cam.get_frame()

        if first_frame is None:
            cam.stop()
            raise RuntimeError("No camera frame available for ROI setup.")

        roi_xywh = select_and_save_roi(
            first_frame,
            ROI_CONFIG_PATH,
    ROI_DRAW_MARGIN_PX,
        )

        if roi_xywh is None:
            cam.stop()
            print("[ROI] Setup cancelled.")
            return

    detection_roi = xywh_to_xyxy(roi_xywh)

    print(f"[ROI] LOCKED: {detection_roi}")

    writer = ImageWriter()

    mode = "NONE"
    auto = False
    last_hash = None

    front_count = len(list(RAW_FRONT_DIR.glob("*.jpg")))
    back_count = len(list(RAW_BACK_DIR.glob("*.jpg")))

    try:
        while True:
            frame = cam.get_frame()

            if frame is None:
                continue

            display = frame.copy()

            detection = detect_lid(
                frame,
                detection_roi,
                MIN_CONTOUR_AREA,
                EXPECTED_LID_DIAMETER_PX,
                DIAMETER_TOLERANCE,
    BRIGHT_PERCENTILE,
    MORPH_CLOSE_SIZE,
    MORPH_CLOSE_ITERATIONS,
    MORPH_OPEN_SIZE,
    MORPH_OPEN_ITERATIONS,
    MIN_ASPECT_RATIO,
    MAX_ASPECT_RATIO,
    MIN_LID_SCORE,
            )

            triggered = is_triggered(
                detection,
                detection_roi,
                TRIGGER_MIN_INSIDE_RATIO,
    TRIGGER_EDGE_CLEARANCE_PX,
            )

            roi_color = (0, 255, 0) if triggered else (255, 180, 0)

            x1, y1, x2, y2 = detection_roi

            cv2.rectangle(
                display,
                (x1, y1),
                (x2, y2),
                roi_color,
                3,
            )

            if detection is None:
                status = "NO LID"
                status_color = (0, 0, 255)

            elif triggered:
                status = "ROI TRIGGER READY"
                status_color = (0, 255, 0)

            else:
                status = "LID FOUND - MOVE/PLACE INSIDE ROI"
                status_color = (0, 165, 255)

            cv2.putText(
                display,
                status,
                (40, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                status_color,
                2,
            )

            cv2.putText(
                display,
                f"MODE: {mode}" + (" | AUTO" if auto else ""),
                (40, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                display,
                f"FRONT: {front_count}  BACK: {back_count}",
                (40, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                display,
                "F=FRONT B=BACK A=AUTO S=SAVE C=CLEAR R=REDRAW Q=QUIT",
                (40, CAM_HEIGHT - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (255, 255, 255),
                2,
            )

            # AUTO captures one stationary sample.
            if auto and triggered and mode in ("FRONT", "BACK"):
                current_hash = dhash(frame)

                duplicate = (
                    last_hash is not None
                    and hamming(current_hash, last_hash)
                    <= DUPLICATE_HASH_DISTANCE
                )

                if not duplicate:
                    if mode == "FRONT":
                        path = next_filename(
                            RAW_FRONT_DIR,
                            "front",
                        )
                    else:
                        path = next_filename(
                            RAW_BACK_DIR,
                            "back",
                        )

                    if writer.save(path, frame):
                        last_hash = current_hash
                        auto = False

                        if mode == "FRONT":
                            front_count += 1
                        else:
                            back_count += 1

                        print(f"[SAVED] {mode}: {path}")

            preview = cv2.resize(
                display,
                (DISPLAY_WIDTH, DISPLAY_HEIGHT),
                interpolation=cv2.INTER_AREA,
            )

            cv2.imshow(
                "Plastic Lid - ROI Dataset Capture",
                preview,
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("r"), ord("R")):
                print("[ROI] Redraw requested.")
                current = cam.get_frame()

                if current is not None:
                    new_roi = select_and_save_roi(
                        current,
                        ROI_CONFIG_PATH,
    ROI_DRAW_MARGIN_PX,
                    )

                    if new_roi is not None:
                        roi_xywh = new_roi
                        detection_roi = xywh_to_xyxy(
                            roi_xywh
                        )
                        last_hash = None
                        auto = False
                        print(
                            f"[ROI] LOCKED: {detection_roi}"
                        )
                continue

            if key in (27, ord("q"), ord("Q")):
                break

            if key in (ord("f"), ord("F")):
                mode = "FRONT"
                auto = False
                print("[MODE] FRONT")

            elif key in (ord("b"), ord("B")):
                mode = "BACK"
                auto = False
                print("[MODE] BACK")

            elif key in (ord("a"), ord("A")):
                if mode not in ("FRONT", "BACK"):
                    print("[AUTO] Select FRONT or BACK first.")
                elif not triggered:
                    print("[AUTO] Lid is not inside the ROI.")
                else:
                    auto = True
                    print(f"[AUTO] Capturing one {mode} image...")

            elif key in (ord("c"), ord("C")):
                last_hash = None
                print("[HASH] Duplicate memory cleared.")

            elif key in (ord("s"), ord("S")):
                if mode not in ("FRONT", "BACK"):
                    print("[SAVE] Select FRONT or BACK first.")
                    continue

                current_hash = dhash(frame)

                duplicate = (
                    last_hash is not None
                    and hamming(current_hash, last_hash)
                    <= DUPLICATE_HASH_DISTANCE
                )

                if duplicate:
                    print("[SKIP] Duplicate image.")
                    continue

                if mode == "FRONT":
                    path = next_filename(
                        RAW_FRONT_DIR,
                        "front",
                    )
                    front_count += 1
                else:
                    path = next_filename(
                        RAW_BACK_DIR,
                        "back",
                    )
                    back_count += 1

                if writer.save(path, frame):
                    last_hash = current_hash
                    print(f"[SAVED] {mode}: {path}")

    finally:
        writer.close()
        cam.stop()
        cv2.destroyAllWindows()

        print()
        print("Capture finished.")
        print(f"FRONT: {front_count}")
        print(f"BACK : {back_count}")
        print(f"Frames: {cam.total_frames}")
        print(f"Read errors: {cam.read_errors}")
        print(f"Black frames: {cam.black_frames}")


if __name__ == "__main__":
    main()
