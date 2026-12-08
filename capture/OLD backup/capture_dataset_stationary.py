import sys
from pathlib import Path

# ============================================================
# IMPORTANT:
# Make the PROJECT ROOT importable even when this script is
# launched from:
#
# C:\...\plastic_lid_inspection\capture>
#
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import cv2
import time
import threading
import queue


from config import (
    CAMERA_INDEX,
    CAM_WIDTH,
    CAM_HEIGHT,
    CAM_FPS,
    CAMERA_FOURCC,

    RAW_FRONT_DIR,
    RAW_BACK_DIR,

    JPEG_QUALITY,
    CAPTURE_COOLDOWN_SEC,
    PHASH_DISTANCE_THRESHOLD,

    LID_CENTER_X,
    LID_CENTER_Y,
    EXPECTED_LID_DIAMETER_PX,
    CENTER_TOLERANCE_X,
    CENTER_TOLERANCE_Y,
    ROI_MARGIN_PX,
)

from camera.camera_stream import CameraStream


# ============================================================
# ASYNCHRONOUS IMAGE WRITER
# ============================================================

class ImageWriter:

    def __init__(self):
        self.q = queue.Queue(maxsize=20)
        self.running = True

        self.thread = threading.Thread(
            target=self._worker,
            daemon=True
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
                    [
                        cv2.IMWRITE_JPEG_QUALITY,
                        JPEG_QUALITY
                    ]
                )

                if not ok:
                    print(f"[ERROR] Failed to save: {path}")

            except Exception as e:
                print(f"[ERROR] Image save error: {e}")

            finally:
                self.q.task_done()

    def save(self, path, frame):

        try:
            self.q.put_nowait(
                (
                    path,
                    frame.copy()
                )
            )

            return True

        except queue.Full:

            print("[WARNING] Save queue full.")
            return False

    def close(self):

        self.running = False

        self.q.join()

        self.thread.join(timeout=2.0)


# ============================================================
# dHASH
# ============================================================

def dhash(frame, size=16):

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    small = cv2.resize(
        gray,
        (size + 1, size)
    )

    diff = small[:, 1:] > small[:, :-1]

    value = 0

    for bit in diff.flatten():

        value = (
            value << 1
        ) | int(bit)

    return value


def hamming(a, b):

    return (
        a ^ b
    ).bit_count()


# ============================================================
# LID DETECTION
# ============================================================

def detect_lid(frame):

    h, w = frame.shape[:2]

    x1 = max(
        0,
        LID_CENTER_X
        - EXPECTED_LID_DIAMETER_PX // 2
        - ROI_MARGIN_PX
    )

    y1 = max(
        0,
        LID_CENTER_Y
        - EXPECTED_LID_DIAMETER_PX // 2
        - ROI_MARGIN_PX
    )

    x2 = min(
        w,
        LID_CENTER_X
        + EXPECTED_LID_DIAMETER_PX // 2
        + ROI_MARGIN_PX
    )

    y2 = min(
        h,
        LID_CENTER_Y
        + EXPECTED_LID_DIAMETER_PX // 2
        + ROI_MARGIN_PX
    )

    roi = frame[y1:y2, x1:x2]

    if roi.size == 0:
        return None, (x1, y1, x2, y2)

    gray = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        gray,
        50,
        150
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    edges = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    best = None
    best_score = -1e9

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < 3000:
            continue

        (cx, cy), radius = cv2.minEnclosingCircle(
            contour
        )

        fx = cx + x1
        fy = cy + y1

        diameter = 2 * radius

        radius_score = max(
            0.0,
            1.0
            - abs(
                diameter
                - EXPECTED_LID_DIAMETER_PX
            )
            / max(
                EXPECTED_LID_DIAMETER_PX,
                1
            )
        )

        center_dx = abs(
            fx - LID_CENTER_X
        )

        center_dy = abs(
            fy - LID_CENTER_Y
        )

        center_score = max(
            0.0,
            1.0
            - (
                center_dx
                + center_dy
            )
            / EXPECTED_LID_DIAMETER_PX
        )

        perimeter = cv2.arcLength(
            contour,
            True
        )

        if perimeter <= 0:
            continue

        circularity = (
            4.0
            * 3.141592653589793
            * area
            / (perimeter * perimeter)
        )

        score = (
            radius_score * 3.0
            + center_score * 2.0
            + circularity
        )

        if score > best_score:

            best_score = score

            best = (
                int(fx),
                int(fy),
                int(radius)
            )

    return best, (x1, y1, x2, y2)


# ============================================================
# FILE NAME
# ============================================================

def next_filename(directory, prefix):

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    existing = list(
        directory.glob(
            f"{prefix}_*.jpg"
        )
    )

    number = len(existing) + 1

    while (
        directory
        / f"{prefix}_{number:05d}.jpg"
    ).exists():

        number += 1

    return (
        directory
        / f"{prefix}_{number:05d}.jpg"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    # Make absolutely sure dataset folders exist.
    RAW_FRONT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RAW_BACK_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print()
    print("=" * 72)
    print("PLASTIC LID - STATIONARY DATASET CAPTURE V3")
    print("=" * 72)
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Front folder : {RAW_FRONT_DIR}")
    print(f"Back folder  : {RAW_BACK_DIR}")
    print("=" * 72)

    cam = None
    writer = None

    try:

        cam = CameraStream(
            CAMERA_INDEX,
            CAM_WIDTH,
            CAM_HEIGHT,
            CAM_FPS,
            CAMERA_FOURCC
        ).start()

        writer = ImageWriter()

        mode = "NONE"
        auto_mode = False

        last_capture_time = 0.0
        last_hash = None

        saved_front = len(
            list(
                RAW_FRONT_DIR.glob("*.jpg")
            )
        )

        saved_back = len(
            list(
                RAW_BACK_DIR.glob("*.jpg")
            )
        )

        print()
        print("CONTROLS")
        print("F = FRONT")
        print("B = BACK")
        print("A = AUTO SAVE ONE IMAGE")
        print("S = MANUAL SAVE")
        print("C = CLEAR DUPLICATE MEMORY")
        print("Q / ESC = EXIT")
        print()
        print("Keep the lid STATIONARY and CENTERED.")
        print("Use different physical lids for different samples.")
        print()

        while True:

            frame = cam.get_frame()

            if frame is None:
                continue

            display = frame.copy()

            detection, roi_box = detect_lid(
                frame
            )

            x1, y1, x2, y2 = roi_box

            cv2.rectangle(
                display,
                (x1, y1),
                (x2, y2),
                (255, 180, 0),
                2
            )

            # Camera inspection center.
            cv2.drawMarker(
                display,
                (
                    LID_CENTER_X,
                    LID_CENTER_Y
                ),
                (255, 255, 255),
                cv2.MARKER_CROSS,
                35,
                2
            )

            centered = False

            if detection is not None:

                cx, cy, radius = detection

                centered = (
                    abs(
                        cx
                        - LID_CENTER_X
                    )
                    <= CENTER_TOLERANCE_X
                    and
                    abs(
                        cy
                        - LID_CENTER_Y
                    )
                    <= CENTER_TOLERANCE_Y
                )

                if centered:
                    circle_color = (
                        0,
                        255,
                        0
                    )

                    state = (
                        "CENTERED - READY"
                    )

                else:
                    circle_color = (
                        0,
                        165,
                        255
                    )

                    state = (
                        "LID FOUND - CENTER IT"
                    )

                cv2.circle(
                    display,
                    (cx, cy),
                    radius,
                    circle_color,
                    3
                )

                cv2.circle(
                    display,
                    (cx, cy),
                    5,
                    circle_color,
                    -1
                )

                cv2.putText(
                    display,
                    state,
                    (40, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    circle_color,
                    2
                )

            else:

                cv2.putText(
                    display,
                    "NO LID DETECTED",
                    (40, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 255),
                    2
                )

            mode_text = (
                f"MODE: {mode}"
            )

            if auto_mode:
                mode_text += (
                    " | AUTO WAITING"
                )

            cv2.putText(
                display,
                mode_text,
                (40, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display,
                (
                    f"FRONT: {saved_front}   "
                    f"BACK: {saved_back}"
                ),
                (40, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display,
                "F=FRONT B=BACK A=AUTO S=SAVE C=CLEAR Q=QUIT",
                (40, CAM_HEIGHT - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2
            )

            # =================================================
            # AUTO CAPTURE
            # ONE physical stationary lid = ONE save.
            # AUTO turns OFF after successful save.
            # =================================================

            if (
                auto_mode
                and centered
                and mode in (
                    "FRONT",
                    "BACK"
                )
            ):

                now = time.time()

                if (
                    now - last_capture_time
                    >= CAPTURE_COOLDOWN_SEC
                ):

                    current_hash = dhash(
                        frame
                    )

                    is_duplicate = (
                        last_hash is not None
                        and
                        hamming(
                            current_hash,
                            last_hash
                        )
                        <= PHASH_DISTANCE_THRESHOLD
                    )

                    if not is_duplicate:

                        if mode == "FRONT":

                            path = next_filename(
                                RAW_FRONT_DIR,
                                "front"
                            )

                        else:

                            path = next_filename(
                                RAW_BACK_DIR,
                                "back"
                            )

                        if writer.save(
                            path,
                            frame
                        ):

                            last_hash = (
                                current_hash
                            )

                            last_capture_time = (
                                now
                            )

                            if mode == "FRONT":
                                saved_front += 1
                            else:
                                saved_back += 1

                            print(
                                f"[SAVED] {mode}: {path}"
                            )

                            # IMPORTANT:
                            # Stop AUTO after one image.
                            auto_mode = False

            cv2.imshow(
                "Plastic Lid - Stationary Dataset Capture",
                display
            )

            key = (
                cv2.waitKey(1)
                & 0xFF
            )

            if key in (
                27,
                ord("q"),
                ord("Q")
            ):
                break

            elif key in (
                ord("f"),
                ord("F")
            ):

                mode = "FRONT"
                auto_mode = False

                print(
                    "[MODE] FRONT"
                )

            elif key in (
                ord("b"),
                ord("B")
            ):

                mode = "BACK"
                auto_mode = False

                print(
                    "[MODE] BACK"
                )

            elif key in (
                ord("a"),
                ord("A")
            ):

                if mode not in (
                    "FRONT",
                    "BACK"
                ):

                    print(
                        "[AUTO] Select FRONT or BACK first."
                    )

                else:

                    auto_mode = True

                    print(
                        f"[AUTO] Waiting for centered {mode} lid..."
                    )

            elif key in (
                ord("c"),
                ord("C")
            ):

                last_hash = None

                print(
                    "[DUPLICATE MEMORY] Cleared."
                )

            elif key in (
                ord("s"),
                ord("S")
            ):

                if mode not in (
                    "FRONT",
                    "BACK"
                ):

                    print(
                        "[SAVE] Select FRONT or BACK first."
                    )

                    continue

                current_hash = dhash(
                    frame
                )

                is_duplicate = (
                    last_hash is not None
                    and
                    hamming(
                        current_hash,
                        last_hash
                    )
                    <= PHASH_DISTANCE_THRESHOLD
                )

                if is_duplicate:

                    print(
                        "[SKIP] Duplicate image."
                    )

                    continue

                if mode == "FRONT":

                    path = next_filename(
                        RAW_FRONT_DIR,
                        "front"
                    )

                else:

                    path = next_filename(
                        RAW_BACK_DIR,
                        "back"
                    )

                if writer.save(
                    path,
                    frame
                ):

                    last_hash = (
                        current_hash
                    )

                    if mode == "FRONT":
                        saved_front += 1
                    else:
                        saved_back += 1

                    print(
                        f"[SAVED] {mode}: {path}"
                    )

    except KeyboardInterrupt:

        print(
            "\n[STOP] Keyboard interrupt."
        )

    finally:

        if writer is not None:
            writer.close()

        if cam is not None:
            cam.stop()

        cv2.destroyAllWindows()

        print()
        print("=" * 72)
        print("CAPTURE FINISHED")
        print("=" * 72)

        if cam is not None:
            print(
                f"Camera frames : {cam.total_frames}"
            )

            print(
                f"Read errors   : {cam.read_errors}"
            )

            print(
                f"Black frames  : {cam.black_frames}"
            )

        print("=" * 72)


if __name__ == "__main__":
    main()
