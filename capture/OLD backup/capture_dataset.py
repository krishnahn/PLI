import sys
from pathlib import Path
import time
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import (
    CAMERA_INDEX, CAM_WIDTH, CAM_HEIGHT, CAM_FPS,
    LID_CENTER_X, LID_CENTER_Y, EXPECTED_LID_DIAMETER_PX,
    ROI_MARGIN_PX, CENTER_TOLERANCE_X, CENTER_TOLERANCE_Y,
    PHASH_DISTANCE_THRESHOLD, RAW_FRONT_DIR, RAW_BACK_DIR
)

WINDOW = "Plastic Lid - Smart Dataset Capture V3"
DETECTION_SIZE = 600
DETECTION_EVERY_N_FRAMES = 2
AUTO_COOLDOWN = 0.25


def dhash(img, size=16):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    return (gray[:, 1:] > gray[:, :-1]).flatten()


def hd(a, b):
    return 999 if a is None or b is None else int(np.count_nonzero(a != b))


def roi_box(frame):
    h, w = frame.shape[:2]
    half = int(EXPECTED_LID_DIAMETER_PX / 2 + ROI_MARGIN_PX)
    return (
        max(0, LID_CENTER_X - half),
        max(0, LID_CENTER_Y - half),
        min(w, LID_CENTER_X + half),
        min(h, LID_CENTER_Y + half),
    )


def detect(roi):
    h, w = roi.shape[:2]
    scale = min(1.0, DETECTION_SIZE / max(h, w))
    small = cv2.resize(roi, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA) if scale < 1 else roi
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(gray, 25, 80)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None

    target_r = EXPECTED_LID_DIAMETER_PX / 2
    cx0, cy0 = w / 2, h / 2
    best = None

    for c in contours:
        if len(c) < 30:
            continue
        area = cv2.contourArea(c)
        if area < 500:
            continue
        peri = cv2.arcLength(c, True)
        if peri <= 0:
            continue

        (cx, cy), r = cv2.minEnclosingCircle(c)
        cx, cy, r = cx / scale, cy / scale, r / scale
        ratio = r / max(target_r, 1)
        if ratio < 0.55 or ratio > 1.45:
            continue

        circularity = 4 * np.pi * area / (peri * peri)
        center_error = np.hypot(cx - cx0, cy - cy0)
        score = center_error * 2 + abs(r - target_r) * 0.8 + max(0, .60 - circularity) * 300

        if best is None or score < best["score"]:
            best = {"cx": cx, "cy": cy, "r": r, "circ": circularity, "score": score}
    return best


def centered(c, shape):
    if c is None:
        return False
    h, w = shape[:2]
    return (abs(c["cx"] - w/2) <= CENTER_TOLERANCE_X and
            abs(c["cy"] - h/2) <= CENTER_TOLERANCE_Y)


def save_unique(frame, folder, label, old_hash):
    new_hash = dhash(frame)
    if old_hash is not None and hd(new_hash, old_hash) <= PHASH_DISTANCE_THRESHOLD:
        return False, old_hash, "DUPLICATE"

    folder.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    ms = int((time.time() % 1) * 1000)
    path = folder / f"{label}_{stamp}_{ms:03d}.jpg"
    ok = cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 97])
    return (True, new_hash, str(path)) if ok else (False, old_hash, "WRITE_ERROR")


def open_camera():
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {CAMERA_INDEX}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def main():
    cap = open_camera()
    mode = "FRONT"
    auto = False
    hashes = {"FRONT": None, "BACK": None}
    saved = {"FRONT": 0, "BACK": 0}
    skipped = {"FRONT": 0, "BACK": 0}
    last = None
    ready = False
    frame_no = 0
    last_auto = 0

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1280, 720)

    print("F=FRONT  B=BACK  A=AUTO  S=SAVE  C=INFO  Q/ESC=EXIT")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            frame_no += 1

            if frame_no % DETECTION_EVERY_N_FRAMES == 0:
                x1, y1, x2, y2 = roi_box(frame)
                r = frame[y1:y2, x1:x2]
                last = detect(r) if r.size else None
                ready = centered(last, r.shape) if last is not None else False

            x1, y1, x2, y2 = roi_box(frame)
            display = frame.copy()
            cv2.rectangle(display, (x1,y1), (x2,y2), (255,180,0), 2)
            cv2.drawMarker(display, (LID_CENTER_X,LID_CENTER_Y),
                           (0,255,255), cv2.MARKER_CROSS, 34, 2)

            if last is not None:
                cx, cy = int(x1 + last["cx"]), int(y1 + last["cy"])
                cv2.circle(display, (cx,cy), int(last["r"]),
                           (0,255,0) if ready else (0,165,255), 3)
                status = "READY - CENTERED" if ready else "LID FOUND - MOVING"
                scol = (0,255,0) if ready else (0,165,255)
            else:
                status, scol = "WAITING - NO LID", (0,165,255)

            lines = [
                (f"MODE: {mode}", (0,255,255)),
                (f"AUTO: {'ON' if auto else 'OFF'}", (255,255,255)),
                (status, scol),
                (f"FRONT saved={saved['FRONT']} skipped={skipped['FRONT']}", (255,255,255)),
                (f"BACK  saved={saved['BACK']} skipped={skipped['BACK']}", (255,255,255)),
                ("F:Front B:Back A:Auto S:Save C:Info Q:Exit", (255,255,255)),
            ]
            for i, (txt, col) in enumerate(lines):
                cv2.putText(display, txt, (25, 35 + i*34),
                            cv2.FONT_HERSHEY_SIMPLEX, .65, col, 2, cv2.LINE_AA)

            now = time.monotonic()
            if auto and ready and now - last_auto >= AUTO_COOLDOWN:
                folder = RAW_FRONT_DIR if mode == "FRONT" else RAW_BACK_DIR
                good, nh, reason = save_unique(frame, folder, mode.lower(), hashes[mode])
                if good:
                    hashes[mode], saved[mode], last_auto = nh, saved[mode]+1, now
                    print(f"[SAVED] {mode} {reason}")
                elif reason == "DUPLICATE":
                    skipped[mode] += 1

            # Preview is shown every camera frame.
            cv2.imshow(WINDOW, display)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), 27):
                break
            if key == ord('f'):
                mode = "FRONT"
            elif key == ord('b'):
                mode = "BACK"
            elif key == ord('a'):
                auto = not auto
                print("AUTO:", "ON" if auto else "OFF")
            elif key == ord('s'):
                folder = RAW_FRONT_DIR if mode == "FRONT" else RAW_BACK_DIR
                good, nh, reason = save_unique(frame, folder, mode.lower(), hashes[mode])
                if good:
                    hashes[mode], saved[mode] = nh, saved[mode]+1
                    print(f"[SAVED] {mode}")
                else:
                    skipped[mode] += 1
                    print(f"[SKIPPED] {mode}: {reason}")
            elif key == ord('c'):
                print("Detection:", last, "READY:", ready)

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("FRONT saved:", saved["FRONT"])
    print("BACK saved :", saved["BACK"])


if __name__ == "__main__":
    main()