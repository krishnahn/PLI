"""
STABLE DATASET CAPTURE V4

Architecture:
Camera thread -> latest frame only -> display
                                  -> detection on small ROI
                                  -> optional save

The camera thread never waits for processing. This prevents processing
from blocking the USB camera capture loop.

Also requests MJPG at 1920x1080 to reduce USB bandwidth.
"""

import sys
from pathlib import Path
import threading
import time
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import (
    CAMERA_INDEX, CAM_WIDTH, CAM_HEIGHT, CAM_FPS, CAMERA_FOURCC,
    LID_CENTER_X, LID_CENTER_Y, EXPECTED_LID_DIAMETER_PX,
    ROI_MARGIN_PX, CENTER_TOLERANCE_X, CENTER_TOLERANCE_Y,
    PHASH_DISTANCE_THRESHOLD, RAW_FRONT_DIR, RAW_BACK_DIR
)

WINDOW = "Plastic Lid - Stable Dataset Capture V4"
DETECT_EVERY = 3
DETECT_SIZE = 500
AUTO_COOLDOWN = 0.35


class CameraStream:
    def __init__(self):
        self.cap = None
        self.frame = None
        self.lock = threading.Lock()
        self.running = False
        self.thread = None
        self.read_errors = 0
        self.black_frames = 0

    def open(self):
        self.cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

        if not self.cap.isOpened():
            self.cap.release()
            self.cap = cv2.VideoCapture(CAMERA_INDEX)

        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera index {CAMERA_INDEX}")

        # Critical for USB cameras at high resolution.
        fourcc = cv2.VideoWriter_fourcc(*CAMERA_FOURCC)
        self.cap.set(cv2.CAP_PROP_FOURCC, fourcc)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.running = True
        self.thread = threading.Thread(
            target=self._reader,
            daemon=True
        )
        self.thread.start()

    def _reader(self):
        while self.running:
            ok, frame = self.cap.read()

            if not ok or frame is None:
                self.read_errors += 1
                time.sleep(0.002)
                continue

            if float(frame.mean()) < 5:
                self.black_frames += 1

            with self.lock:
                self.frame = frame

    def get(self):
        with self.lock:
            if self.frame is None:
                return None
            return self.frame.copy()

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()


def dhash(img, size=16):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    return (gray[:, 1:] > gray[:, :-1]).flatten()


def hamming(a, b):
    return 999 if a is None or b is None else int(np.count_nonzero(a != b))


def roi_box(frame):
    h, w = frame.shape[:2]
    half = int(EXPECTED_LID_DIAMETER_PX / 2 + ROI_MARGIN_PX)
    return (
        max(0, LID_CENTER_X-half),
        max(0, LID_CENTER_Y-half),
        min(w, LID_CENTER_X+half),
        min(h, LID_CENTER_Y+half)
    )


def detect(roi):
    h, w = roi.shape[:2]
    scale = min(1.0, DETECT_SIZE / max(h, w))
    small = cv2.resize(
        roi, None, fx=scale, fy=scale,
        interpolation=cv2.INTER_AREA
    )

    gray = cv2.GaussianBlur(
        cv2.cvtColor(small, cv2.COLOR_BGR2GRAY),
        (5,5), 0
    )
    edges = cv2.Canny(gray, 25, 80)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(
        edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )

    if not contours:
        return None

    target = EXPECTED_LID_DIAMETER_PX / 2
    cx0, cy0 = w/2, h/2
    best = None

    for c in contours:
        if len(c) < 30:
            continue
        area = cv2.contourArea(c)
        if area < 300:
            continue
        peri = cv2.arcLength(c, True)
        if peri <= 0:
            continue

        (cx, cy), r = cv2.minEnclosingCircle(c)
        cx, cy, r = cx/scale, cy/scale, r/scale

        ratio = r/max(target, 1)
        if ratio < .55 or ratio > 1.45:
            continue

        circ = 4*np.pi*area/(peri*peri)
        center_err = np.hypot(cx-cx0, cy-cy0)
        score = center_err*2 + abs(r-target)*.8 + max(0,.60-circ)*300

        if best is None or score < best["score"]:
            best = {"cx":cx, "cy":cy, "r":r, "circ":circ, "score":score}

    return best


def is_centered(c, shape):
    if c is None:
        return False
    h, w = shape[:2]
    return (
        abs(c["cx"]-w/2) <= CENTER_TOLERANCE_X and
        abs(c["cy"]-h/2) <= CENTER_TOLERANCE_Y
    )


def save_unique(frame, folder, label, old_hash):
    h = dhash(frame)
    if old_hash is not None and hamming(h, old_hash) <= PHASH_DISTANCE_THRESHOLD:
        return False, old_hash, "DUPLICATE"

    folder.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    ms = int((time.time()%1)*1000)
    path = folder / f"{label}_{stamp}_{ms:03d}.jpg"

    ok = cv2.imwrite(
        str(path), frame,
        [cv2.IMWRITE_JPEG_QUALITY, 97]
    )

    return (True, h, str(path)) if ok else (False, old_hash, "WRITE_ERROR")


def main():
    RAW_FRONT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_BACK_DIR.mkdir(parents=True, exist_ok=True)

    cam = CameraStream()
    cam.open()

    mode = "FRONT"
    auto = False
    hashes = {"FRONT":None, "BACK":None}
    saved = {"FRONT":0, "BACK":0}
    skipped = {"FRONT":0, "BACK":0}

    candidate = None
    ready = False
    frame_no = 0
    last_save = 0

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1280, 720)

    print("="*70)
    print(" STABLE DATASET CAPTURE V4")
    print("="*70)
    print("Camera stream runs in a dedicated thread.")
    print("MJPG:", CAMERA_FOURCC, "|", CAM_WIDTH, "x", CAM_HEIGHT, "@", CAM_FPS)
    print("F=FRONT  B=BACK  A=AUTO  S=SAVE  C=INFO  Q/ESC=EXIT")

    try:
        while True:
            frame = cam.get()
            if frame is None:
                key = cv2.waitKey(1)&0xFF
                if key in (ord('q'),27):
                    break
                continue

            frame_no += 1

            if frame_no % DETECT_EVERY == 0:
                x1,y1,x2,y2 = roi_box(frame)
                roi = frame[y1:y2,x1:x2]
                candidate = detect(roi) if roi.size else None
                ready = is_centered(candidate, roi.shape) if candidate else False

            x1,y1,x2,y2 = roi_box(frame)
            display = frame.copy()

            cv2.rectangle(display,(x1,y1),(x2,y2),(255,180,0),2)
            cv2.drawMarker(
                display,(LID_CENTER_X,LID_CENTER_Y),
                (0,255,255),cv2.MARKER_CROSS,34,2
            )

            if candidate:
                cx = int(x1+candidate["cx"])
                cy = int(y1+candidate["cy"])
                cv2.circle(
                    display,(cx,cy),int(candidate["r"]),
                    (0,255,0) if ready else (0,165,255),3
                )
                status = "READY - CENTERED" if ready else "LID FOUND"
                scol = (0,255,0) if ready else (0,165,255)
            else:
                status = "WAITING - NO LID"
                scol = (0,165,255)

            texts = [
                (f"MODE: {mode}",(0,255,255)),
                (f"AUTO: {'ON' if auto else 'OFF'}",(255,255,255)),
                (status,scol),
                (f"FRONT saved={saved['FRONT']} skipped={skipped['FRONT']}",(255,255,255)),
                (f"BACK  saved={saved['BACK']} skipped={skipped['BACK']}",(255,255,255)),
                (f"Read errors={cam.read_errors}  Black frames={cam.black_frames}",(255,255,255)),
                ("F Front | B Back | A Auto | S Save | C Info | Q Exit",(255,255,255))
            ]

            for i,(txt,col) in enumerate(texts):
                cv2.putText(
                    display,txt,(20,35+i*32),
                    cv2.FONT_HERSHEY_SIMPLEX,.60,col,2,cv2.LINE_AA
                )

            now=time.monotonic()

            if auto and ready and now-last_save >= AUTO_COOLDOWN:
                folder = RAW_FRONT_DIR if mode=="FRONT" else RAW_BACK_DIR
                good,nh,reason=save_unique(
                    frame,folder,mode.lower(),hashes[mode]
                )
                if good:
                    hashes[mode]=nh
                    saved[mode]+=1
                    last_save=now
                    print("[SAVED]",mode)
                elif reason=="DUPLICATE":
                    skipped[mode]+=1

            cv2.imshow(WINDOW,display)
            key=cv2.waitKey(1)&0xFF

            if key in (ord('q'),27):
                break
            elif key==ord('f'):
                mode="FRONT"
            elif key==ord('b'):
                mode="BACK"
            elif key==ord('a'):
                auto=not auto
                print("AUTO:",auto)
            elif key==ord('s'):
                folder=RAW_FRONT_DIR if mode=="FRONT" else RAW_BACK_DIR
                good,nh,reason=save_unique(
                    frame,folder,mode.lower(),hashes[mode]
                )
                if good:
                    hashes[mode]=nh
                    saved[mode]+=1
                    print("[MANUAL SAVED]",mode)
                else:
                    skipped[mode]+=1
                    print("[SKIPPED]",reason)
            elif key==ord('c'):
                print("Candidate:",candidate,"Ready:",ready)

    finally:
        cam.stop()
        cv2.destroyAllWindows()

    print("Finished.")
    print("FRONT:",saved["FRONT"],"saved,",skipped["FRONT"],"skipped")
    print("BACK :",saved["BACK"],"saved,",skipped["BACK"],"skipped")


if __name__=="__main__":
    main()