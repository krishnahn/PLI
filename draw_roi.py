"""Draw and save the inspection ROI for main_flip_detection_640x480.py.

Usage:
    python draw_roi.py

Drag a rectangle around the inspection area, then press ENTER or SPACE to save.
Press C to clear the selection, or ESC/Q to cancel without saving.
The saved roi_config.json is automatically read by the main inspection code.
"""

import json
from pathlib import Path
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent
ROI_CONFIG_PATH = PROJECT_ROOT / "roi_config.json"
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
WINDOW_NAME = "Draw Inspection ROI - drag mouse, ENTER to save"

state = {"drawing": False, "start": None, "end": None, "frame": None}


def mouse_callback(event, x, y, flags, userdata):
    if event == cv2.EVENT_LBUTTONDOWN:
        state["drawing"] = True
        state["start"] = (x, y)
        state["end"] = (x, y)
    elif event == cv2.EVENT_MOUSEMOVE and state["drawing"]:
        state["end"] = (x, y)
    elif event == cv2.EVENT_LBUTTONUP and state["drawing"]:
        state["end"] = (x, y)
        state["drawing"] = False


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("ERROR: Could not open camera. Check CAMERA_INDEX in draw_roi.py.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 60)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW_NAME, mouse_callback)
    print("Drag on the live camera image to select the ROI.")
    print("ENTER/SPACE = save | C = clear | ESC/Q = cancel")

    saved = False
    while True:
        ok, frame = cap.read()
        if not ok:
            print("ERROR: Could not read camera frame.")
            break

        # Ensure the drawing coordinates match the main code's 640x480 frame.
        if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
            frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

        display = frame.copy()
        if state["start"] is not None and state["end"] is not None:
            x1, y1 = state["start"]
            x2, y2 = state["end"]
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(display, "ROI PREVIEW", (max(5, min(x1, x2) + 5), max(22, min(y1, y2) + 22)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.putText(display, "Drag ROI | ENTER: Save | C: Clear | ESC: Cancel",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW_NAME, display)
        key = cv2.waitKey(1) & 0xFF

        if key in (13, 32):  # Enter or Space
            if state["start"] is None or state["end"] is None:
                print("Select a rectangle first.")
                continue
            x1, y1 = state["start"]
            x2, y2 = state["end"]
            x1, x2 = sorted((max(0, min(FRAME_WIDTH - 1, x1)), max(0, min(FRAME_WIDTH - 1, x2))))
            y1, y2 = sorted((max(0, min(FRAME_HEIGHT - 1, y1)), max(0, min(FRAME_HEIGHT - 1, y2))))
            if x2 - x1 < 5 or y2 - y1 < 5:
                print("ROI is too small. Drag a larger rectangle.")
                continue
            config = {"roi": [x1, y1, x2, y2], "frame_width": FRAME_WIDTH,
                      "frame_height": FRAME_HEIGHT}
            ROI_CONFIG_PATH.write_text(json.dumps(config, indent=4), encoding="utf-8")
            print(f"ROI saved: {(x1, y1, x2, y2)}")
            print(f"Saved to: {ROI_CONFIG_PATH}")
            print("Now run main_flip_detection_640x480.py; it will load this ROI automatically.")
            saved = True
            break
        elif key in (ord('c'), ord('C')):
            state["start"] = None
            state["end"] = None
            print("Selection cleared.")
        elif key in (27, ord('q'), ord('Q')):
            print("Cancelled; existing ROI config was not changed.")
            break

    cap.release()
    cv2.destroyAllWindows()
    return saved


if __name__ == "__main__":
    main()
