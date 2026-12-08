import json
from pathlib import Path

import cv2


def draw_roi(frame, roi, color=(255, 180, 0), thickness=2):
    if roi is None:
        return frame

    x, y, w, h = roi
    cv2.rectangle(
        frame,
        (x, y),
        (x + w, y + h),
        color,
        thickness,
    )
    return frame


def crop_box(frame, bbox, margin=0):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox

    x1 = max(0, int(x1 - margin))
    y1 = max(0, int(y1 - margin))
    x2 = min(w, int(x2 + margin))
    y2 = min(h, int(y2 + margin))

    if x2 <= x1 or y2 <= y1:
        return None

    return frame[y1:y2, x1:x2].copy()


def xywh_to_xyxy(roi):
    x, y, w, h = [int(v) for v in roi]
    return (x, y, x + w, y + h)


def xyxy_to_xywh(roi):
    x1, y1, x2, y2 = [int(v) for v in roi]
    return (x1, y1, x2 - x1, y2 - y1)


def save_roi(path, roi, frame_width, frame_height):
    x, y, w, h = [int(v) for v in roi]

    data = {
        "x": x,
        "y": y,
        "width": w,
        "height": h,
        "frame_width": int(frame_width),
        "frame_height": int(frame_height),
    }

    Path(path).write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )


def load_roi(path):
    path = Path(path)

    if not path.exists():
        return None

    try:
        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        return (
            int(data["x"]),
            int(data["y"]),
            int(data["width"]),
            int(data["height"]),
        )

    except Exception as exc:
        print(f"[ROI] Could not load {path}: {exc}")
        return None


def select_and_save_roi(
    frame,
    path,
    window_name="DRAW INSPECTION ROI",
    margin_px=30,
    display_width=1280,
    display_height=720,
):
    """
    OpenCV-version-independent manual ROI selector.

    The ROI is drawn on a scaled preview but converted back to the
    original camera resolution.

    Controls:
      mouse drag = draw rectangle
      ENTER / SPACE = accept
      C / ESC = cancel

    No cv2.selectROI() is used because OpenCV 4.11 installations can
    expose incompatible Python bindings for that function.
    """

    print()
    print("=" * 60)
    print("ROI SETUP")
    print("=" * 60)
    print("Drag a rectangle around the COMPLETE lid.")
    print("Leave a reasonable margin around the lid.")
    print("ENTER / SPACE = accept ROI")
    print("C / ESC = cancel")
    print("=" * 60)

    original_h, original_w = frame.shape[:2]

    scale = min(
        display_width / float(original_w),
        display_height / float(original_h),
    )

    preview_w = max(1, int(original_w * scale))
    preview_h = max(1, int(original_h * scale))

    base = cv2.resize(
        frame,
        (preview_w, preview_h),
        interpolation=cv2.INTER_AREA,
    )

    state = {
        "drawing": False,
        "start": None,
        "end": None,
        "finished": False,
        "cancelled": False,
    }

    def to_original(px, py):
        ox = int(round(px / scale))
        oy = int(round(py / scale))

        ox = max(0, min(original_w - 1, ox))
        oy = max(0, min(original_h - 1, oy))

        return ox, oy

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["drawing"] = True
            state["start"] = (x, y)
            state["end"] = (x, y)

        elif event == cv2.EVENT_MOUSEMOVE:
            if state["drawing"]:
                state["end"] = (x, y)

        elif event == cv2.EVENT_LBUTTONUP:
            if state["drawing"]:
                state["end"] = (x, y)
                state["drawing"] = False

    # Always use a real string window name. This avoids OpenCV
    # winname type errors even if a caller passes another object.
    roi_window = "ROI SETUP - DRAW WITH MOUSE"

    cv2.namedWindow(
        roi_window,
        cv2.WINDOW_NORMAL,
    )

    cv2.resizeWindow(
        roi_window,
        preview_w,
        preview_h,
    )

    cv2.setMouseCallback(
        roi_window,
        mouse_callback,
    )

    while True:
        display = base.copy()

        if (
            state["start"] is not None
            and state["end"] is not None
        ):
            x1, y1 = state["start"]
            x2, y2 = state["end"]

            left = min(x1, x2)
            top = min(y1, y2)
            right = max(x1, x2)
            bottom = max(y1, y2)

            cv2.rectangle(
                display,
                (left, top),
                (right, bottom),
                (255, 180, 0),
                3,
            )

            cv2.putText(
                display,
                "ENTER/SPACE = ACCEPT   C/ESC = CANCEL",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )

        else:
            cv2.putText(
                display,
                "DRAG TO DRAW ROI",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
            )

        cv2.imshow(
            roi_window,
            display,
        )

        key = cv2.waitKey(20) & 0xFF

        if key in (13, 32):  # ENTER / SPACE
            if (
                state["start"] is None
                or state["end"] is None
            ):
                print("[ROI] Draw a rectangle first.")
                continue

            x1, y1 = state["start"]
            x2, y2 = state["end"]

            left = min(x1, x2)
            top = min(y1, y2)
            right = max(x1, x2)
            bottom = max(y1, y2)

            if (
                right - left < 20
                or bottom - top < 20
            ):
                print("[ROI] ROI is too small. Draw again.")
                continue

            ox1, oy1 = to_original(left, top)
            ox2, oy2 = to_original(right, bottom)

            # Automatically add the requested margin in ORIGINAL pixels.
            m = max(0, int(margin_px))

            ox1 = max(0, ox1 - m)
            oy1 = max(0, oy1 - m)
            ox2 = min(original_w, ox2 + m)
            oy2 = min(original_h, oy2 + m)

            roi = (
                ox1,
                oy1,
                ox2 - ox1,
                oy2 - oy1,
            )

            save_roi(
                path,
                roi,
                original_w,
                original_h,
            )

            cv2.destroyWindow(roi_window)

            print(
                f"[ROI] Saved expanded ROI: "
                f"x={roi[0]}, y={roi[1]}, "
                f"width={roi[2]}, height={roi[3]}, "
                f"margin={m}px"
            )

            return roi

        if key in (ord("c"), ord("C"), 27):
            cv2.destroyWindow(roi_window)
            print("[ROI] Selection cancelled.")
            return None

    cv2.destroyWindow(roi_window)
    return None
