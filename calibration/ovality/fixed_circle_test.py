"""
FIXED INNER CIRCLE LIVE OVALITY TEST

IMPORTANT:
The inner circle is NOT detected dynamically.

A fixed reference circle is used.

BLUE   = existing ROI
GREEN  = FIXED PERFECT CIRCLE
YELLOW = actual detected inner boundary

Controls:

M = manually set fixed circle
R = reload saved fixed circle
Q / ESC = exit

No CSV.
No sample collection.
No dynamic Hough circle.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[2]
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT)
    )


# ============================================================
# CONFIG
# ============================================================

ROI_FILE = (
    PROJECT_ROOT /
    "roi_config.json"
)

FIXED_CIRCLE_FILE = (
    PROJECT_ROOT /
    "calibration" /
    "ovality" /
    "fixed_circle_config.json"
)

CAMERA_INDEX = 0

WIDTH = 1920
HEIGHT = 1080
FPS = 30

WINDOW = (
    "FIXED INNER CIRCLE - LIVE OVALITY"
)


# ============================================================
# FIXED CIRCLE SEARCH BAND
# ============================================================

# The yellow line is allowed to search only around
# the fixed perfect circle.

SEARCH_INNER_PX = 12
SEARCH_OUTER_PX = 12

# Smaller = less chance of jumping to another edge.
# Start with 12 px.


# ============================================================
# OVALITY DISPLAY LIMIT
# ============================================================

# This is ONLY a temporary visual test value.
#
# It does NOT represent final production tolerance.

OVALITY_TEST_TOLERANCE_PX = 8.0


# ============================================================
# GLOBAL FIXED CIRCLE
# ============================================================

fixed_circle = {
    "cx": None,
    "cy": None,
    "radius": None,
}


# ============================================================
# LOAD ROI
# ============================================================

def load_roi():

    if not ROI_FILE.exists():

        print(
            "[ERROR] roi_config.json not found."
        )

        return None


    try:

        data = json.loads(
            ROI_FILE.read_text(
                encoding="utf-8"
            )
        )

        roi = tuple(
            map(
                int,
                data["roi"]
            )
        )

        if len(roi) != 4:

            print(
                "[ERROR] ROI must contain 4 values."
            )

            return None


        print(
            f"[ROI] EXISTING ROI: {roi}"
        )

        return roi


    except Exception as e:

        print(
            f"[ERROR] ROI load failed: {e}"
        )

        return None


# ============================================================
# LOAD FIXED CIRCLE
# ============================================================

def load_fixed_circle():

    if not FIXED_CIRCLE_FILE.exists():

        print(
            "[FIXED CIRCLE] No saved circle found."
        )

        return False


    try:

        data = json.loads(
            FIXED_CIRCLE_FILE.read_text(
                encoding="utf-8"
            )
        )


        fixed_circle["cx"] = float(
            data["cx"]
        )

        fixed_circle["cy"] = float(
            data["cy"]
        )

        fixed_circle["radius"] = float(
            data["radius"]
        )


        print(
            "[FIXED CIRCLE] LOADED"
        )

        print(
            f"    Center : "
            f"({fixed_circle['cx']:.2f}, "
            f"{fixed_circle['cy']:.2f})"
        )

        print(
            f"    Radius : "
            f"{fixed_circle['radius']:.2f}px"
        )

        return True


    except Exception as e:

        print(
            f"[ERROR] Fixed circle load failed: {e}"
        )

        return False


# ============================================================
# SAVE FIXED CIRCLE
# ============================================================

def save_fixed_circle():

    data = {
        "cx": fixed_circle["cx"],
        "cy": fixed_circle["cy"],
        "radius": fixed_circle["radius"],
    }


    FIXED_CIRCLE_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )


    FIXED_CIRCLE_FILE.write_text(
        json.dumps(
            data,
            indent=4
        ),
        encoding="utf-8"
    )


    print(
        "[FIXED CIRCLE] SAVED"
    )


# ============================================================
# MANUAL CIRCLE CALIBRATION
# ============================================================

mouse_state = {
    "active": False,
    "center": None,
    "radius": 0,
}


def mouse_callback(
    event,
    x,
    y,
    flags,
    param
):

    if not mouse_state["active"]:
        return


    if event == cv2.EVENT_LBUTTONDOWN:

        mouse_state["center"] = (
            x,
            y
        )

        mouse_state["radius"] = 0


    elif (
        event == cv2.EVENT_MOUSEMOVE
        and
        mouse_state["center"] is not None
    ):

        cx, cy = mouse_state[
            "center"
        ]

        mouse_state["radius"] = int(
            np.hypot(
                x - cx,
                y - cy
            )
        )


    elif (
        event == cv2.EVENT_LBUTTONUP
        and
        mouse_state["center"] is not None
    ):

        cx, cy = mouse_state[
            "center"
        ]

        radius = int(
            np.hypot(
                x - cx,
                y - cy
            )
        )

        fixed_circle["cx"] = float(cx)
        fixed_circle["cy"] = float(cy)
        fixed_circle["radius"] = float(radius)

        mouse_state["active"] = False

        save_fixed_circle()


# ============================================================
# FIXED CIRCLE DRAWING
# ============================================================

def draw_fixed_circle(
    frame
):

    if fixed_circle["cx"] is None:
        return


    cx = int(
        round(
            fixed_circle["cx"]
        )
    )

    cy = int(
        round(
            fixed_circle["cy"]
        )
    )

    radius = int(
        round(
            fixed_circle["radius"]
        )
    )


    # --------------------------------------------------------
    # PERFECT CIRCLE
    # --------------------------------------------------------

    cv2.circle(
        frame,
        (cx, cy),
        radius,
        (0, 255, 0),
        3,
        cv2.LINE_AA
    )


    # --------------------------------------------------------
    # CENTER
    # --------------------------------------------------------

    cv2.drawMarker(
        frame,
        (cx, cy),
        (0, 0, 255),
        cv2.MARKER_CROSS,
        25,
        2
    )


    # --------------------------------------------------------
    # LABEL
    # --------------------------------------------------------

    cv2.putText(
        frame,
        "PERFECT CIRCLE",
        (
            cx - 120,
            cy - radius - 15
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2,
        cv2.LINE_AA
    )


# ============================================================
# FIXED CIRCLE INNER EDGE SEARCH
# ============================================================

def find_inner_edge(
    gray
):

    if fixed_circle["cx"] is None:

        return None


    cx = fixed_circle["cx"]
    cy = fixed_circle["cy"]
    radius = fixed_circle["radius"]


    # --------------------------------------------------------
    # GRADIENT
    # --------------------------------------------------------

    blur = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )


    gx = cv2.Sobel(
        blur,
        cv2.CV_32F,
        1,
        0,
        ksize=3
    )


    gy = cv2.Sobel(
        blur,
        cv2.CV_32F,
        0,
        1,
        ksize=3
    )


    gradient = cv2.magnitude(
        gx,
        gy
    )


    h, w = gray.shape


    # --------------------------------------------------------
    # ANGULAR SAMPLING
    # --------------------------------------------------------

    angles = np.linspace(
        0,
        2 * np.pi,
        720,
        endpoint=False
    )


    points = []

    radii_used = []


    # --------------------------------------------------------
    # VERY NARROW SEARCH AROUND FIXED CIRCLE
    # --------------------------------------------------------

    radii = np.arange(
        radius - SEARCH_INNER_PX,
        radius + SEARCH_OUTER_PX + 0.5,
        0.5
    )


    for angle in angles:

        ca = np.cos(angle)
        sa = np.sin(angle)


        best_score = -1.0
        best_radius = None


        for r in radii:

            px = int(
                round(
                    cx + r * ca
                )
            )

            py = int(
                round(
                    cy + r * sa
                )
            )


            if (
                px < 2
                or px >= w - 2
                or py < 2
                or py >= h - 2
            ):
                continue


            score = float(
                gradient[
                    py,
                    px
                ]
            )


            if score > best_score:

                best_score = score
                best_radius = r


        if best_radius is None:
            continue


        # Require a reasonable edge.
        if best_score < 8:
            continue


        px = (
            cx +
            best_radius *
            ca
        )

        py = (
            cy +
            best_radius *
            sa
        )


        points.append(
            [
                px,
                py
            ]
        )


        radii_used.append(
            best_radius
        )


    # --------------------------------------------------------
    # REQUIRE HIGH COVERAGE
    # --------------------------------------------------------

    coverage = (
        len(points)
        /
        len(angles)
    )


    if coverage < 0.90:

        return {
            "valid": False,
            "reason": "LOW CIRCLE COVERAGE",
            "coverage": coverage,
        }


    points = np.asarray(
        points,
        dtype=np.float32
    )


    radii_used = np.asarray(
        radii_used,
        dtype=np.float32
    )


    # --------------------------------------------------------
    # REMOVE RADIAL OUTLIERS
    # --------------------------------------------------------

    median_radius = float(
        np.median(
            radii_used
        )
    )


    deviation = np.abs(
        radii_used -
        median_radius
    )


    keep = (
        deviation <= 4.0
    )


    if np.sum(keep) < (
        len(angles) * 0.80
    ):

        return {
            "valid": False,
            "reason": "EDGE CONTINUITY FAILED",
            "coverage": coverage,
        }


    points = points[
        keep
    ]


    radii_used = radii_used[
        keep
    ]


    # --------------------------------------------------------
    # RADIAL DEVIATION FROM FIXED PERFECT CIRCLE
    # --------------------------------------------------------

    radial_deviation = (
        radii_used -
        radius
    )


    max_deviation = float(
        np.max(
            np.abs(
                radial_deviation
            )
        )
    )


    mean_deviation = float(
        np.mean(
            radial_deviation
        )
    )


    rms_deviation = float(
        np.sqrt(
            np.mean(
                radial_deviation ** 2
            )
        )
    )


    # --------------------------------------------------------
    # TRUE CONTOUR CIRCULARITY
    # --------------------------------------------------------

    contour = (
        np.round(
            points
        )
        .astype(
            np.int32
        )
        .reshape(
            -1,
            1,
            2
        )
    )


    area = abs(
        cv2.contourArea(
            contour
        )
    )


    perimeter = cv2.arcLength(
        contour,
        True
    )


    if perimeter <= 0:

        return {
            "valid": False,
            "reason": "INVALID PERIMETER",
            "coverage": coverage,
        }


    circularity = (
        4.0 *
        np.pi *
        area /
        (
            perimeter *
            perimeter
        )
    )


    # --------------------------------------------------------
    # FIT ELLIPSE ONLY FOR INFORMATION
    # --------------------------------------------------------

    ellipse = None
    ratio = None


    if len(contour) >= 5:

        try:

            ellipse = cv2.fitEllipse(
                contour
            )


            (
                _,
                _
            ), (
                axis1,
                axis2
            ), _ = ellipse


            major = max(
                axis1,
                axis2
            )

            minor = min(
                axis1,
                axis2
            )


            if minor > 0:

                ratio = (
                    major /
                    minor
                )


        except Exception:

            ellipse = None


    return {
        "valid": True,
        "points": points,
        "contour": contour,
        "coverage": coverage,
        "radii": radii_used,
        "radial_deviation": radial_deviation,
        "max_deviation": max_deviation,
        "mean_deviation": mean_deviation,
        "rms_deviation": rms_deviation,
        "circularity": circularity,
        "ellipse": ellipse,
        "ratio": ratio,
    }


# ============================================================
# DRAW YELLOW ACTUAL INNER OPENING
# ============================================================

def draw_actual_boundary(
    frame,
    result
):

    if not result:
        return


    if not result.get(
        "valid",
        False
    ):
        return


    contour = result[
        "contour"
    ]


    cv2.drawContours(
        frame,
        [
            contour
        ],
        -1,
        (0, 255, 255),
        2,
        cv2.LINE_AA
    )


# ============================================================
# DRAW RESULT
# ============================================================

def draw_result(
    frame,
    result
):

    if not result:

        return


    if not result.get(
        "valid",
        False
    ):

        cv2.putText(
            frame,
            result.get(
                "reason",
                "INVALID"
            ),
            (25, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 0, 255),
            3,
            cv2.LINE_AA
        )

        return


    max_dev = result[
        "max_deviation"
    ]

    rms = result[
        "rms_deviation"
    ]

    circularity = result[
        "circularity"
    ]

    coverage = result[
        "coverage"
    ]


    # --------------------------------------------------------
    # LIVE DECISION
    # --------------------------------------------------------

    if max_dev <= OVALITY_TEST_TOLERANCE_PX:

        status = (
            "PERFECT CIRCLE"
        )

        color = (
            0,
            255,
            0
        )

    else:

        status = (
            "NOT PERFECT CIRCLE"
        )

        color = (
            0,
            0,
            255
        )


    # --------------------------------------------------------
    # STATUS
    # --------------------------------------------------------

    cv2.putText(
        frame,
        status,
        (25, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        color,
        3,
        cv2.LINE_AA
    )


    # --------------------------------------------------------
    # DEVIATION
    # --------------------------------------------------------

    cv2.putText(
        frame,
        f"MAX DEVIATION: {max_dev:.2f}px",
        (25, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )


    cv2.putText(
        frame,
        f"RMS DEVIATION: {rms:.2f}px",
        (25, 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )


    cv2.putText(
        frame,
        f"CIRCULARITY: {circularity:.6f}",
        (25, 170),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )


    cv2.putText(
        frame,
        f"EDGE COVERAGE: {coverage * 100:.1f}%",
        (25, 205),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )


    cv2.putText(
        frame,
        f"TEST LIMIT: +/- {OVALITY_TEST_TOLERANCE_PX:.1f}px",
        (25, 240),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (180, 180, 180),
        2,
        cv2.LINE_AA
    )


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # ROI
    # --------------------------------------------------------

    roi = load_roi()

    if roi is None:
        return


    # --------------------------------------------------------
    # LOAD SAVED FIXED CIRCLE
    # --------------------------------------------------------

    load_fixed_circle()


    # --------------------------------------------------------
    # CAMERA
    # --------------------------------------------------------

    cap = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW
    )


    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        WIDTH
    )


    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        HEIGHT
    )


    cap.set(
        cv2.CAP_PROP_FPS,
        FPS
    )


    cap.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(
            *"MJPG"
        )
    )


    if not cap.isOpened():

        print(
            "[ERROR] Camera could not be opened."
        )

        return


    # --------------------------------------------------------
    # WINDOW
    # --------------------------------------------------------

    cv2.namedWindow(
        WINDOW,
        cv2.WINDOW_NORMAL
    )


    cv2.setMouseCallback(
        WINDOW,
        mouse_callback
    )


    print()
    print("=" * 70)
    print(
        "FIXED INNER CIRCLE - LIVE OVALITY TEST"
    )
    print("=" * 70)

    print()

    print(
        f"[ROI] LOCKED: {roi}"
    )

    print()

    print(
        "GREEN  = FIXED PERFECT CIRCLE"
    )

    print(
        "YELLOW = ACTUAL INNER OPENING"
    )

    print()

    print(
        "M = DRAW FIXED CIRCLE"
    )

    print(
        "R = RELOAD SAVED CIRCLE"
    )

    print(
        "Q / ESC = EXIT"
    )

    print()

    print(
        "NO Hough circle detection."
    )

    print(
        "NO dynamic circle movement."
    )

    print(
        "NO CSV collection."
    )

    print("=" * 70)
    print()


    # ========================================================
    # LIVE LOOP
    # ========================================================

    while True:

        ok, frame = cap.read()


        if not ok:
            continue


        display = frame.copy()


        # ----------------------------------------------------
        # ROI
        # ----------------------------------------------------

        x, y, w, h = roi


        cv2.rectangle(
            display,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            2
        )


        # ----------------------------------------------------
        # MANUAL CIRCLE DRAWING MODE
        # ----------------------------------------------------

        if mouse_state["active"]:

            if mouse_state["center"]:

                cx, cy = (
                    mouse_state["center"]
                )

                radius = (
                    mouse_state["radius"]
                )


                cv2.circle(
                    display,
                    (cx, cy),
                    radius,
                    (0, 255, 0),
                    3,
                    cv2.LINE_AA
                )


                cv2.putText(
                    display,
                    "SET PERFECT CIRCLE",
                    (25, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA
                )


                cv2.putText(
                    display,
                    "CLICK CENTER -> DRAG TO INNER EDGE",
                    (25, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )


        # ----------------------------------------------------
        # NORMAL MODE
        # ----------------------------------------------------

        else:

            # Fixed circle
            draw_fixed_circle(
                display
            )


            if (
                fixed_circle["cx"]
                is not None
            ):

                gray = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2GRAY
                )


                result = find_inner_edge(
                    gray
                )


                # Yellow actual boundary
                draw_actual_boundary(
                    display,
                    result
                )


                # Result
                draw_result(
                    display,
                    result
                )


            else:

                cv2.putText(
                    display,
                    "NO FIXED CIRCLE",
                    (25, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.90,
                    (0, 0, 255),
                    3,
                    cv2.LINE_AA
                )


                cv2.putText(
                    display,
                    "PRESS M TO SET PERFECT CIRCLE",
                    (25, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.70,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA
                )


        # ----------------------------------------------------
        # LEGEND
        # ----------------------------------------------------

        cv2.putText(
            display,
            "GREEN = FIXED PERFECT CIRCLE",
            (
                25,
                display.shape[0] - 55
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )


        cv2.putText(
            display,
            "YELLOW = ACTUAL INNER OPENING",
            (
                25,
                display.shape[0] - 20
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )


        # ----------------------------------------------------
        # SHOW
        # ----------------------------------------------------

        cv2.imshow(
            WINDOW,
            display
        )


        # ----------------------------------------------------
        # KEY
        # ----------------------------------------------------

        key = (
            cv2.waitKey(1)
            & 0xFF
        )


        # ----------------------------------------------------
        # MANUAL FIXED CIRCLE
        # ----------------------------------------------------

        if key == ord("m"):

            mouse_state[
                "active"
            ] = True

            mouse_state[
                "center"
            ] = None

            mouse_state[
                "radius"
            ] = 0


            print()
            print(
                "[FIXED CIRCLE] MANUAL MODE"
            )

            print(
                "Click the CENTER of the TRUE INNER OPENING."
            )

            print(
                "Drag to the TRUE INNER EDGE."
            )

            print(
                "Release mouse."
            )


        # ----------------------------------------------------
        # RELOAD
        # ----------------------------------------------------

        elif key == ord("r"):

            load_fixed_circle()


        # ----------------------------------------------------
        # EXIT
        # ----------------------------------------------------

        elif key in (
            ord("q"),
            27
        ):

            break


    # --------------------------------------------------------
    # CLEANUP
    # --------------------------------------------------------

    cap.release()

    cv2.destroyAllWindows()


# ============================================================
# START
# ============================================================

if __name__ == "__main__":

    main()