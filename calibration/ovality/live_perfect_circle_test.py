import cv2
import json
import time
import sys
from pathlib import Path
from collections import deque

import numpy as np


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[2]
)

sys.path.insert(
    0,
    str(PROJECT_ROOT)
)


# ============================================================
# IMPORT
# ============================================================

from inspection.ovality import (
    inspect_ovality,
    draw_ovality_overlay
)


# ============================================================
# ROI
# ============================================================

ROI_FILE = (
    PROJECT_ROOT /
    "roi_config.json"
)

FIXED_ROI = (
    500,
    20,
    1510,
    1065
)


# ============================================================
# CAMERA
# ============================================================

CAMERA_INDEX = 0

CAM_WIDTH = 1920
CAM_HEIGHT = 1080
CAM_FPS = 30


# ============================================================
# PROFILE COMPARISON TOLERANCES
# ============================================================
#
# IMPORTANT:
# These are PIXEL deviations from the GOOD outer profile.
#
# They are intentionally separated:
#
# RMS  = average deformation
# P95  = widespread deformation
# MAX  = local severe deformation
#
# Final production tolerance should be calibrated using
# actual GOOD + DEFECT samples.
# ============================================================

PROFILE_RMS_TOLERANCE = 5.0

PROFILE_P95_TOLERANCE = 9.0

PROFILE_MAX_TOLERANCE = 18.0


# ============================================================
# MINIMUM GOOD PROFILE QUALITY
# ============================================================

MIN_GOOD_PROFILE_EDGE = 18.0

MIN_GOOD_PROFILE_COVERAGE = 0.48


# ============================================================
# TEMPORAL FILTER
# ============================================================

HISTORY_SIZE = 5


# ============================================================
# ROTATION SEARCH
# ============================================================
#
# A lid may be rotated on the conveyor.
#
# We therefore compare the current 360-point profile against
# circularly shifted versions of the GOOD profile.
#
# Search every 2 degrees.
# ============================================================

ROTATION_STEP = 2


# ============================================================
# DISPLAY
# ============================================================

DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720


# ============================================================
# SAVE ROI
# ============================================================

def save_roi():

    try:

        with open(
            ROI_FILE,
            "w"
        ) as f:

            json.dump(
                {
                    "roi": list(
                        FIXED_ROI
                    )
                },
                f,
                indent=4
            )

        print(
            f"ROI saved: {ROI_FILE}"
        )

    except Exception as e:

        print(
            f"ROI save failed: {e}"
        )


# ============================================================
# DRAW ROI
# ============================================================

def draw_fixed_roi(
    frame,
    roi
):

    x1, y1, x2, y2 = roi

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (255, 0, 0),
        2
    )

    return frame


# ============================================================
# MEDIAN
# ============================================================

def median_value(
    history
):

    if not history:
        return None

    return float(
        np.median(
            np.asarray(
                history,
                dtype=np.float32
            )
        )
    )


# ============================================================
# NORMALIZE PROFILE
# ============================================================
#
# We remove the average radius difference first.
#
# This prevents simple size/center-scale variation from being
# treated as ovality.
#
# Shape deformation remains.
# ============================================================

def normalize_profile(
    radii
):

    radii = np.asarray(
        radii,
        dtype=np.float32
    )

    if len(radii) == 0:
        return None

    return (
        radii -
        np.mean(radii)
    )


# ============================================================
# CIRCULAR SHIFT
# ============================================================

def circular_shift(
    profile,
    shift
):

    return np.roll(
        profile,
        shift
    )


# ============================================================
# COMPARE PROFILES
# ============================================================

def compare_profiles(
    good_radii,
    current_radii
):

    if good_radii is None:
        return None

    if current_radii is None:
        return None

    good = np.asarray(
        good_radii,
        dtype=np.float32
    )

    current = np.asarray(
        current_radii,
        dtype=np.float32
    )

    if len(good) != len(current):
        return None

    if len(good) < 100:
        return None

    # ========================================================
    # REMOVE GLOBAL RADIUS OFFSET
    # ========================================================

    good_shape = normalize_profile(
        good
    )

    current_shape = normalize_profile(
        current
    )

    if (
        good_shape is None
        or
        current_shape is None
    ):
        return None

    # ========================================================
    # FIND BEST ROTATIONAL ALIGNMENT
    # ========================================================

    best_rms = float(
        "inf"
    )

    best_p95 = float(
        "inf"
    )

    best_max = float(
        "inf"
    )

    best_shift = 0

    best_errors = None

    # 360 points.
    # Every 2 degrees = 180 comparisons.
    for shift in range(
        0,
        len(good),
        ROTATION_STEP
    ):

        shifted = circular_shift(
            good_shape,
            shift
        )

        errors = np.abs(
            current_shape -
            shifted
        )

        rms = float(
            np.sqrt(
                np.mean(
                    errors *
                    errors
                )
            )
        )

        p95 = float(
            np.percentile(
                errors,
                95
            )
        )

        max_error = float(
            np.max(
                errors
            )
        )

        # Primary alignment criterion:
        # RMS shape difference.
        if rms < best_rms:

            best_rms = rms

            best_p95 = p95

            best_max = max_error

            best_shift = shift

            best_errors = errors.copy()

    if best_errors is None:
        return None

    return {

        "rms": best_rms,

        "p95": best_p95,

        "max": best_max,

        "shift": best_shift,

        "errors": best_errors
    }


# ============================================================
# DECISION
# ============================================================

def profile_decision(
    comparison
):

    if comparison is None:

        return False

    rms_ok = (
        comparison["rms"]
        <=
        PROFILE_RMS_TOLERANCE
    )

    p95_ok = (
        comparison["p95"]
        <=
        PROFILE_P95_TOLERANCE
    )

    max_ok = (
        comparison["max"]
        <=
        PROFILE_MAX_TOLERANCE
    )

    # Require all three.
    return (
        rms_ok
        and
        p95_ok
        and
        max_ok
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print(
        "=========================================================="
    )
    print(
        "       PLASTIC LID - GOOD PROFILE OVALITY TEST"
    )
    print(
        "=========================================================="
    )

    print()

    print(
        "METHOD:"
    )

    print(
        "GOOD OUTER PROFILE vs LIVE OUTER PROFILE"
    )

    print(
        "NO GOOD-RATIO DECISION"
    )

    print()

    print(
        f"ROI: {FIXED_ROI}"
    )

    print(
        f"RMS tolerance : {PROFILE_RMS_TOLERANCE:.1f} px"
    )

    print(
        f"P95 tolerance : {PROFILE_P95_TOLERANCE:.1f} px"
    )

    print(
        f"MAX tolerance : {PROFILE_MAX_TOLERANCE:.1f} px"
    )

    print()

    print(
        "Controls:"
    )

    print(
        "G = Capture current lid as GOOD reference"
    )

    print(
        "R = Clear GOOD reference"
    )

    print(
        "Q / ESC = Exit"
    )

    print()

    # ========================================================
    # ROI
    # ========================================================

    save_roi()

    roi = FIXED_ROI

    # ========================================================
    # CAMERA
    # ========================================================

    cap = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW
    )

    if not cap.isOpened():

        print(
            "ERROR: Cannot open camera."
        )

        return

    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        CAM_WIDTH
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        CAM_HEIGHT
    )

    cap.set(
        cv2.CAP_PROP_FPS,
        CAM_FPS
    )

    cap.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(
            *"MJPG"
        )
    )

    print(
        "Camera opened."
    )

    print()

    # ========================================================
    # GOOD REFERENCE
    # ========================================================

    good_profile = None

    good_center = None

    good_quality = None

    # ========================================================
    # HISTORY
    # ========================================================

    rms_history = deque(
        maxlen=HISTORY_SIZE
    )

    p95_history = deque(
        maxlen=HISTORY_SIZE
    )

    max_history = deque(
        maxlen=HISTORY_SIZE
    )

    # ========================================================
    # FPS
    # ========================================================

    frame_count = 0

    fps_start = time.time()

    fps = 0.0

    # ========================================================
    # MAIN LOOP
    # ========================================================

    while True:

        ret, frame = cap.read()

        if not ret:
            continue

        frame_count += 1

        # ====================================================
        # INSPECT
        # ====================================================

        result = inspect_ovality(
            frame,
            roi
        )

        # ====================================================
        # DISPLAY
        # ====================================================

        display = frame.copy()

        draw_fixed_roi(
            display,
            roi
        )

        # ====================================================
        # PART DETECTED
        # ====================================================

        if result is not None:

            # ------------------------------------------------
            # Draw actual detected outer ellipse.
            # ------------------------------------------------

            draw_ovality_overlay(
                display,
                result
            )

            current_profile = (
                result["radii"]
            )

            current_edge = (
                result["mean_edge"]
            )

            current_coverage = (
                result["edge_coverage"]
            )

            # =================================================
            # NO GOOD REFERENCE
            # =================================================

            if good_profile is None:

                cv2.putText(
                    display,
                    "GOOD PART DETECTED - PRESS G",
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.72,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                cv2.putText(
                    display,
                    (
                        f"EDGE: "
                        f"{current_edge:.1f}"
                    ),
                    (20, 88),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.60,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                cv2.putText(
                    display,
                    (
                        f"COVERAGE: "
                        f"{current_coverage * 100:.1f}%"
                    ),
                    (20, 122),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.60,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                cv2.putText(
                    display,
                    "PROFILE REFERENCE: NOT SET",
                    (20, 156),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.60,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

            # =================================================
            # GOOD REFERENCE EXISTS
            # =================================================

            else:

                comparison = compare_profiles(
                    good_profile,
                    current_profile
                )

                if comparison is None:

                    status = (
                        "PROFILE ERROR"
                    )

                    status_color = (
                        0,
                        0,
                        255
                    )

                else:

                    # Add to history.
                    rms_history.append(
                        comparison["rms"]
                    )

                    p95_history.append(
                        comparison["p95"]
                    )

                    max_history.append(
                        comparison["max"]
                    )

                    stable_rms = median_value(
                        rms_history
                    )

                    stable_p95 = median_value(
                        p95_history
                    )

                    stable_max = median_value(
                        max_history
                    )

                    stable_comparison = {

                        "rms":
                            stable_rms,

                        "p95":
                            stable_p95,

                        "max":
                            stable_max
                    }

                    is_good = (
                        profile_decision(
                            stable_comparison
                        )
                    )

                    if is_good:

                        status = (
                            "GOOD CIRCLE"
                        )

                        status_color = (
                            0,
                            255,
                            0
                        )

                    else:

                        status = (
                            "OVAL - DEFECT"
                        )

                        status_color = (
                            0,
                            0,
                            255
                        )

                # =================================================
                # STATUS
                # =================================================

                cv2.putText(
                    display,
                    status,
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.82,
                    status_color,
                    2,
                    cv2.LINE_AA
                )

                # =================================================
                # METRICS
                # =================================================

                if comparison is not None:

                    cv2.putText(
                        display,
                        (
                            f"RMS DEV: "
                            f"{stable_rms:.2f} px"
                        ),
                        (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.62,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA
                    )

                    cv2.putText(
                        display,
                        (
                            f"P95 DEV: "
                            f"{stable_p95:.2f} px"
                        ),
                        (20, 125),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.62,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA
                    )

                    cv2.putText(
                        display,
                        (
                            f"MAX DEV: "
                            f"{stable_max:.2f} px"
                        ),
                        (20, 160),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.62,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA
                    )

                    cv2.putText(
                        display,
                        (
                            f"RMS TOL: "
                            f"{PROFILE_RMS_TOLERANCE:.1f}"
                        ),
                        (20, 195),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA
                    )

                    cv2.putText(
                        display,
                        (
                            f"P95 TOL: "
                            f"{PROFILE_P95_TOLERANCE:.1f}"
                        ),
                        (20, 228),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA
                    )

                    cv2.putText(
                        display,
                        (
                            f"MAX TOL: "
                            f"{PROFILE_MAX_TOLERANCE:.1f}"
                        ),
                        (20, 261),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA
                    )

                    # Rotation alignment
                    angle = (
                        comparison["shift"] *
                        360.0 /
                        len(current_profile)
                    )

                    cv2.putText(
                        display,
                        (
                            f"ALIGNMENT: "
                            f"{angle:.1f} deg"
                        ),
                        (20, 294),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA
                    )

        # ====================================================
        # NO PART
        # ====================================================

        else:

            rms_history.clear()
            p95_history.clear()
            max_history.clear()

            cv2.putText(
                display,
                "NO PART",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (0, 0, 255),
                2,
                cv2.LINE_AA
            )

            cv2.putText(
                display,
                "OUTER PROFILE NOT DETECTED",
                (20, 88),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

        # ====================================================
        # FPS
        # ====================================================

        elapsed = (
            time.time() -
            fps_start
        )

        if elapsed >= 1.0:

            fps = (
                frame_count /
                elapsed
            )

            frame_count = 0

            fps_start = time.time()

        cv2.putText(
            display,
            f"FPS: {fps:.1f}",
            (20, 330),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        # ====================================================
        # DISPLAY
        # ====================================================

        display = cv2.resize(
            display,
            (
                DISPLAY_WIDTH,
                DISPLAY_HEIGHT
            ),
            interpolation=cv2.INTER_AREA
        )

        cv2.imshow(
            "Plastic Lid - GOOD Profile Ovality Test",
            display
        )

        # ====================================================
        # KEY
        # ====================================================

        key = (
            cv2.waitKey(1)
            &
            0xFF
        )

        # ====================================================
        # G = CAPTURE GOOD PROFILE
        # ====================================================

        if key in (
            ord("g"),
            ord("G")
        ):

            if result is None:

                print()
                print(
                    "Cannot capture GOOD profile."
                )

                print(
                    "No valid lid detected."
                )

            else:

                profile = np.asarray(
                    result["radii"],
                    dtype=np.float32
                )

                edge = float(
                    result["mean_edge"]
                )

                coverage = float(
                    result["edge_coverage"]
                )

                if (
                    edge <
                    MIN_GOOD_PROFILE_EDGE
                ):

                    print(
                        "GOOD profile rejected:"
                    )

                    print(
                        "Edge strength too low."
                    )

                    continue

                if (
                    coverage <
                    MIN_GOOD_PROFILE_COVERAGE
                ):

                    print(
                        "GOOD profile rejected:"
                    )

                    print(
                        "Edge coverage too low."
                    )

                    continue

                # ------------------------------------------------
                # Store COMPLETE 360-point profile.
                # ------------------------------------------------

                good_profile = profile.copy()

                good_center = (
                    result["center"]
                )

                good_quality = {

                    "edge":
                        edge,

                    "coverage":
                        coverage
                }

                # Clear old comparison history.
                rms_history.clear()
                p95_history.clear()
                max_history.clear()

                print()
                print(
                    "================================================"
                )

                print(
                    "GOOD OUTER PROFILE CAPTURED"
                )

                print(
                    f"Points: "
                    f"{len(good_profile)}"
                )

                print(
                    f"Mean edge: "
                    f"{edge:.2f}"
                )

                print(
                    f"Coverage: "
                    f"{coverage * 100:.2f}%"
                )

                print(
                    "This profile is now the GOOD reference."
                )

                print(
                    "================================================"
                )

                print()

        # ====================================================
        # R = CLEAR GOOD PROFILE
        # ====================================================

        elif key in (
            ord("r"),
            ord("R")
        ):

            good_profile = None

            good_center = None

            good_quality = None

            rms_history.clear()
            p95_history.clear()
            max_history.clear()

            print()
            print(
                "GOOD profile cleared."
            )
            print()

        # ====================================================
        # Q / ESC
        # ====================================================

        elif key in (
            ord("q"),
            ord("Q"),
            27
        ):

            break

    # ========================================================
    # CLEANUP
    # ========================================================

    cap.release()

    cv2.destroyAllWindows()

    print()
    print(
        "Camera released."
    )

    print(
        "Program closed."
    )


# ============================================================
# ENTRY
# ============================================================

if __name__ == "__main__":

    main()