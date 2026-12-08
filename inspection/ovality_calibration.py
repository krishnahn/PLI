"""
INNERMOST OPENING CIRCLE DETECTOR V5 - CALIBRATION

Uses the EXISTING ROI only.
No ROI redraw or modification.

V5 first locates the complete lid and uses that geometry to constrain
the inner opening. This avoids the small false circle seen in V4.

A/S = capture GOOD sample
C/X = clear V6 CSV
Q/ESC = exit
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT)
    )

from inspection.ovality import (
    inspect_ovality,
    draw_ovality_overlay
)


ROI_FILE = PROJECT_ROOT / "roi_config.json"

OUT_DIR = (
    PROJECT_ROOT /
    "calibration" /
    "ovality"
)

CSV_FILE = (
    OUT_DIR /
    "good_lids_inner_circle_v6.csv"
)

CAMERA_INDEX = 0
WIDTH = 1920
HEIGHT = 1080
FPS = 30

WINDOW = "INNERMOST CIRCLE CIRCULARITY V6"


def load_roi():
    if not ROI_FILE.exists():
        print(
            "[ERROR] Existing roi_config.json not found."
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

        print(
            f"[ROI] USING EXISTING ROI: {roi}"
        )

        return roi

    except Exception as e:
        print(
            f"[ERROR] Cannot load ROI: {e}"
        )
        return None


def ensure_csv():

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not CSV_FILE.exists():

        with CSV_FILE.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as f:

            csv.writer(f).writerow([
                "sample",
                "circle_fit_rmse_px",
                "normalized_circle_error",
                "radial_deviation_px",
                "radial_peak_to_peak_normalized",
                "ellipse_ratio",
                "mean_radius_px",
                "valid_points"
            ])


def count_samples():

    if not CSV_FILE.exists():
        return 0

    with CSV_FILE.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as f:

        return max(
            0,
            sum(1 for _ in f) - 1
        )


def clear_csv():

    if CSV_FILE.exists():
        CSV_FILE.unlink()

    ensure_csv()


def save_sample(result):

    ensure_csv()

    n = count_samples() + 1

    with CSV_FILE.open(
        "a",
        newline="",
        encoding="utf-8"
    ) as f:

        csv.writer(f).writerow([
            n,
            f"{result['circle_fit_rmse']:.6f}",
            f"{result['normalized_circle_fit_error']:.8f}",
            f"{result['radial_deviation']:.6f}",
            f"{result['radial_peak_to_peak_normalized']:.8f}",
            f"{result['ellipse_ratio']:.8f}",
            f"{result['mean_radius']:.6f}",
            result["valid_points"]
        ])

    return n


def main():

    roi = load_roi()

    if roi is None:
        return

    ensure_csv()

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

    cv2.namedWindow(
        WINDOW,
        cv2.WINDOW_NORMAL
    )

    print("")
    print(
        "=============================================="
    )
    print(
        " INNERMOST CIRCLE CIRCULARITY V6"
    )
    print(
        "=============================================="
    )

    print(
        f"[ROI] LOCKED: {roi}"
    )

    print(
        "[A/S] Capture GOOD sample"
    )

    print(
        "[C/X] Clear V6 CSV"
    )

    print(
        "[Q/ESC] Exit"
    )

    print("")
    print(
        "KNOWN GEOMETRY: OD=85 mm | ID=74 mm"
    )
    print(
        "EXPECTED INNER/OUTER RADIUS RATIO = 0.870588"
    )
    print("")
    print(
        "FIRST CHECK THE YELLOW LINE."
    )
    print(
        "It must follow the TRUE INNER OPENING."
    )
    print(
        "It must form ONE complete continuous circle."
    )
    print(
        "Do NOT collect samples until this is correct."
    )
    print("")

    while True:

        ok, frame = cap.read()

        if not ok:
            continue

        result = inspect_ovality(
            frame,
            roi
        )

        display = frame.copy()

        x, y, w, h = roi

        # Existing ROI only.
        cv2.rectangle(
            display,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            2
        )

        display = draw_ovality_overlay(
            display,
            result
        )

        cv2.putText(
            display,
            f"GOOD SAMPLES: {count_samples()}",
            (25, 215),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            display,
            "A/S=CAPTURE   C/X=CLEAR   Q=EXIT",
            (25, display.shape[0] - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        cv2.imshow(
            WINDOW,
            display
        )

        key = cv2.waitKey(1) & 0xFF

        if key in (
            ord("a"),
            ord("s")
        ):

            r = inspect_ovality(
                frame,
                roi
            )

            if r.get("valid"):

                n = save_sample(r)

                print(
                    f"[GOOD {n:03d}] "
                    f"RMSE={r['circle_fit_rmse']:.3f}px | "
                    f"NormErr={r['normalized_circle_fit_error']:.6f} | "
                    f"RadialPP={r['radial_peak_to_peak_normalized']:.6f} | "
                    f"Ratio={r['ellipse_ratio']:.6f}"
                )

            else:

                print(
                    "[CAPTURE] INVALID: "
                    + r.get(
                        "reason",
                        "unknown"
                    )
                )

        elif key in (
            ord("c"),
            ord("x")
        ):

            clear_csv()

            print(
                "[CSV] V6 samples cleared."
            )

        elif key in (
            ord("q"),
            27
        ):

            break

    cap.release()
    cv2.destroyAllWindows()

    print(
        f"[DONE] {CSV_FILE}"
    )


if __name__ == "__main__":
    main()
