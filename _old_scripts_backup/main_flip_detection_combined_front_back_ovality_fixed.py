import cv2
import time
import math
import csv
import json
from pathlib import Path
from datetime import datetime

import numpy as np
from ultralytics import YOLO


# ============================================================
# PLASTIC LID INSPECTION SYSTEM
# ============================================================
#
# FRONT  -> GOOD
# BACK   -> FLIPPED
#
# Current stage:
#   1. FRONT/BACK detection
#   2. Physical part counting
#   3. Inspection timing
#   4. Industrial-style UI
#
# Ovality v9 logic is embedded in this file; the original ovality folder is not imported at runtime.
#
# ============================================================


# ============================================================
# OVALITY INSPECTION (ported from the user's FINAL.py v9)
# ============================================================
OVALITY_LIMIT_PERCENT = 3.0
OVALITY_MIN_VALID_MEASUREMENTS = 8
OVALITY_MIN_VALID_FRACTION = 0.15
OVALITY_MAX_MEASUREMENT_SPREAD_PERCENT = 3.0
OVALITY_STABLE_WINDOW_MIN_FRAMES = 15
OVALITY_STABLE_WINDOW_MAX_SPREAD_PERCENT = 3.0
OVALITY_STABLE_WINDOW_MIN_FRACTION = 0.40
OVALITY_STABLE_WINDOW_MAX_FRAME_GAP = 2
OVALITY_MIN_CONTOUR_POINTS = 30
OVALITY_MIN_AXIS_PIXELS = 25
OVALITY_MIN_LID_MAJOR_FRACTION = 0.22
OVALITY_MIN_OUTER_AREA = 1800
OVALITY_EDGE_LOW, OVALITY_EDGE_HIGH = 35, 110
OVALITY_BLUR_SIZE = 5
# Names below are retained from FINAL.py so its contour functions stay unchanged.
MIN_CONTOUR_POINTS = OVALITY_MIN_CONTOUR_POINTS
MIN_AXIS_PIXELS = OVALITY_MIN_AXIS_PIXELS
MIN_LID_MAJOR_FRACTION = OVALITY_MIN_LID_MAJOR_FRACTION
MIN_OUTER_AREA = OVALITY_MIN_OUTER_AREA
EDGE_LOW, EDGE_HIGH = OVALITY_EDGE_LOW, OVALITY_EDGE_HIGH
BLUR_SIZE = OVALITY_BLUR_SIZE
STABLE_WINDOW_MIN_FRAMES = OVALITY_STABLE_WINDOW_MIN_FRAMES
STABLE_WINDOW_MAX_SPREAD_PERCENT = OVALITY_STABLE_WINDOW_MAX_SPREAD_PERCENT
STABLE_WINDOW_MIN_FRACTION = OVALITY_STABLE_WINDOW_MIN_FRACTION
STABLE_WINDOW_MAX_FRAME_GAP = OVALITY_STABLE_WINDOW_MAX_FRAME_GAP

def _contours_from_binary(binary):
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return contours

def _measure_candidates(contours, h, w):
    candidates=[]
    for c in contours:
        if len(c)<MIN_CONTOUR_POINTS or cv2.contourArea(c)<MIN_OUTER_AREA: continue
        x,y,bw,bh=cv2.boundingRect(c)
        if x<=1 or y<=1 or x+bw>=w-1 or y+bh>=h-1: continue
        try: (cx,cy),axes,angle=cv2.fitEllipse(c)
        except cv2.error: continue
        major,minor=max(map(float,axes)),min(map(float,axes))
        if minor<MIN_AXIS_PIXELS or major<min(w,h)*MIN_LID_MAJOR_FRACTION: continue
        if not np.isfinite(major+minor): continue
        perimeter=cv2.arcLength(c,True)
        if perimeter<=0: continue
        area=float(cv2.contourArea(c)); circ=4*math.pi*area/(perimeter*perimeter)
        if not np.isfinite(circ): continue
        candidates.append({'contour':c,'center':(float(cx),float(cy)), 'major':major,'minor':minor,
            'angle':float(angle),'ovality':(major-minor)/major*100.0,'area':area,'circularity':circ})
    return candidates

def _pair_inner(candidates):
    if len(candidates)<2: return None
    # Try each plausible outer contour rather than assuming the single largest contour is always correct.
    pairs=[]
    for outer in sorted(candidates, key=lambda a:a['area'], reverse=True)[:8]:
        ox,oy=outer['center']
        for m in candidates:
            if m is outer: continue
            ratio=m['major']/max(outer['major'],1.0)
            shift=math.hypot(m['center'][0]-ox,m['center'][1]-oy)
            if 0.48<=ratio<=0.94 and shift<=max(15.0,outer['major']*0.10):
                # Score concentricity, expected ratio, and circularity; do not favour a specific ovality.
                score=shift/max(outer['major'],1.0)+0.18*abs(ratio-0.78)+0.08*abs(1.0-m['circularity'])
                pairs.append((score,m))
    return min(pairs,key=lambda z:z[0])[1] if pairs else None

def find_inner_measurement(frame):
    """Use Canny first, then alternate Canny/Otsu/adaptive masks as fallbacks for the inner ring."""
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    blur=cv2.GaussianBlur(gray,(BLUR_SIZE,BLUR_SIZE),0)
    h,w=gray.shape
    methods=[]
    # Primary method stays first so existing behaviour is retained when it succeeds.
    for low,high,name in [(EDGE_LOW,EDGE_HIGH,'CANNY'),(25,85,'CANNY_LOW'),(50,150,'CANNY_HIGH')]:
        e=cv2.Canny(blur,low,high)
        methods.append((name,e,e))
    _,otsu=cv2.threshold(blur,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    methods.append(('OTSU',otsu,cv2.Canny(blur,EDGE_LOW,EDGE_HIGH)))
    adaptive=cv2.adaptiveThreshold(blur,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,31,3)
    methods.append(('ADAPTIVE',adaptive,cv2.Canny(blur,EDGE_LOW,EDGE_HIGH)))

    all_candidates=[]
    fallback_edges=methods[0][1]
    for priority,(name,binary,display_edges) in enumerate(methods):
        contours=_contours_from_binary(binary)
        candidates=_measure_candidates(contours,h,w)
        m=_pair_inner(candidates)
        if m is None:
            # Binary masks may create filled contours rather than the desired edge;
            # also test inverse polarity for threshold methods.
            if name in ('OTSU','ADAPTIVE'):
                inv=cv2.bitwise_not(binary)
                candidates=_measure_candidates(_contours_from_binary(inv),h,w)
                m=_pair_inner(candidates)
        if m is not None:
            # Prioritize primary Canny; fallback methods are accepted only if their geometry is plausible.
            m['method']=name
            m['method_priority']=priority
            # quality score penalizes implausible contour fit, non-concentric ring, and extreme ovality.
            m['quality_score']=priority*0.10 + abs(1.0-m['circularity'])*0.10
            all_candidates.append(m)
            # Keep searching to compare alternatives; prefer the first reliable method unless later one
            # yields a meaningfully better geometric contour fit.
    if not all_candidates: return None,fallback_edges
    # Choose the earliest successful method to preserve the original detector's behaviour.
    chosen=min(all_candidates,key=lambda m:(m['method_priority'],m['quality_score']))
    return chosen, fallback_edges

def _find_stable_window(measurements, min_frames=STABLE_WINDOW_MIN_FRAMES):
    """Find the longest contiguous, internally stable run without changing the 3% limit.

    A window must have nearby frame indices and a dominant detection method. We do not
    select a tiny convenient subset: the chosen run must later represent >=40% of all
    valid measurements, otherwise the part remains UNMEASURED.
    """
    if len(measurements) < min_frames:
        return []
    ordered = sorted(measurements, key=lambda m: m.get('frame_index', -1))
    best = []
    # Examine every possible start; extend while frame gaps are small, then evaluate
    # every prefix. This is inexpensive for the ~70-210 frames captured per part.
    for i in range(len(ordered)):
        run = []
        for m in ordered[i:]:
            if run and m['frame_index'] - run[-1]['frame_index'] > STABLE_WINDOW_MAX_FRAME_GAP:
                break
            run.append(m)
            if len(run) < min_frames:
                continue
            methods = [x.get('method', 'UNKNOWN') for x in run]
            counts = {name: methods.count(name) for name in set(methods)}
            dominant = max(counts.values()) / len(methods)
            vals = np.array([x['ovality'] for x in run], dtype=float)
            spread = float(np.percentile(vals, 90) - np.percentile(vals, 10))
            # Require a consistent method to avoid silently mixing different edge definitions.
            if dominant >= 0.70 and spread <= STABLE_WINDOW_MAX_SPREAD_PERCENT:
                if len(run) > len(best):
                    best = list(run)
    return best

def analyze_ovality_frames(frames):
    """Analyze the captured frames for one physical lid using v9 stable-window rules.
    Returns (result, median_percent, p90_percent, spread_percent, valid_count, reason).
    """
    measurements = []
    for idx, frame in enumerate(frames):
        measurement, _edges = find_inner_measurement(frame)
        if measurement is not None:
            measurement['frame_index'] = idx
            measurements.append(measurement)

    raw_count = len(measurements)
    cleaned = list(measurements)
    outlier_count = 0
    if len(cleaned) >= 10:
        raw_vals = np.array([m['ovality'] for m in cleaned], dtype=float)
        med0 = float(np.median(raw_vals))
        mad = float(np.median(np.abs(raw_vals - med0)))
        robust_sigma = 1.4826 * mad
        if robust_sigma > 0:
            keep = np.abs(raw_vals - med0) <= max(0.75, 3.5 * robust_sigma)
            if int(np.sum(keep)) >= max(OVALITY_MIN_VALID_MEASUREMENTS, int(0.70 * len(raw_vals))):
                cleaned = [m for m, k in zip(cleaned, keep) if k]
                outlier_count = raw_count - len(cleaned)

    # Reuse the v9 stable-window algorithm with the same defaults, explicitly supplied.
    window = _find_stable_window(cleaned, min_frames=OVALITY_STABLE_WINDOW_MIN_FRAMES)
    vals = np.array([m['ovality'] for m in window], dtype=float) if window else np.array([])
    median = float(np.median(vals)) if len(vals) else None
    p90 = float(np.percentile(vals, 90)) if len(vals) else None
    spread = float(np.percentile(vals, 90) - np.percentile(vals, 10)) if len(vals) else None
    required = max(OVALITY_STABLE_WINDOW_MIN_FRAMES, int(np.ceil(OVALITY_STABLE_WINDOW_MIN_FRACTION * max(len(cleaned), 1))))

    if raw_count == 0:
        result, reason = 'UNMEASURED', 'No valid inner-rim measurements'
    elif len(cleaned) < OVALITY_MIN_VALID_MEASUREMENTS:
        result, reason = 'UNMEASURED', f'Only {len(cleaned)} valid measurements after filtering'
    elif len(window) < required:
        result, reason = 'UNMEASURED', f'No stable window: found {len(window)}, require {required}'
    elif median is None:
        result, reason = 'UNMEASURED', 'Median ovality unavailable'
    elif median <= OVALITY_LIMIT_PERCENT:
        result, reason = 'GOOD', f'Median ovality <= {OVALITY_LIMIT_PERCENT:.2f}%'
    else:
        result, reason = 'NOT GOOD', f'Median ovality > {OVALITY_LIMIT_PERCENT:.2f}%'
    return result, median, p90, spread, len(cleaned), reason


def append_combined_log(part_no, orientation, confidence, ovality_result, ovality_median, ovality_p90, final_result, reason):
    path = LOG_DIR / 'combined_front_back_ovality.csv'
    new_file = not path.exists()
    with path.open('a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(['Timestamp','Part No','Orientation','Orientation Confidence','Ovality Result','Ovality Median (%)','Ovality P90 (%)','Final Result','Reason'])
        writer.writerow([datetime.now().isoformat(timespec='seconds'), part_no, orientation, f'{confidence:.4f}', ovality_result, '' if ovality_median is None else f'{ovality_median:.4f}', '' if ovality_p90 is None else f'{ovality_p90:.4f}', final_result, reason])



# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent


# ============================================================
# MODEL PATH
# ============================================================

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "front_back_final"
    / "weights"
    / "best.pt"
)


# ============================================================
# LOG PATH
# ============================================================

LOG_DIR = PROJECT_ROOT / "logs"

LOG_DIR.mkdir(
    parents=True,
    exist_ok=True
)

LOG_FILE = (
    LOG_DIR
    / "front_back_inspection.csv"
)


# ============================================================
# CAMERA
# ============================================================

CAMERA_INDEX = 0

FRAME_WIDTH = 640

FRAME_HEIGHT = 480

FPS_TARGET = 60


# ============================================================
# ROI CONFIGURATION
# ============================================================
# roi_config.json is created by draw_roi.py.
# When the file exists, its ROI is automatically used by this
# main inspection program. Otherwise, the default ROI is used.

ROI_CONFIG_PATH = PROJECT_ROOT / "roi_config.json"
DEFAULT_ROI = (80, 29, 545, 467)


def load_roi_config():
    """Load ROI saved by draw_roi.py; safely fall back to default."""
    if ROI_CONFIG_PATH.exists():
        try:
            with ROI_CONFIG_PATH.open("r", encoding="utf-8") as f:
                data = json.load(f)
            roi = tuple(int(v) for v in data["roi"])
            if len(roi) == 4:
                x1, y1, x2, y2 = roi
                if 0 <= x1 < x2 <= FRAME_WIDTH and 0 <= y1 < y2 <= FRAME_HEIGHT:
                    print(f"Loaded ROI from {ROI_CONFIG_PATH}: {roi}")
                    return roi
            print("WARNING: roi_config.json has invalid coordinates; using default ROI.")
        except Exception as exc:
            print(f"WARNING: Could not read ROI config ({exc}); using default ROI.")
    else:
        print("ROI config not found; using default ROI. Run draw_roi.py to redraw it.")
    return DEFAULT_ROI


ROI = load_roi_config()
ROI_X1, ROI_Y1, ROI_X2, ROI_Y2 = ROI


# ============================================================
# MODEL
# ============================================================

IMG_SIZE = 224

CONFIDENCE_THRESHOLD = 0.90

# Require a clear gap between the top two class probabilities.
MIN_CLASS_MARGIN = 0.15


# ============================================================
# PRESENCE DETECTION
# ============================================================
#
# The classifier itself is NOT used to decide whether
# a physical part exists.
#
# Background difference is used first.
#
# ============================================================

DIFF_THRESHOLD = 25

MORPH_KERNEL_SIZE = 7

MIN_CHANGE_AREA = 12000

MAX_CHANGE_AREA = 900000

MIN_ASPECT_RATIO = 0.70

MAX_ASPECT_RATIO = 1.35

MIN_CIRCULARITY = 0.30


# Stable part detection

PRESENCE_STABLE_FRAMES = 3


# Gap-based rearm: require a short, stable empty gap between lids.
# Start with 2 frames; validate against the real conveyor speed and camera FPS.
LEAVE_STABLE_FRAMES = 2


# ============================================================
# UI SIZE
# ============================================================

WINDOW_NAME = (
    "Plastic Lid Inspection System"
)

UI_WIDTH = 1500

UI_HEIGHT = 760


# ============================================================
# UI LAYOUT
# ============================================================

HEADER_HEIGHT = 65

CONTENT_HEIGHT = 596

FOOTER_HEIGHT = 99


# Camera area is exactly 16:9

CAMERA_DISPLAY_WIDTH = 795

CAMERA_DISPLAY_HEIGHT = 596


PANEL_X = CAMERA_DISPLAY_WIDTH

PANEL_WIDTH = (
    UI_WIDTH
    - CAMERA_DISPLAY_WIDTH
)


CAMERA_Y = HEADER_HEIGHT


# ============================================================
# COLORS
# ============================================================

WHITE = (
    245,
    245,
    245
)

BLACK = (
    10,
    10,
    10
)

DARK = (
    25,
    25,
    25
)

PANEL = (
    38,
    38,
    38
)

PANEL_DARK = (
    30,
    30,
    30
)

BORDER = (
    75,
    75,
    75
)

BLUE = (
    255,
    120,
    0
)

GREEN = (
    0,
    220,
    0
)

RED = (
    0,
    0,
    255
)

YELLOW = (
    0,
    220,
    255
)

GRAY = (
    155,
    155,
    155
)

LIGHT_GRAY = (
    205,
    205,
    205
)


# ============================================================
# GLOBAL SYSTEM VARIABLES
# ============================================================

inspection_enabled = True

state = "WAITING"

system_state = (
    "WAITING FOR PART"
)


# ============================================================
# COUNTERS
# ============================================================

part_count = 0

good_count = 0

flipped_count = 0

unknown_count = 0


# ============================================================
# LAST RESULT
# ============================================================

last_result = "WAITING"

last_class = "---"

last_confidence = 0.0


# ============================================================
# TIMING
# ============================================================

last_inference_ms = 0.0

average_inference_ms = 0.0

# Per-physical-lid combined inspection state
pending_orientation = "UNKNOWN"
pending_confidence = 0.0
pending_inference_ms = 0.0
ovality_capture_frames = []


inference_times = []


# ============================================================
# PRESENCE
# ============================================================

presence_counter = 0

leave_counter = 0

current_presence = False


# ============================================================
# BACKGROUND
# ============================================================

background_gray = None


# ============================================================
# FPS
# ============================================================

fps = 0.0

fps_counter = 0

fps_start = time.perf_counter()


# ============================================================
# BUTTONS
# ============================================================
#
# Coordinates are relative to the complete UI.
#
# ============================================================

BUTTON_ONOFF = (
    1100,
    705,
    1200,
    750
)

BUTTON_RESET = (
    1215,
    705,
    1315,
    750
)

BUTTON_BACKGROUND = (
    1330,
    705,
    1460,
    750
)


# ============================================================
# UTILITY: DRAW TEXT
# ============================================================

def draw_text(
    image,
    text,
    position,
    font_scale=0.7,
    color=WHITE,
    thickness=2,
    font=cv2.FONT_HERSHEY_SIMPLEX
):

    cv2.putText(
        image,
        text,
        position,
        font,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA
    )


# ============================================================
# UTILITY: CENTER TEXT
# ============================================================

def draw_center_text(
    image,
    text,
    center_x,
    y,
    font_scale,
    color,
    thickness=2
):

    size = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        thickness
    )[0]

    x = int(
        center_x
        - size[0] / 2
    )

    draw_text(
        image,
        text,
        (x, y),
        font_scale,
        color,
        thickness
    )


# ============================================================
# CREATE CSV
# ============================================================

def create_log_file():

    if LOG_FILE.exists():

        return

    with open(
        LOG_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            [
                "Timestamp",
                "Part No",
                "Result",
                "Class",
                "Confidence",
                "Inference Time (ms)"
            ]
        )


# ============================================================
# SAVE RESULT
# ============================================================

def save_result(
    part_no,
    result,
    class_name,
    confidence,
    inference_ms
):

    with open(
        LOG_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            [
                datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S.%f"
                )[:-3],

                part_no,

                result,

                class_name,

                f"{confidence:.4f}",

                f"{inference_ms:.2f}"
            ]
        )


# ============================================================
# RESET
# ============================================================

def reset_counters():

    global part_count

    global good_count

    global flipped_count

    global unknown_count

    global last_result

    global last_class

    global last_confidence

    global last_inference_ms

    global average_inference_ms

    global inference_times

    global presence_counter

    global leave_counter

    global state

    part_count = 0

    good_count = 0

    flipped_count = 0

    unknown_count = 0

    last_result = "WAITING"

    last_class = "---"

    last_confidence = 0.0

    last_inference_ms = 0.0

    average_inference_ms = 0.0

    inference_times = []

    presence_counter = 0

    leave_counter = 0

    state = "WAITING"

    print(
        "\nCounters reset.\n"
    )


# ============================================================
# SET BACKGROUND
# ============================================================

def set_background(frame):

    global background_gray
    global pending_orientation, pending_confidence, pending_inference_ms, ovality_capture_frames
    global last_result, last_class, last_confidence, last_inference_ms

    roi_frame = frame[
        ROI_Y1:ROI_Y2,
        ROI_X1:ROI_X2
    ]

    if roi_frame.size == 0:

        print(
            "ERROR: Invalid ROI."
        )

        return

    gray = cv2.cvtColor(
        roi_frame,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    background_gray = gray.copy()

    print(
        "\nBackground updated.\n"
    )


# ============================================================
# PART PRESENCE
# ============================================================

def detect_part_presence(frame):

    if background_gray is None:

        return False

    roi_frame = frame[
        ROI_Y1:ROI_Y2,
        ROI_X1:ROI_X2
    ]

    if roi_frame.size == 0:

        return False

    gray = cv2.cvtColor(
        roi_frame,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    difference = cv2.absdiff(
        background_gray,
        gray
    )

    _, mask = cv2.threshold(
        difference,
        DIFF_THRESHOLD,
        255,
        cv2.THRESH_BINARY
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (
            MORPH_KERNEL_SIZE,
            MORPH_KERNEL_SIZE
        )
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    best_contour = None

    best_score = 0.0

    for contour in contours:

        area = cv2.contourArea(
            contour
        )

        if area < MIN_CHANGE_AREA:

            continue

        if area > MAX_CHANGE_AREA:

            continue

        x, y, w, h = cv2.boundingRect(
            contour
        )

        if h <= 0:

            continue

        aspect_ratio = (
            w / float(h)
        )

        if (
            aspect_ratio
            < MIN_ASPECT_RATIO
            or
            aspect_ratio
            > MAX_ASPECT_RATIO
        ):

            continue

        perimeter = cv2.arcLength(
            contour,
            True
        )

        if perimeter <= 0:

            continue

        circularity = (
            4.0
            * np.pi
            * area
            /
            (
                perimeter
                *
                perimeter
            )
        )

        if (
            circularity
            < MIN_CIRCULARITY
        ):

            continue

        score = (
            area
            *
            circularity
        )

        if score > best_score:

            best_score = score

            best_contour = contour

    return (
        best_contour is not None
    )


# ============================================================
# FRONT / BACK MODEL
# ============================================================

def inspect_part(
    model,
    frame
):

    global last_class

    global last_confidence

    global last_result

    global last_inference_ms

    global average_inference_ms

    roi_frame = frame[
        ROI_Y1:ROI_Y2,
        ROI_X1:ROI_X2
    ]

    if roi_frame.size == 0:

        return (
            "UNKNOWN",
            0.0,
            0.0
        )

    start_time = (
        time.perf_counter()
    )

    results = model.predict(
        source=roi_frame,
        imgsz=IMG_SIZE,
        conf=CONFIDENCE_THRESHOLD,
        verbose=False
    )

    end_time = (
        time.perf_counter()
    )

    inference_ms = (
        end_time
        -
        start_time
    ) * 1000.0

    class_name = "UNKNOWN"

    confidence = 0.0

    if results:

        result = results[0]

        if result.probs is not None:

            top1 = int(
                result.probs.top1
            )

            confidence = float(
                result.probs.top1conf
            )

            # Reject ambiguous FRONT/BACK predictions. A clear top-class
            # margin reduces borderline flips being labelled GOOD.
            probabilities = result.probs.data.detach().cpu().numpy().ravel()
            sorted_probabilities = np.sort(probabilities)
            second_confidence = (
                float(sorted_probabilities[-2])
                if len(sorted_probabilities) >= 2 else 0.0
            )
            class_margin = confidence - second_confidence

            raw_name = str(
                result.names[top1]
            ).lower().strip()

            if class_margin < MIN_CLASS_MARGIN:
                class_name = "UNKNOWN"
            elif raw_name in [
                "front",
                "front_side",
                "front-side"
            ]:

                class_name = "FRONT"

            elif raw_name in [
                "back",
                "back_side",
                "back-side",
                "flipped"
            ]:

                class_name = "BACK"

            else:

                class_name = (
                    raw_name.upper()
                )

    # ========================================================
    # FINAL RESULT
    # ========================================================

    if (
        class_name == "FRONT"
        and
        confidence
        >= CONFIDENCE_THRESHOLD
    ):

        result_text = "GOOD"

    elif (
        class_name == "BACK"
        and
        confidence
        >= CONFIDENCE_THRESHOLD
    ):

        result_text = "FLIPPED"

    else:

        result_text = "UNKNOWN"

    # ========================================================
    # UPDATE
    # ========================================================

    last_class = class_name

    last_confidence = confidence

    last_result = result_text

    last_inference_ms = (
        inference_ms
    )

    inference_times.append(
        inference_ms
    )

    if len(inference_times) > 100:

        inference_times.pop(0)

    if inference_times:

        average_inference_ms = (
            sum(inference_times)
            /
            len(inference_times)
        )

    return (
        class_name,
        confidence,
        inference_ms
    )


# ============================================================
# DRAW BUTTON
# ============================================================

def draw_button(
    image,
    rectangle,
    text,
    color,
    text_color=BLACK
):

    x1, y1, x2, y2 = (
        rectangle
    )

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        -1
    )

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        WHITE,
        2
    )

    size = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        2
    )[0]

    tx = int(
        x1
        +
        (
            x2
            -
            x1
            -
            size[0]
        ) / 2
    )

    ty = int(
        y1
        +
        (
            y2
            -
            y1
            +
            size[1]
        ) / 2
    )

    draw_text(
        image,
        text,
        (tx, ty),
        0.52,
        text_color,
        2
    )


# ============================================================
# DRAW CAMERA
# ============================================================

def draw_camera_area(
    canvas,
    frame
):

    # --------------------------------------------------------
    # Resize without distortion
    # --------------------------------------------------------

    camera = cv2.resize(
        frame,
        (
            CAMERA_DISPLAY_WIDTH,
            CAMERA_DISPLAY_HEIGHT
        ),
        interpolation=cv2.INTER_AREA
    )

    # --------------------------------------------------------
    # Put camera into canvas
    # --------------------------------------------------------

    canvas[
        CAMERA_Y:
        CAMERA_Y + CAMERA_DISPLAY_HEIGHT,
        0:
        CAMERA_DISPLAY_WIDTH
    ] = camera

    # --------------------------------------------------------
    # ROI scaling
    # --------------------------------------------------------

    scale_x = (
        CAMERA_DISPLAY_WIDTH
        /
        FRAME_WIDTH
    )

    scale_y = (
        CAMERA_DISPLAY_HEIGHT
        /
        FRAME_HEIGHT
    )

    rx1 = int(
        ROI_X1
        * scale_x
    )

    ry1 = int(
        CAMERA_Y
        +
        ROI_Y1
        * scale_y
    )

    rx2 = int(
        ROI_X2
        * scale_x
    )

    ry2 = int(
        CAMERA_Y
        +
        ROI_Y2
        * scale_y
    )

    # --------------------------------------------------------
    # Fixed ROI
    # --------------------------------------------------------

    cv2.rectangle(
        canvas,
        (rx1, ry1),
        (rx2, ry2),
        BLUE,
        3
    )

    # --------------------------------------------------------
    # ROI label
    # --------------------------------------------------------

    cv2.rectangle(
        canvas,
        (
            rx1 + 5,
            ry1 + 5
        ),
        (
            rx1 + 300,
            ry1 + 43
        ),
        DARK,
        -1
    )

    draw_text(
        canvas,
        "FIXED INSPECTION ROI",
        (
            rx1 + 15,
            ry1 + 32
        ),
        0.58,
        BLUE,
        2
    )

    # --------------------------------------------------------
    # Camera border
    # --------------------------------------------------------

    cv2.rectangle(
        canvas,
        (
            0,
            CAMERA_Y
        ),
        (
            CAMERA_DISPLAY_WIDTH,
            CAMERA_Y
            +
            CAMERA_DISPLAY_HEIGHT
        ),
        BORDER,
        2
    )


# ============================================================
# DRAW RESULT CARD
# ============================================================

def draw_result_card(
    canvas
):

    card_x1 = 1090

    card_x2 = 1470

    card_y1 = 315

    card_y2 = 450

    # --------------------------------------------------------
    # Card background
    # --------------------------------------------------------

    cv2.rectangle(
        canvas,
        (
            card_x1,
            card_y1
        ),
        (
            card_x2,
            card_y2
        ),
        PANEL_DARK,
        -1
    )

    cv2.rectangle(
        canvas,
        (
            card_x1,
            card_y1
        ),
        (
            card_x2,
            card_y2
        ),
        BORDER,
        2
    )

    # --------------------------------------------------------
    # Result color
    # --------------------------------------------------------

    if last_result == "GOOD":

        result_color = GREEN

    elif last_result == "FLIPPED":

        result_color = RED

    elif last_result == "UNKNOWN":

        result_color = YELLOW

    else:

        result_color = GRAY

    # --------------------------------------------------------
    # Result
    # --------------------------------------------------------

    draw_center_text(
        canvas,
        last_result,
        1280,
        370,
        0.95,
        result_color,
        3
    )

    # --------------------------------------------------------
    # Class
    # --------------------------------------------------------

    if last_class == "---":

        class_text = "NO PART"

    else:

        class_text = (
            f"{last_class}"
            f"   |   "
            f"{last_confidence * 100:.2f}%"
        )

    draw_center_text(
        canvas,
        class_text,
        1280,
        420,
        0.56,
        WHITE,
        2
    )


# ============================================================
# DRAW DASHBOARD
# ============================================================

def draw_dashboard(
    frame
):

    # ========================================================
    # BASE
    # ========================================================

    canvas = np.zeros(
        (
            UI_HEIGHT,
            UI_WIDTH,
            3
        ),
        dtype=np.uint8
    )

    canvas[:] = DARK

    # ========================================================
    # HEADER
    # ========================================================

    cv2.rectangle(
        canvas,
        (
            0,
            0
        ),
        (
            UI_WIDTH,
            HEADER_HEIGHT
        ),
        PANEL,
        -1
    )

    draw_text(
        canvas,
        "PLASTIC LID",
        (
            25,
            39
        ),
        0.85,
        WHITE,
        2
    )

    draw_text(
        canvas,
        "FRONT / BACK INSPECTION",
        (
            245,
            38
        ),
        0.60,
        GRAY,
        2
    )

    # ========================================================
    # CAMERA
    # ========================================================

    draw_camera_area(
        canvas,
        frame
    )

    # ========================================================
    # RIGHT PANEL
    # ========================================================

    cv2.rectangle(
        canvas,
        (
            PANEL_X,
            HEADER_HEIGHT
        ),
        (
            UI_WIDTH,
            HEADER_HEIGHT
            +
            CONTENT_HEIGHT
        ),
        PANEL,
        -1
    )

    # ========================================================
    # SYSTEM SECTION
    # ========================================================

    draw_text(
        canvas,
        "SYSTEM",
        (
            PANEL_X + 30,
            105
        ),
        0.55,
        GRAY,
        1
    )

    # --------------------------------------------------------
    # Status indicator
    # --------------------------------------------------------

    indicator_color = (
        GREEN
        if inspection_enabled
        else RED
    )

    cv2.circle(
        canvas,
        (
            PANEL_X + 45,
            140
        ),
        9,
        indicator_color,
        -1
    )

    draw_text(
        canvas,
        (
            "SYSTEM ON"
            if inspection_enabled
            else "SYSTEM OFF"
        ),
        (
            PANEL_X + 68,
            149
        ),
        0.65,
        indicator_color,
        2
    )

    # ========================================================
    # STATE
    # ========================================================

    draw_text(
        canvas,
        "CURRENT STATE",
        (
            PANEL_X + 30,
            195
        ),
        0.48,
        GRAY,
        1
    )

    draw_text(
        canvas,
        system_state,
        (
            PANEL_X + 30,
            225
        ),
        0.55,
        WHITE,
        2
    )

    # ========================================================
    # RESULT CARD
    # ========================================================

    draw_text(
        canvas,
        "LAST INSPECTION",
        (
            PANEL_X + 30,
            275
        ),
        0.48,
        GRAY,
        1
    )

    draw_result_card(
        canvas
    )

    # ========================================================
    # PRODUCTION
    # ========================================================

    draw_text(
        canvas,
        "PRODUCTION",
        (
            PANEL_X + 30,
            485
        ),
        0.48,
        GRAY,
        1
    )

    # --------------------------------------------------------
    # Total
    # --------------------------------------------------------

    draw_text(
        canvas,
        "TOTAL",
        (
            PANEL_X + 30,
            520
        ),
        0.50,
        LIGHT_GRAY,
        1
    )

    draw_text(
        canvas,
        str(part_count),
        (
            PANEL_X + 190,
            522
        ),
        0.58,
        WHITE,
        2
    )

    # --------------------------------------------------------
    # Good
    # --------------------------------------------------------

    draw_text(
        canvas,
        "GOOD",
        (
            PANEL_X + 30,
            550
        ),
        0.50,
        GREEN,
        2
    )

    draw_text(
        canvas,
        str(good_count),
        (
            PANEL_X + 190,
            552
        ),
        0.58,
        GREEN,
        2
    )

    # --------------------------------------------------------
    # Flipped
    # --------------------------------------------------------

    draw_text(
        canvas,
        "FLIPPED",
        (
            PANEL_X + 30,
            580
        ),
        0.50,
        RED,
        2
    )

    draw_text(
        canvas,
        str(flipped_count),
        (
            PANEL_X + 190,
            582
        ),
        0.58,
        RED,
        2
    )

    # --------------------------------------------------------
    # Unknown
    # --------------------------------------------------------

    draw_text(
        canvas,
        "UNKNOWN",
        (
            PANEL_X + 30,
            610
        ),
        0.50,
        YELLOW,
        2
    )

    draw_text(
        canvas,
        str(unknown_count),
        (
            PANEL_X + 190,
            612
        ),
        0.58,
        YELLOW,
        2
    )

    # ========================================================
    # TIMING
    # ========================================================

    draw_text(
        canvas,
        "TIMING",
        (
            PANEL_X + 270,
            485
        ),
        0.48,
        GRAY,
        1
    )

    draw_text(
        canvas,
        "LAST",
        (
            PANEL_X + 270,
            520
        ),
        0.44,
        LIGHT_GRAY,
        1
    )

    draw_text(
        canvas,
        f"{last_inference_ms:.2f} ms",
        (
            PANEL_X + 325,
            520
        ),
        0.46,
        WHITE,
        2
    )

    draw_text(
        canvas,
        "AVG",
        (
            PANEL_X + 270,
            550
        ),
        0.44,
        LIGHT_GRAY,
        1
    )

    draw_text(
        canvas,
        f"{average_inference_ms:.2f} ms",
        (
            PANEL_X + 325,
            550
        ),
        0.46,
        WHITE,
        2
    )

    draw_text(
        canvas,
        "FPS",
        (
            PANEL_X + 270,
            580
        ),
        0.44,
        LIGHT_GRAY,
        1
    )

    draw_text(
        canvas,
        f"{fps:.1f}",
        (
            PANEL_X + 325,
            580
        ),
        0.46,
        WHITE,
        2
    )

    # ========================================================
    # FOOTER
    # ========================================================

    footer_y = (
        HEADER_HEIGHT
        +
        CONTENT_HEIGHT
    )

    cv2.rectangle(
        canvas,
        (
            0,
            footer_y
        ),
        (
            UI_WIDTH,
            UI_HEIGHT
        ),
        PANEL_DARK,
        -1
    )

    # --------------------------------------------------------
    # Buttons
    # --------------------------------------------------------

    draw_button(
        canvas,
        BUTTON_ONOFF,
        (
            "SYSTEM ON"
            if inspection_enabled
            else
            "SYSTEM OFF"
        ),
        GREEN
        if inspection_enabled
        else RED
    )

    draw_button(
        canvas,
        BUTTON_RESET,
        "RESET",
        GRAY
    )

    draw_button(
        canvas,
        BUTTON_BACKGROUND,
        "BACKGROUND",
        GRAY
    )

    # --------------------------------------------------------
    # Footer information
    # --------------------------------------------------------

    draw_text(
        canvas,
        "F",
        (
            25,
            footer_y + 30
        ),
        0.48,
        YELLOW,
        2
    )

    draw_text(
        canvas,
        "ON / OFF",
        (
            43,
            footer_y + 30
        ),
        0.42,
        GRAY,
        1
    )

    draw_text(
        canvas,
        "R",
        (
            120,
            footer_y + 30
        ),
        0.48,
        YELLOW,
        2
    )

    draw_text(
        canvas,
        "RESET",
        (
            138,
            footer_y + 30
        ),
        0.42,
        GRAY,
        1
    )

    draw_text(
        canvas,
        "B",
        (
            215,
            footer_y + 30
        ),
        0.48,
        YELLOW,
        2
    )

    draw_text(
        canvas,
        "BACKGROUND",
        (
            233,
            footer_y + 30
        ),
        0.42,
        GRAY,
        1
    )

    draw_text(
        canvas,
        "Q",
        (
            340,
            footer_y + 30
        ),
        0.48,
        YELLOW,
        2
    )

    draw_text(
        canvas,
        "EXIT",
        (
            358,
            footer_y + 30
        ),
        0.42,
        GRAY,
        1
    )

    # --------------------------------------------------------
    # Model information
    # --------------------------------------------------------

    draw_text(
        canvas,
        "MODEL: YOLO11n CLASSIFICATION",
        (
            25,
            footer_y + 68
        ),
        0.38,
        GRAY,
        1
    )

    draw_text(
        canvas,
        "CONFIDENCE: 90%",
        (
            330,
            footer_y + 68
        ),
        0.38,
        GRAY,
        1
    )

    draw_text(
        canvas,
        "ROI: 80,29 - 545,467",
        (
            500,
            footer_y + 68
        ),
        0.38,
        GRAY,
        1
    )

    return canvas


# ============================================================
# MOUSE CALLBACK
# ============================================================

def mouse_callback(
    event,
    x,
    y,
    flags,
    userdata
):

    global inspection_enabled

    global state

    global presence_counter

    global leave_counter

    if event != cv2.EVENT_LBUTTONDOWN:

        return

    # ========================================================
    # SYSTEM ON / OFF
    # ========================================================

    if (
        BUTTON_ONOFF[0]
        <= x
        <= BUTTON_ONOFF[2]
        and
        BUTTON_ONOFF[1]
        <= y
        <= BUTTON_ONOFF[3]
    ):

        inspection_enabled = (
            not inspection_enabled
        )

        state = "WAITING"

        presence_counter = 0

        leave_counter = 0

        print(
            "\nInspection:",
            (
                "ON"
                if inspection_enabled
                else "OFF"
            )
        )

        return

    # ========================================================
    # RESET
    # ========================================================

    if (
        BUTTON_RESET[0]
        <= x
        <= BUTTON_RESET[2]
        and
        BUTTON_RESET[1]
        <= y
        <= BUTTON_RESET[3]
    ):

        reset_counters()

        return

    # ========================================================
    # BACKGROUND
    # ========================================================

    if (
        BUTTON_BACKGROUND[0]
        <= x
        <= BUTTON_BACKGROUND[2]
        and
        BUTTON_BACKGROUND[1]
        <= y
        <= BUTTON_BACKGROUND[3]
    ):

        userdata[
            "set_background"
        ] = True

        return


# ============================================================
# MAIN
# ============================================================

def main():

    # ========================================================
    # GLOBALS
    # ========================================================

    global inspection_enabled

    global state

    global system_state

    global presence_counter

    global leave_counter

    global current_presence

    global part_count

    global good_count

    global flipped_count

    global unknown_count

    global fps

    global fps_counter

    global fps_start

    global background_gray

    # ========================================================
    # CHECK MODEL
    # ========================================================

    if not MODEL_PATH.exists():

        print()
        print(
            "======================================"
        )
        print(
            "ERROR: MODEL NOT FOUND"
        )
        print(
            "======================================"
        )
        print()
        print(
            MODEL_PATH
        )
        print()

        return

    # ========================================================
    # LOAD MODEL
    # ========================================================

    print()

    print(
        "Loading FRONT/BACK model..."
    )

    model = YOLO(
        str(MODEL_PATH)
    )

    print(
        "Model loaded successfully."
    )

    # ========================================================
    # CSV
    # ========================================================

    create_log_file()

    # ========================================================
    # CAMERA
    # ========================================================

    cap = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW
    )

    if not cap.isOpened():

        print()
        print(
            "ERROR: Camera could not be opened."
        )
        print()

        return

    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        FRAME_WIDTH
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        FRAME_HEIGHT
    )

    cap.set(
        cv2.CAP_PROP_FPS,
        FPS_TARGET
    )

    cap.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(
            *"MJPG"
        )
    )

    actual_width = int(
        cap.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    actual_height = int(
        cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    actual_fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    print()

    print(
        "Camera opened."
    )

    print(
        f"Resolution: "
        f"{actual_width} x "
        f"{actual_height}"
    )

    print(
        f"Camera FPS: "
        f"{actual_fps:.1f}"
    )

    print()

    # ========================================================
    # WINDOW
    # ========================================================

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_AUTOSIZE
    )

    mouse_data = {
        "set_background": False
    }

    cv2.setMouseCallback(
        WINDOW_NAME,
        mouse_callback,
        mouse_data
    )

    # ========================================================
    # STARTUP
    # ========================================================

    print(
        "=" * 65
    )

    print(
        "PLASTIC LID INSPECTION SYSTEM"
    )

    print(
        "=" * 65
    )

    print()

    print(
        "Keep conveyor EMPTY."
    )

    print(
        "Capturing background..."
    )

    print()

    # ========================================================
    # CAPTURE BACKGROUND
    # ========================================================

    background_frames = []

    for _ in range(30):

        ret, frame = cap.read()

        if not ret:

            continue

        roi_frame = frame[
            ROI_Y1:ROI_Y2,
            ROI_X1:ROI_X2
        ]

        if roi_frame.size == 0:

            continue

        gray = cv2.cvtColor(
            roi_frame,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        background_frames.append(
            gray
        )

        time.sleep(
            0.01
        )

    if background_frames:

        background_gray = (
            np.median(
                np.stack(
                    background_frames
                ),
                axis=0
            )
            .astype(
                np.uint8
            )
        )

        print(
            "Background captured."
        )

    else:

        print(
            "WARNING: Background capture failed."
        )

        print(
            "Press B with conveyor empty."
        )

    print()

    print(
        "System READY."
    )

    print()

    # ========================================================
    # MAIN LOOP
    # ========================================================

    while True:

        ret, frame = cap.read()

        if not ret:

            continue

        # ====================================================
        # FPS
        # ====================================================

        fps_counter += 1

        elapsed = (
            time.perf_counter()
            -
            fps_start
        )

        if elapsed >= 1.0:

            fps = (
                fps_counter
                /
                elapsed
            )

            fps_counter = 0

            fps_start = (
                time.perf_counter()
            )

        # ====================================================
        # KEYBOARD
        # ====================================================

        key = cv2.waitKey(
            1
        ) & 0xFF

        # ----------------------------------------------------
        # EXIT
        # ----------------------------------------------------

        if key in [
            ord("q"),
            ord("Q"),
            27
        ]:

            break

        # ----------------------------------------------------
        # ON / OFF
        # ----------------------------------------------------

        elif key in [
            ord("f"),
            ord("F")
        ]:

            inspection_enabled = (
                not inspection_enabled
            )

            state = "WAITING"

            presence_counter = 0

            leave_counter = 0

            print(
                "\nInspection:",
                (
                    "ON"
                    if inspection_enabled
                    else "OFF"
                )
            )

        # ----------------------------------------------------
        # RESET
        # ----------------------------------------------------

        elif key in [
            ord("r"),
            ord("R")
        ]:

            reset_counters()

        # ----------------------------------------------------
        # BACKGROUND
        # ----------------------------------------------------

        elif key in [
            ord("b"),
            ord("B")
        ]:

            set_background(
                frame
            )

        # ====================================================
        # MOUSE BACKGROUND
        # ====================================================

        if mouse_data[
            "set_background"
        ]:

            set_background(
                frame
            )

            mouse_data[
                "set_background"
            ] = False

        # ====================================================
        # SYSTEM OFF
        # ====================================================

        if not inspection_enabled:

            system_state = (
                "SYSTEM OFF"
            )

            state = "WAITING"

            presence_counter = 0

            leave_counter = 0

            current_presence = False

        # ====================================================
        # SYSTEM ON
        # ====================================================

        else:

            # ------------------------------------------------
            # Presence
            # ------------------------------------------------

            current_presence = (
                detect_part_presence(
                    frame
                )
            )

            # =================================================
            # WAITING
            # =================================================

            if state == "WAITING":

                system_state = (
                    "WAITING FOR PART"
                )

                if current_presence:

                    presence_counter += 1

                else:

                    presence_counter = 0

                # --------------------------------------------
                # Stable part
                # --------------------------------------------

                if (
                    presence_counter
                    >=
                    PRESENCE_STABLE_FRAMES
                ):

                    state = (
                        "INSPECTING"
                    )

                    system_state = (
                        "INSPECTING PART"
                    )

            # =================================================
            # INSPECTING: classify once and begin collecting ovality frames
            # =================================================

            elif state == "INSPECTING":

                system_state = "INSPECTING PART"
                pending_orientation, pending_confidence, pending_inference_ms = inspect_part(model, frame)
                ovality_capture_frames = [frame.copy()]
                state = "WAIT_LEAVE"
                leave_counter = 0

            # =================================================
            # WAIT LEAVE: capture the same lid through its pass
            # =================================================

            elif state == "WAIT_LEAVE":

                system_state = "CAPTURING OVALITY / WAITING FOR GAP"
                ovality_capture_frames.append(frame.copy())

                if not current_presence:
                    leave_counter += 1
                else:
                    leave_counter = 0

                if leave_counter >= LEAVE_STABLE_FRAMES:
                    # Remove the trailing empty-gap frames before analyzing.
                    if leave_counter and len(ovality_capture_frames) >= leave_counter:
                        frames_for_part = ovality_capture_frames[:-leave_counter]
                    else:
                        frames_for_part = list(ovality_capture_frames)

                    ovality_result, ovality_median, ovality_p90, ovality_spread, valid_measurements, ovality_reason = analyze_ovality_frames(frames_for_part)
                    orientation = pending_orientation

                    if orientation == "FRONT" and pending_confidence >= CONFIDENCE_THRESHOLD and ovality_result == "GOOD":
                        final_result = "GOOD"
                        part_count += 1
                        good_count += 1
                    elif orientation == "BACK" and pending_confidence >= CONFIDENCE_THRESHOLD and ovality_result == "GOOD":
                        final_result = "FLIPPED"
                        part_count += 1
                        flipped_count += 1
                    elif ovality_result == "NOT GOOD":
                        final_result = "OVALITY REJECT"
                        part_count += 1
                        # Existing dashboard counters distinguish good and flipped only.
                    else:
                        final_result = "UNKNOWN"

                    combined_reason = f"orientation={orientation}; ovality={ovality_result}; {ovality_reason}; valid_measurements={valid_measurements}; spread={ovality_spread if ovality_spread is not None else 'n/a'}"
                    print("\n" + "=" * 58)
                    print(f"PART RESULT       : {final_result}")
                    print(f"FRONT/BACK        : {orientation} ({pending_confidence:.3f})")
                    print(f"OVALITY           : {ovality_result}")
                    print(f"OVALITY MEDIAN    : {ovality_median if ovality_median is not None else 'n/a'}")
                    print(f"OVALITY P90       : {ovality_p90 if ovality_p90 is not None else 'n/a'}")
                    print(f"VALID MEASUREMENTS: {valid_measurements}/{len(frames_for_part)}")
                    print(f"REASON            : {combined_reason}")
                    print("=" * 58)

                    append_combined_log(part_count, orientation, pending_confidence, ovality_result, ovality_median, ovality_p90, final_result, combined_reason)

                    # Keep the dashboard's last-result fields synchronized.
                    last_result = final_result
                    last_class = orientation
                    last_confidence = pending_confidence
                    last_inference_ms = pending_inference_ms

                    state = "WAITING"
                    presence_counter = 0
                    leave_counter = 0
                    ovality_capture_frames = []
                    pending_orientation = "UNKNOWN"
                    pending_confidence = 0.0
                    pending_inference_ms = 0.0

            # =================================================
            # SAFETY
            # =================================================

            else:

                state = "WAITING"

                presence_counter = 0

                leave_counter = 0

        # ====================================================
        # DRAW UI
        # ====================================================

        dashboard = draw_dashboard(
            frame
        )

        # ====================================================
        # SHOW
        # ====================================================

        cv2.imshow(
            WINDOW_NAME,
            dashboard
        )

    # ========================================================
    # CLEANUP
    # ========================================================

    cap.release()

    cv2.destroyAllWindows()

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print()

    print(
        "=" * 65
    )

    print(
        "INSPECTION SESSION ENDED"
    )

    print(
        "=" * 65
    )

    print(
        f"Total Parts : {part_count}"
    )

    print(
        f"GOOD        : {good_count}"
    )

    print(
        f"FLIPPED     : {flipped_count}"
    )

    print(
        f"UNKNOWN     : {unknown_count}"
    )

    print(
        f"Average Time: "
        f"{average_inference_ms:.2f} ms"
    )

    print(
        f"CSV Log     : "
        f"{LOG_FILE}"
    )

    print(
        "=" * 65
    )


# ============================================================
# START
# ============================================================

if __name__ == "__main__":

    main()