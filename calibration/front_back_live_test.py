import cv2
import time
import sys
from pathlib import Path

from ultralytics import YOLO


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)

# Make sure project root is available
sys.path.insert(
    0,
    str(PROJECT_ROOT)
)


# ============================================================
# MODEL
# ============================================================

MODEL_PATH = (
    PROJECT_ROOT /
    "models" /
    "front_back-4" /
    "weights" /
    "best.pt"
)


# ============================================================
# ROI
# ============================================================
#
# Existing inspection ROI.
# Do NOT change this unless you intentionally want to
# change the inspection area.
# ============================================================

ROI = (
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
# MODEL SETTINGS
# ============================================================

IMG_SIZE = 224

CONFIDENCE_THRESHOLD = 0.80

# Run classification every N frames.
# 1 = every frame
# 2 = every second frame
# 3 = every third frame
#
# For testing, every frame is preferred.
# ============================================================

DETECTION_INTERVAL = 1


# ============================================================
# DISPLAY
# ============================================================

DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720


# ============================================================
# COLORS
# ============================================================

GREEN = (
    0,
    255,
    0
)

RED = (
    0,
    0,
    255
)

BLUE = (
    255,
    0,
    0
)

WHITE = (
    255,
    255,
    255
)

YELLOW = (
    0,
    255,
    255
)


# ============================================================
# DRAW ROI
# ============================================================

def draw_roi(
    frame,
    roi
):

    x1, y1, x2, y2 = roi

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        BLUE,
        2
    )


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print()
    print(
        "=============================================="
    )

    print(
        "Loading FRONT/BACK model..."
    )

    print(
        f"Model: {MODEL_PATH}"
    )

    print(
        "=============================================="
    )

    if not MODEL_PATH.exists():

        print()
        print(
            "ERROR: Model file not found!"
        )

        print(
            MODEL_PATH
        )

        print()

        return None

    try:

        model = YOLO(
            str(MODEL_PATH)
        )

        print()
        print(
            "MODEL LOADED SUCCESSFULLY"
        )

        print(
            f"Classes: {model.names}"
        )

        print()

        return model

    except Exception as e:

        print()
        print(
            "ERROR loading model:"
        )

        print(
            e
        )

        print()

        return None


# ============================================================
# CLASSIFY LID
# ============================================================

def classify_lid(
    model,
    frame,
    roi
):

    x1, y1, x2, y2 = roi

    # --------------------------------------------------------
    # Crop ROI
    # --------------------------------------------------------

    crop = frame[
        y1:y2,
        x1:x2
    ]

    if crop.size == 0:

        return None

    # --------------------------------------------------------
    # Classification
    # --------------------------------------------------------

    try:

        results = model.predict(
            source=crop,
            imgsz=IMG_SIZE,
            conf=CONFIDENCE_THRESHOLD,
            verbose=False
        )

    except Exception as e:

        print(
            f"Prediction error: {e}"
        )

        return None

    if not results:

        return None

    result = results[0]

    # --------------------------------------------------------
    # Classification result
    # --------------------------------------------------------

    if result.probs is None:

        return None

    probs = result.probs

    # Top-1 class
    class_id = int(
        probs.top1
    )

    confidence = float(
        probs.top1conf
    )

    class_name = model.names[
        class_id
    ]

    class_name = str(
        class_name
    ).lower().strip()

    # --------------------------------------------------------
    # Normalize class names
    # --------------------------------------------------------

    if class_name in (
        "front",
        "front_side",
        "front-side"
    ):

        label = "FRONT"

    elif class_name in (
        "back",
        "back_side",
        "back-side",
        "flipped"
    ):

        label = "BACK"

    else:

        label = class_name.upper()

    # --------------------------------------------------------
    # FINAL TEST DECISION
    # --------------------------------------------------------

    if confidence >= CONFIDENCE_THRESHOLD:

        if label == "FRONT":

            decision = "GOOD"

        elif label == "BACK":

            decision = "FLIPPED"

        else:

            decision = "UNKNOWN"

    else:

        decision = "LOW CONFIDENCE"

    return {
        "class": label,
        "confidence": confidence,
        "decision": decision
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print(
        "======================================================"
    )

    print(
        "       PLASTIC LID FRONT / BACK TEST"
    )

    print(
        "======================================================"
    )

    print()

    print(
        "FRONT -> GOOD"
    )

    print(
        "BACK  -> FLIPPED"
    )

    print()

    print(
        f"ROI: {ROI}"
    )

    print(
        f"Confidence threshold: "
        f"{CONFIDENCE_THRESHOLD:.2f}"
    )

    print()

    print(
        "Controls:"
    )

    print(
        "Q / ESC = Exit"
    )

    print()

    # ========================================================
    # MODEL
    # ========================================================

    model = load_model()

    if model is None:

        return

    # ========================================================
    # CAMERA
    # ========================================================

    print(
        "Opening camera..."
    )

    cap = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW
    )

    if not cap.isOpened():

        print(
            "ERROR: Cannot open camera."
        )

        return

    # ========================================================
    # CAMERA SETTINGS
    # ========================================================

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
        f"Camera: "
        f"{actual_width} x "
        f"{actual_height} @ "
        f"{actual_fps:.1f} FPS"
    )

    print()

    # ========================================================
    # RESULT MEMORY
    # ========================================================

    last_class = "WAITING"

    last_confidence = 0.0

    last_decision = "WAITING"

    # ========================================================
    # FPS
    # ========================================================

    frame_count = 0

    fps_start = time.time()

    display_fps = 0.0

    # ========================================================
    # LOOP
    # ========================================================

    while True:

        ret, frame = cap.read()

        if not ret:

            continue

        frame_count += 1

        # ====================================================
        # CLASSIFICATION
        # ====================================================

        if (
            frame_count %
            DETECTION_INTERVAL
            == 0
        ):

            result = classify_lid(
                model,
                frame,
                ROI
            )

            if result is not None:

                last_class = result[
                    "class"
                ]

                last_confidence = result[
                    "confidence"
                ]

                last_decision = result[
                    "decision"
                ]

        # ====================================================
        # DISPLAY
        # ====================================================

        display = frame.copy()

        # ====================================================
        # ROI
        # ====================================================

        draw_roi(
            display,
            ROI
        )

        # ====================================================
        # RESULT COLOR
        # ====================================================

        if last_decision == "GOOD":

            status_color = GREEN

        elif last_decision == "FLIPPED":

            status_color = RED

        elif last_decision == "LOW CONFIDENCE":

            status_color = YELLOW

        else:

            status_color = WHITE

        # ====================================================
        # MAIN STATUS
        # ====================================================

        if last_decision == "GOOD":

            status_text = "GOOD"

        elif last_decision == "FLIPPED":

            status_text = "FLIPPED"

        else:

            status_text = last_decision

        cv2.putText(
            display,
            status_text,
            (25, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            status_color,
            3,
            cv2.LINE_AA
        )

        # ====================================================
        # CLASS
        # ====================================================

        cv2.putText(
            display,
            (
                f"CLASS: "
                f"{last_class}"
            ),
            (25, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            WHITE,
            2,
            cv2.LINE_AA
        )

        # ====================================================
        # CONFIDENCE
        # ====================================================

        cv2.putText(
            display,
            (
                f"CONFIDENCE: "
                f"{last_confidence * 100:.2f}%"
            ),
            (25, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            WHITE,
            2,
            cv2.LINE_AA
        )

        # ====================================================
        # MODEL
        # ====================================================

        cv2.putText(
            display,
            "MODEL: YOLO11n FRONT/BACK",
            (25, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            WHITE,
            2,
            cv2.LINE_AA
        )

        # ====================================================
        # ROI INFO
        # ====================================================

        cv2.putText(
            display,
            (
                f"ROI: "
                f"{ROI[0]},{ROI[1]} - "
                f"{ROI[2]},{ROI[3]}"
            ),
            (25, 215),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            WHITE,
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

            display_fps = (
                frame_count /
                elapsed
            )

            frame_count = 0

            fps_start = time.time()

        cv2.putText(
            display,
            (
                f"FPS: "
                f"{display_fps:.1f}"
            ),
            (25, 250),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            WHITE,
            2,
            cv2.LINE_AA
        )

        # ====================================================
        # DISPLAY RESIZE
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
            "Plastic Lid - FRONT / BACK Test",
            display
        )

        # ====================================================
        # KEYBOARD
        # ====================================================

        key = (
            cv2.waitKey(1)
            &
            0xFF
        )

        if key in (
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
        "Test closed."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()