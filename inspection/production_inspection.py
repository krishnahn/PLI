import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from config import DISPLAY_WIDTH, DISPLAY_HEIGHT

from config import (
    CAMERA_INDEX,
    CAM_WIDTH,
    CAM_HEIGHT,
    CAM_FPS,
    CAMERA_FOURCC,
    ROI_CONFIG_PATH,
    ROI_DRAW_MARGIN_PX,
    TRIGGER_MIN_INSIDE_RATIO,
    TRIGGER_EDGE_CLEARANCE_PX,
    MIN_CONTOUR_AREA,
    EXPECTED_LID_DIAMETER_PX,
    DIAMETER_TOLERANCE,
    BRIGHT_PERCENTILE,
    MORPH_CLOSE_SIZE,
    MORPH_CLOSE_ITERATIONS,
    MORPH_OPEN_SIZE,
    MORPH_OPEN_ITERATIONS,
    MIN_ASPECT_RATIO,
    MAX_ASPECT_RATIO,
    MIN_LID_SCORE,
    INSPECTION_CROP_MARGIN,
    MODEL_PATH,
    MODEL_INPUT_SIZE,
    CLASS_NAMES,
    MODEL_CONFIDENCE_THRESHOLD,
    OVALITY_RATIO_LIMIT,
    OVALITY_RADIAL_DEVIATION_LIMIT_PX,
)

from camera.camera_stream import CameraStream
from vision.lid_detector import detect_lid, is_triggered
from vision.roi import crop_box, load_roi, select_and_save_roi, xywh_to_xyxy
from inspection.state_machine import (
    LidInspectionStateMachine,
    State,
)
from inspection.front_back_model import FrontBackClassifier
from inspection.ovality import inspect_ovality
from inspection.decision import final_decision


def main():
    print("=" * 72)
    print("PLASTIC LID PRODUCTION INSPECTION - ROI TRIGGER")
    print("=" * 72)

    cam = CameraStream(
        CAMERA_INDEX,
        CAM_WIDTH,
        CAM_HEIGHT,
        CAM_FPS,
        CAMERA_FOURCC,
    ).start()

    # Load the same fixed ROI created during setup.
    roi_xywh = load_roi(ROI_CONFIG_PATH)

    if roi_xywh is None:
        first_frame = cam.get_frame()

        if first_frame is None:
            cam.stop()
            raise RuntimeError("No camera frame available for ROI setup.")

        roi_xywh = select_and_save_roi(
            first_frame,
            ROI_CONFIG_PATH,
    ROI_DRAW_MARGIN_PX,
        )

        if roi_xywh is None:
            cam.stop()
            print("[ROI] Setup cancelled.")
            return

    detection_roi = xywh_to_xyxy(roi_xywh)

    print(f"[ROI] LOCKED: {detection_roi}")

    classifier = FrontBackClassifier(
        MODEL_PATH,
        MODEL_INPUT_SIZE,
        CLASS_NAMES,
        MODEL_CONFIDENCE_THRESHOLD,
    )

    state = LidInspectionStateMachine()

    if not classifier.available():
        print()
        print("[WARNING] FRONT/BACK ONNX model is not available yet.")
        print(f"Expected model: {MODEL_PATH}")
        print("The production loop will show MODEL_NOT_AVAILABLE.")
        print()

    last_result = "WAITING"

    try:
        while True:
            frame = cam.get_frame()

            if frame is None:
                continue

            display = frame.copy()

            detection = detect_lid(
                frame,
                ROI_CONFIG_PATH,
    ROI_DRAW_MARGIN_PX,
                MIN_CONTOUR_AREA,
                EXPECTED_LID_DIAMETER_PX,
                DIAMETER_TOLERANCE,
    BRIGHT_PERCENTILE,
    MORPH_CLOSE_SIZE,
    MORPH_CLOSE_ITERATIONS,
    MORPH_OPEN_SIZE,
    MORPH_OPEN_ITERATIONS,
    MIN_ASPECT_RATIO,
    MAX_ASPECT_RATIO,
    MIN_LID_SCORE,
            )

            triggered = is_triggered(
                detection,
                ROI_CONFIG_PATH,
    ROI_DRAW_MARGIN_PX,
                TRIGGER_MIN_INSIDE_RATIO,
    TRIGGER_EDGE_CLEARANCE_PX,
            )

            x1, y1, x2, y2 = detection_roi

            roi_color = (
                (0, 255, 0)
                if triggered
                else (255, 180, 0)
            )

            cv2.rectangle(
                display,
                (x1, y1),
                (x2, y2),
                roi_color,
                3,
            )

            # ------------------------------------------------
            # WAIT FOR LID
            # ------------------------------------------------
            if (
                state.state == State.WAIT_FOR_LID
                and triggered
            ):
                state.trigger()

                # Freeze ONE frame for the inspection.
                inspection_frame = frame.copy()

                crop = crop_box(
                    inspection_frame,
                    detection["bbox"],
                    INSPECTION_CROP_MARGIN,
                )

                if crop is None:
                    last_result = "DEFECT - INVALID CROP"
                    state.set_result(last_result)
                else:
                    # FRONT/BACK model
                    fb = classifier.predict(crop)

                    # Classical ovality CV
                    oval = inspect_ovality(
                        crop,
                        OVALITY_RATIO_LIMIT,
                        OVALITY_RADIAL_DEVIATION_LIMIT_PX,
                    )

                    front_back = fb["label"]

                    # Model unavailable/uncertain is never GOOD.
                    ovality_ok = bool(
                        oval.get("ok", False)
                    )

                    if front_back in ("front", "back"):
                        result = final_decision(
                            front_back,
                            ovality_ok,
                        )
                    else:
                        result = "DEFECT"

                    last_result = result

                    print()
                    print("=" * 50)
                    print("NEW LID INSPECTION")
                    print(f"FRONT/BACK : {front_back}")
                    print(
                        f"CONFIDENCE : "
                        f"{fb.get('confidence', 0.0):.3f}"
                    )
                    print(
                        f"OVALITY OK : {ovality_ok}"
                    )
                    print(
                        f"OVAL RATIO : "
                        f"{oval.get('ellipse_ratio', 0.0):.4f}"
                    )
                    print(
                        f"RADIAL DEV : "
                        f"{oval.get('radial_deviation_px', 0.0):.2f}px"
                    )
                    print(f"FINAL      : {result}")
                    print("=" * 50)

                    state.set_result(result)

            # ------------------------------------------------
            # WAIT UNTIL THE PHYSICAL LID LEAVES THE ROI
            # ------------------------------------------------
            elif state.state == State.WAIT_FOR_LID_LEAVE:
                state.update(triggered)

            # Only the fixed inspection ROI is displayed.

            cv2.putText(
                display,
                f"STATE: {state.state.name}",
                (40, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                display,
                f"RESULT: {last_result}",
                (40, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0)
                if last_result == "GOOD"
                else (0, 0, 255),
                2,
            )

            cv2.putText(
                display,
                "ROI TRIGGER -> ONE INSPECTION -> WAIT FOR LID LEAVE",
                (40, CAM_HEIGHT - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )

            preview = cv2.resize(
                display,
                (DISPLAY_WIDTH, DISPLAY_HEIGHT),
                interpolation=cv2.INTER_AREA,
            )

            cv2.imshow(
                "Plastic Lid Production Inspection",
                preview,
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("r"), ord("R")):
                print("[ROI] Redraw requested.")
                current = cam.get_frame()

                if current is not None:
                    new_roi = select_and_save_roi(
                        current,
                        ROI_CONFIG_PATH,
    ROI_DRAW_MARGIN_PX,
                    )

                    if new_roi is not None:
                        roi_xywh = new_roi
                        detection_roi = xywh_to_xyxy(
                            roi_xywh
                        )
                        state.reset()
                        last_result = "WAITING"
                        print(
                            f"[ROI] LOCKED: {detection_roi}"
                        )
                continue

            if key in (27, ord("q"), ord("Q")):
                break

    finally:
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
