"""Capture FRONT/BACK plastic-lid classification images at 640x480.

Run from the plastic_lid_inspection project root:
    python training\\capture_dataset_final.py

Keys:
    F = select FRONT class
    B = select BACK class
    S or SPACE = save current frame to selected class
    Q or ESC = quit
"""
from pathlib import Path
from datetime import datetime
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "dataset" / "raw"
FRONT_DIR = RAW_DIR / "front"
BACK_DIR = RAW_DIR / "back"
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FPS = 30


def image_count(folder: Path) -> int:
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sum(1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in extensions)


def main():
    FRONT_DIR.mkdir(parents=True, exist_ok=True)
    BACK_DIR.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {CAMERA_INDEX}. Check camera connection/index.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    selected_class = "front"
    print("Plastic Lid Dataset Capture")
    print("F=FRONT | B=BACK | S/SPACE=Save | Q/ESC=Quit")
    print(f"Saving FRONT images to: {FRONT_DIR}")
    print(f"Saving BACK images to : {BACK_DIR}")
    print("Keep one lid stationary, clearly visible, and correctly labelled before saving.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Camera frame read failed. Check camera connection.")
                break

            # Ensure saved images use the requested consistent 640x480 dimensions.
            if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
                frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)

            target_dir = FRONT_DIR if selected_class == "front" else BACK_DIR
            front_count = image_count(FRONT_DIR)
            back_count = image_count(BACK_DIR)

            display = frame.copy()
            cv2.rectangle(display, (8, 8), (632, 108), (25, 25, 25), -1)
            cv2.putText(display, f"SELECTED CLASS: {selected_class.upper()}", (20, 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (80, 255, 80) if selected_class == "front" else (0, 190, 255), 2)
            cv2.putText(display, f"FRONT images: {front_count}    BACK images: {back_count}", (20, 62),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
            cv2.putText(display, "F=Front  B=Back  S/SPACE=Save  Q=Quit", (20, 91),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
            cv2.imshow("Plastic Lid Dataset Capture - 640x480", display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):
                break
            elif key in (ord('f'), ord('F')):
                selected_class = "front"
            elif key in (ord('b'), ord('B')):
                selected_class = "back"
            elif key in (ord('s'), ord('S'), 32):
                target_dir = FRONT_DIR if selected_class == "front" else BACK_DIR
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                filename = f"{selected_class}_{timestamp}.jpg"
                output_path = target_dir / filename
                if cv2.imwrite(str(output_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                    print(f"Saved {selected_class.upper()}: {output_path.name}")
                else:
                    print(f"ERROR: Could not save image to {output_path}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("Capture finished.")
    print(f"FRONT images: {image_count(FRONT_DIR)}")
    print(f"BACK images : {image_count(BACK_DIR)}")


if __name__ == "__main__":
    main()
