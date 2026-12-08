"""Plastic Lid Inspection - Camera Test"""
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import cv2
from config import CAMERA_INDEX, CAM_WIDTH, CAM_HEIGHT, CAM_FPS

def main():
    print("=" * 60)
    print(" PLASTIC LID INSPECTION - CAMERA TEST")
    print("=" * 60)
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Camera index : {CAMERA_INDEX}")
    print(f"Resolution   : {CAM_WIDTH} x {CAM_HEIGHT}")
    print(f"Target FPS   : {CAM_FPS}")
    print("\nControls: Q/ESC = Exit | S = Save current frame\n")

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera index {CAMERA_INDEX}. "
            "Check USB connection, Windows camera permissions, "
            "and whether another application is using the camera."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAM_FPS)

    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print("Camera opened successfully.")
    print(f"Actual resolution: {actual_width} x {actual_height}")
    print(f"Reported FPS     : {actual_fps:.1f}\n")

    window_name = "Plastic Lid Inspection - Camera Test"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)
    save_counter = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Failed to read camera frame.")
                continue

            display = frame.copy()
            cv2.putText(display, f"Resolution: {actual_width}x{actual_height}",
                        (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2, cv2.LINE_AA)
            cv2.putText(display, f"FPS: {actual_fps:.1f}",
                        (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2, cv2.LINE_AA)
            cv2.putText(display, "Q/ESC: Exit | S: Save Frame",
                        (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)
            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                save_counter += 1
                filename = PROJECT_ROOT / f"camera_test_{save_counter:04d}.jpg"
                cv2.imwrite(str(filename), frame)
                print(f"Saved: {filename}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
