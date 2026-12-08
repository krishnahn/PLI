import cv2
import threading
import time


class CameraStream:
    """Threaded camera reader. Saving and inference never block frame acquisition."""

    def __init__(self, index, width, height, fps, fourcc="MJPG"):
        self.index = index
        self.width = width
        self.height = height
        self.fps = fps
        self.fourcc = fourcc

        self.cap = None
        self.lock = threading.Lock()
        self.latest_frame = None

        self.running = False
        self.thread = None

        self.total_frames = 0
        self.read_errors = 0
        self.black_frames = 0

    def start(self):
        self.cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)

        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera index {self.index}")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        self.cap.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*self.fourcc),
        )
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        for _ in range(10):
            ok, frame = self.cap.read()
            if ok and frame is not None:
                with self.lock:
                    self.latest_frame = frame.copy()
                break
            time.sleep(0.01)

        if self.latest_frame is None:
            self.cap.release()
            raise RuntimeError("Camera opened but no valid frame was received.")

        self.running = True
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()
        return self

    def _reader(self):
        while self.running:
            ok, frame = self.cap.read()

            if not ok or frame is None:
                self.read_errors += 1
                time.sleep(0.002)
                continue

            self.total_frames += 1

            if frame.mean() < 3:
                self.black_frames += 1

            with self.lock:
                self.latest_frame = frame

    def get_frame(self):
        with self.lock:
            if self.latest_frame is None:
                return None
            return self.latest_frame.copy()

    def stop(self):
        self.running = False

        if self.thread is not None:
            self.thread.join(timeout=1.0)

        if self.cap is not None:
            self.cap.release()
            self.cap = None
