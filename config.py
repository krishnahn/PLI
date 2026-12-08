from pathlib import Path

# ============================================================
# PROJECT
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent

# ============================================================
# CAMERA
# ============================================================
CAMERA_INDEX = 0
CAM_WIDTH = 1920
CAM_HEIGHT = 1080
CAM_FPS = 30
CAMERA_FOURCC = "MJPG"

# ============================================================
# TRIGGER / DETECTION ROI
#
# ROI is drawn once by the user with the mouse and saved to
# roi_config.json. The same fixed ROI is reused on every run.
# ============================================================
ROI_CONFIG_PATH = PROJECT_ROOT / "roi_config.json"

# Minimum percentage retained for compatibility.
TRIGGER_MIN_INSIDE_RATIO = 1.00

# Lid must have this much clearance from every ROI boundary.
# Touching the ROI line is NOT accepted.
TRIGGER_EDGE_CLEARANCE_PX = 5

# ============================================================
# LID DETECTION
# Adaptive brightness + shape detector for the translucent lid.
# ============================================================
EXPECTED_LID_DIAMETER_PX = 1000
DIAMETER_TOLERANCE = 0.30
MIN_CONTOUR_AREA = 15000
BRIGHT_PERCENTILE = 82
MORPH_CLOSE_SIZE = 11
MORPH_CLOSE_ITERATIONS = 2
MORPH_OPEN_SIZE = 5
MORPH_OPEN_ITERATIONS = 1
MIN_ASPECT_RATIO = 0.82
MAX_ASPECT_RATIO = 1.18
MIN_LID_SCORE = 0.62

# Extra margin added around the manually drawn ROI.
ROI_DRAW_MARGIN_PX = 30

# ============================================================
# DATASET
# ============================================================
RAW_FRONT_DIR = PROJECT_ROOT / "dataset" / "raw" / "front"
RAW_BACK_DIR = PROJECT_ROOT / "dataset" / "raw" / "back"

JPEG_QUALITY = 97
DUPLICATE_HASH_DISTANCE = 5

# ============================================================
# INSPECTION
# ============================================================
# Crop around the detected lid with this margin before sending
# to the FRONT/BACK model and ovality inspection.
INSPECTION_CROP_MARGIN = 25

# A physical lid is inspected ONCE, then the system waits until
# it leaves the trigger ROI before allowing another trigger.
REQUIRE_LID_LEAVE_BEFORE_NEXT_TRIGGER = True

# ============================================================
# OVALITY
#
# These are starting values only. Final tolerance must be
# calibrated from real good/defective lids.
# ============================================================
OVALITY_RATIO_LIMIT = 1.010
OVALITY_RADIAL_DEVIATION_LIMIT_PX = 8.0

# ============================================================
# FRONT/BACK MODEL
# ============================================================
MODEL_PATH = PROJECT_ROOT / "models" / "front_back" / "front_back.onnx"
MODEL_INPUT_SIZE = 224

CLASS_NAMES = ["front", "back"]
MODEL_CONFIDENCE_THRESHOLD = 0.80

# ============================================================
# DISPLAY
# Camera and saved images remain 1920x1080.
# Only the OpenCV preview window is resized.
# ============================================================
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720
