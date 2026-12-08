from pathlib import Path
from ultralytics import YOLO

# Save this file in: plastic_lid_inspection/training/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
BASE_MODEL = PROJECT_ROOT / "yolo11n-cls.pt"
MODELS_DIR = PROJECT_ROOT / "models"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    print("=" * 60)
    print("PLASTIC LID FRONT/BACK CLASSIFICATION TRAINING")
    print("=" * 60)
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Dataset      : {DATASET_DIR}")
    print(f"Base model   : {BASE_MODEL}")
    for split in ("train", "val", "test"):
        for class_name in ("front", "back"):
            folder = DATASET_DIR / split / class_name
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing folder: {folder}\nRun training\\prepare_dataset_final.py first.")
            count = sum(1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
            if count == 0:
                raise RuntimeError(f"No images found in {folder}")
    if not BASE_MODEL.is_file():
        raise FileNotFoundError(f"Could not find {BASE_MODEL}. Place yolo11n-cls.pt in the project root or update BASE_MODEL.")
    model = YOLO(str(BASE_MODEL))
    model.train(
        data=str(DATASET_DIR),
        epochs=50,
        imgsz=224,
        batch=16,
        patience=10,
        workers=0,                 # Windows-safe
        device="cpu",                  # NVIDIA CUDA GPU; change to 'cpu' if CUDA is unavailable
        project=str(MODELS_DIR),
        name="front_back_final",
        exist_ok=True,
        seed=42,
        plots=True,
        verbose=True,
    )
    best_model = MODELS_DIR / "front_back_final" / "weights" / "best.pt"
    print("\nTraining finished.")
    print(f"Best model expected at: {best_model}")
    print("Review validation metrics, then evaluate on the held-out test set.")


if __name__ == "__main__":
    main()
