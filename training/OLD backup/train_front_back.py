from ultralytics import YOLO
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"


def main():
    print("=" * 50)
    print("PLASTIC LID FRONT/BACK TRAINING")
    print("=" * 50)

    print(f"Dataset: {DATASET_DIR}")
    print("Model: YOLO11n Classification")
    print("GPU: CUDA")
    print()

    # Load pretrained YOLO11 classification model
    model = YOLO("yolo11n-cls.pt")

    # Train
    results = model.train(
        data=str(DATASET_DIR),
        epochs=50,
        imgsz=224,
        batch=16,
        patience=10,
        workers=0,          # Windows-safe: prevents multiprocessing error
        device=0,           # NVIDIA GPU
        project=str(PROJECT_ROOT / "models"),
        name="front_back",
    )

    print()
    print("=" * 50)
    print("TRAINING COMPLETED")
    print("=" * 50)

    best_model = (
        PROJECT_ROOT
        / "models"
        / "front_back"
        / "weights"
        / "best.pt"
    )

    print(f"Best model:\n{best_model}")


if __name__ == "__main__":
    main()
