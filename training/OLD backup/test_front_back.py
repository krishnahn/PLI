from ultralytics import YOLO
from pathlib import Path
import csv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Actual model produced by the latest training run
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "front_back-4"
    / "weights"
    / "best.pt"
)

TEST_DIR = PROJECT_ROOT / "dataset" / "test"
RESULTS_DIR = PROJECT_ROOT / "models" / "front_back_test"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 60)
    print("PLASTIC LID FRONT/BACK - UNSEEN TEST")
    print("=" * 60)

    print(f"Model : {MODEL_PATH}")
    print(f"Test  : {TEST_DIR}")
    print()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    if not TEST_DIR.exists():
        raise FileNotFoundError(
            f"Test dataset not found:\n{TEST_DIR}"
        )

    model = YOLO(str(MODEL_PATH))

    rows = []
    correct = 0
    total = 0

    # Test each image individually so we can see every prediction.
    for actual_class in ["front", "back"]:
        class_dir = TEST_DIR / actual_class

        if not class_dir.exists():
            print(f"WARNING: Missing folder: {class_dir}")
            continue

        image_files = sorted(
            [
                p for p in class_dir.iterdir()
                if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
            ]
        )

        print(f"\nTesting {actual_class.upper()} ({len(image_files)} images)")

        for image_path in image_files:
            results = model.predict(
                source=str(image_path),
                imgsz=224,
                device=0,
                verbose=False
            )

            result = results[0]
            probs = result.probs

            predicted_index = int(probs.top1)
            predicted_class = result.names[predicted_index]
            confidence = float(probs.top1conf)

            is_correct = predicted_class.lower() == actual_class.lower()

            if is_correct:
                correct += 1

            total += 1

            rows.append(
                [
                    image_path.name,
                    actual_class,
                    predicted_class,
                    f"{confidence:.4f}",
                    "CORRECT" if is_correct else "WRONG"
                ]
            )

            status = "OK" if is_correct else "WRONG"
            print(
                f"{status:5s} | "
                f"Actual: {actual_class.upper():5s} | "
                f"Predicted: {predicted_class.upper():5s} | "
                f"Confidence: {confidence:.2%} | "
                f"{image_path.name}"
            )

    accuracy = (correct / total * 100) if total else 0.0

    # Save detailed prediction report.
    csv_path = RESULTS_DIR / "test_predictions.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "image",
                "actual",
                "predicted",
                "confidence",
                "result"
            ]
        )
        writer.writerows(rows)

    print()
    print("=" * 60)
    print("TEST RESULT")
    print("=" * 60)
    print(f"Total images : {total}")
    print(f"Correct      : {correct}")
    print(f"Wrong        : {total - correct}")
    print(f"Accuracy     : {accuracy:.2f}%")
    print()
    print(f"Detailed CSV : {csv_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
