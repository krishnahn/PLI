from pathlib import Path
import csv
from collections import Counter
from ultralytics import YOLO

# Save this file in: plastic_lid_inspection/training/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "front_back_final" / "weights" / "best.pt"
TEST_DIR = PROJECT_ROOT / "dataset" / "test"
REPORT_DIR = PROJECT_ROOT / "models" / "front_back_test"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGE_SIZE = 224
DEVICE = "cpu"  # No camera required; CPU inference works with your current PyTorch install.


def main():
    print("=" * 68)
    print("PLASTIC LID FRONT/BACK CLASSIFIER - OFFLINE IMAGE TEST")
    print("=" * 68)
    print(f"Model : {MODEL_PATH}")
    print(f"Test  : {TEST_DIR}")
    print(f"Device: {DEVICE}")
    print()

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found:\n{MODEL_PATH}\n"
            "Check that training completed and best.pt exists."
        )
    if not TEST_DIR.is_dir():
        raise FileNotFoundError(
            f"Test folder not found:\n{TEST_DIR}\n"
            "Run prepare_dataset_final.py first."
        )

    test_images = []
    for actual_class in ("front", "back"):
        class_dir = TEST_DIR / actual_class
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing test class folder: {class_dir}")
        for path in sorted(class_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                test_images.append((path, actual_class))

    if not test_images:
        raise RuntimeError(f"No test images found in {TEST_DIR}")

    model = YOLO(str(MODEL_PATH))
    rows = []
    correct = 0
    per_class = Counter()
    per_class_correct = Counter()
    confusion = Counter()

    for index, (image_path, actual_class) in enumerate(test_images, start=1):
        result = model.predict(
            source=str(image_path),
            imgsz=IMAGE_SIZE,
            device=DEVICE,
            verbose=False,
        )[0]
        if result.probs is None:
            raise RuntimeError(f"Classification probabilities missing for {image_path}")

        predicted_index = int(result.probs.top1)
        predicted_class = str(result.names[predicted_index]).lower()
        confidence = float(result.probs.top1conf)
        is_correct = predicted_class == actual_class
        correct += int(is_correct)
        per_class[actual_class] += 1
        per_class_correct[actual_class] += int(is_correct)
        confusion[(actual_class, predicted_class)] += 1
        rows.append([
            str(image_path.relative_to(PROJECT_ROOT)), actual_class,
            predicted_class, f"{confidence:.5f}", "CORRECT" if is_correct else "WRONG"
        ])
        print(
            f"{index:4d}/{len(test_images)} | {('OK' if is_correct else 'WRONG'):5s} | "
            f"actual={actual_class.upper():5s} predicted={predicted_class.upper():5s} "
            f"confidence={confidence:.1%} | {image_path.name}"
        )

    accuracy = 100.0 * correct / len(test_images)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "offline_test_predictions.csv"
    with report_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "actual", "predicted", "confidence", "result"])
        writer.writerows(rows)

    print("\n" + "=" * 68)
    print("OFFLINE TEST SUMMARY")
    print("=" * 68)
    print(f"Total images : {len(test_images)}")
    print(f"Correct      : {correct}")
    print(f"Incorrect    : {len(test_images) - correct}")
    print(f"Accuracy     : {accuracy:.2f}%")
    for cls in ("front", "back"):
        total = per_class[cls]
        cls_acc = 100.0 * per_class_correct[cls] / total if total else 0.0
        print(f"{cls.upper():5s} accuracy: {cls_acc:.2f}% ({per_class_correct[cls]}/{total})")
    print("\nConfusion counts (actual -> predicted):")
    for actual in ("front", "back"):
        for predicted in ("front", "back"):
            print(f"  {actual:5s} -> {predicted:5s}: {confusion[(actual, predicted)]}")
    print(f"\nCSV report: {report_path}")
    print("Note: this measures only the held-out test images, not conveyor performance.")


if __name__ == "__main__":
    main()
