from pathlib import Path
import random
import shutil

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "dataset" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "dataset"

CLASSES = ["front", "back"]

TRAIN_RATIO = 0.70
VAL_RATIO = 0.20
TEST_RATIO = 0.10

SEED = 42

random.seed(SEED)


def split_class(class_name):

    source_dir = RAW_DIR / class_name

    images = [
        p for p in source_dir.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
    ]

    random.shuffle(images)

    total = len(images)

    train_count = int(total * TRAIN_RATIO)
    val_count = int(total * VAL_RATIO)

    train_images = images[:train_count]
    val_images = images[train_count:train_count + val_count]
    test_images = images[train_count + val_count:]

    splits = {
        "train": train_images,
        "val": val_images,
        "test": test_images
    }

    for split_name, split_images in splits.items():

        destination = OUTPUT_DIR / split_name / class_name
        destination.mkdir(parents=True, exist_ok=True)

        for image in split_images:
            shutil.copy2(image, destination / image.name)

        print(
            f"{class_name.upper():5s} | "
            f"{split_name.upper():5s} | "
            f"{len(split_images)} images"
        )


def main():

    print("\n==============================")
    print("PLASTIC LID DATASET SPLITTER")
    print("==============================\n")

    for class_name in CLASSES:
        split_class(class_name)

    print("\nDataset split completed.")


if __name__ == "__main__":
    main()