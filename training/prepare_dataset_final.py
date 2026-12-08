from pathlib import Path
import random
import shutil

# Save this file in: plastic_lid_inspection/training/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
RAW_DIR = DATASET_DIR / "raw"
CLASSES = ("front", "back")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEED = 42
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.70, 0.20, 0.10


def main():
    if abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) > 1e-9:
        raise ValueError("Train/validation/test ratios must add up to 1.")
    print("PLASTIC LID FRONT/BACK DATASET PREPARATION")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Raw images:   {RAW_DIR}\n")
    random.seed(SEED)
    for class_name in CLASSES:
        source_dir = RAW_DIR / class_name
        if not source_dir.is_dir():
            raise FileNotFoundError(f"Missing folder: {source_dir}\nCreate dataset/raw/front and dataset/raw/back, then add images.")
        images = sorted(p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if len(images) < 10:
            raise RuntimeError(f"Only {len(images)} images found in {source_dir}. Collect at least 10 per class; more unique images are strongly recommended.")
        random.shuffle(images)
        train_end = int(len(images) * TRAIN_RATIO)
        val_end = train_end + int(len(images) * VAL_RATIO)
        splits = {"train": images[:train_end], "val": images[train_end:val_end], "test": images[val_end:]}
        for split_name, split_images in splits.items():
            target_dir = DATASET_DIR / split_name / class_name
            target_dir.mkdir(parents=True, exist_ok=True)
            # Clear old image files only from generated split folders, never raw folders.
            for old_file in target_dir.iterdir():
                if old_file.is_file() and old_file.suffix.lower() in IMAGE_EXTENSIONS:
                    old_file.unlink()
            for index, image_path in enumerate(split_images, start=1):
                destination = target_dir / f"{class_name}_{index:05d}{image_path.suffix.lower()}"
                shutil.copy2(image_path, destination)
            print(f"{class_name:5s} | {split_name:5s} | {len(split_images):4d} images")
    print("\nDataset preparation complete. Raw images were not changed.")
    print("Avoid near-identical frames of the same physical lid across different splits.")


if __name__ == "__main__":
    main()
