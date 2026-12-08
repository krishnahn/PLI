from pathlib import Path
import shutil
from sklearn.model_selection import train_test_split

RAW = Path('dataset/raw')
OUT = Path('dataset')
CLASSES = ['front', 'back']
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.20, 0.10
SEED = 42

for cls in CLASSES:
    files = sorted((RAW / cls).glob('*.jpg'))
    if len(files) < 10:
        raise RuntimeError(f"Need more images in {RAW/cls}; found {len(files)}")
    train, temp = train_test_split(files, test_size=VAL_FRAC+TEST_FRAC, random_state=SEED, shuffle=True)
    val, test = train_test_split(temp, test_size=TEST_FRAC/(VAL_FRAC+TEST_FRAC), random_state=SEED, shuffle=True)
    for split, items in [('train', train), ('val', val), ('test', test)]:
        target = OUT / split / cls
        target.mkdir(parents=True, exist_ok=True)
        for p in items:
            shutil.copy2(p, target / p.name)
    print(cls, 'train=', len(train), 'val=', len(val), 'test=', len(test))
