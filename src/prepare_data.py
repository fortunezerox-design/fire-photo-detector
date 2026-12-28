"""Makes the small training photos from the original dataset.

The original photos are a 321 MB download from
https://github.com/DeepQuestAI/Fire-Smoke-Dataset (see the Releases page).
This script shrinks them, removes repeated photos and splits them into
data/train, data/val and data/test.

Run:  python src/prepare_data.py PATH_TO_UNZIPPED_DATASET
"""
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 64
CLASS_FOLDERS = {"Fire": "fire", "Smoke": "smoke", "Neutral": "normal"}
OUTPUT = Path(__file__).resolve().parent.parent / "data"


def fingerprint(photo):
    """64 yes/no values that describe a photo. Copies of a photo get nearly the same values."""
    small = np.asarray(photo.convert("L").resize((9, 8)), dtype=int)
    return (small[:, :-1] > small[:, 1:]).flatten()


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python src/prepare_data.py PATH_TO_UNZIPPED_DATASET")
    source = Path(sys.argv[1])

    random.seed(42)
    seen = []
    removed = 0
    for folder, name in CLASS_FOLDERS.items():
        photos = []
        for path in sorted(source.glob(f"*/{folder}/*")):
            photo = Image.open(path).convert("RGB")
            mark = fingerprint(photo)
            if seen and (np.array(seen) != mark).sum(axis=1).min() <= 4:
                removed += 1          # a copy of a photo we already have
                continue
            seen.append(mark)
            photos.append(photo.resize((SIZE, SIZE), Image.Resampling.LANCZOS))

        random.shuffle(photos)
        train_end = int(0.70 * len(photos))
        val_end = int(0.85 * len(photos))
        splits = {
            "train": photos[:train_end],
            "val": photos[train_end:val_end],
            "test": photos[val_end:],
        }
        for split, items in splits.items():
            target = OUTPUT / split / name
            target.mkdir(parents=True, exist_ok=True)
            for number, photo in enumerate(items):
                photo.save(target / f"{name}_{number:04}.jpg", quality=90)
        print(name, {split: len(items) for split, items in splits.items()})
    print("repeated photos removed:", removed)


if __name__ == "__main__":
    main()
