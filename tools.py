from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent

PEOPLE = ["Emaan", "Christian", "Lakshita"]
GESTURES = ["rock", "paper", "scissors"]
FORMATS = {".jpg", ".jpeg", ".png"}

PIXEL_COLUMNS = [f"pixel_{i}" for i in range(1024)]


def preprocess_image(image_path):
    """Convert a photograph into 1024 grayscale pixel values."""

    with Image.open(image_path) as image:
        image = ImageOps.exif_transpose(image)
        image = image.convert("L")
        image = image.resize((32, 32))

        pixels = np.array(image).flatten()

    return pixels


def build_dataset():
    """Process photographs and create a labelled CSV."""

    rows = []
    seen = set()

    for person in PEOPLE:
        for gesture in GESTURES:

            folder = BASE_DIR / person / gesture

            for path in sorted(folder.iterdir()):

                if path.suffix.lower() not in FORMATS:
                    continue

                try:
                    pixels = preprocess_image(path)

                    key = pixels.tobytes()

                    if key in seen:
                        print(f"Duplicate image: {path.name}")
                        continue

                    seen.add(key)

                    row = pixels.tolist() + [gesture, person]
                    rows.append(row)

                except Exception as error:
                    print(f"Invalid image: {path.name}: {error}")

    data = pd.DataFrame(
        rows,
        columns=PIXEL_COLUMNS + ["gesture", "person"]
    )

    output = BASE_DIR / "data" / "hands.csv"
    output.parent.mkdir(exist_ok=True)
    data.to_csv(output, index=False)

    return data


def load_data():
    """Load the clean dataset from CSV."""

    data = pd.read_csv(BASE_DIR / "data" / "hands.csv")

    data = data.dropna()
    data = data.drop_duplicates()
    data = data[data["gesture"].isin(GESTURES)]
    data = data[data["person"].isin(PEOPLE)]

    return data.reset_index(drop=True)


if __name__ == "__main__":

    data = build_dataset()

    print("\nDataset shape:", data.shape)

    print("\nPhotos per person and gesture:")
    print(pd.crosstab(data["person"], data["gesture"]))

    print("\nMissing values:", data.isna().sum().sum())

    print("\nDataset saved to data/hands.csv")
