from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tools import load_data, PIXEL_COLUMNS

data = load_data()

RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

gestures = ["rock", "paper", "scissors"]


# 1. Dataset statistics

print("Dataset shape:", data.shape)

print("\nMissing values:", data.isna().sum().sum())

print("\nDuplicate rows:", data.duplicated().sum())

print("\nPixel statistics:")
pixels = data[PIXEL_COLUMNS].to_numpy()

print("Minimum:", pixels.min())
print("Maximum:", pixels.max())
print("Mean:", pixels.mean())
print("Standard deviation:", pixels.std())
print("Median:", np.median(pixels))


# 2. Gesture distribution

counts = data["gesture"].value_counts().reindex(gestures)

fig, ax = plt.subplots(figsize=(7, 5))

counts.plot(
    kind="bar",
    ax=ax,
    color=["#6366f1", "#22c55e", "#f59e0b"]
)

ax.set_title("Number of Images per Gesture")
ax.set_xlabel("Gesture")
ax.set_ylabel("Number of Images")
ax.tick_params(axis="x", rotation=0)

plt.tight_layout()
plt.savefig(RESULTS / "gesture_distribution.png", dpi=150)
plt.close(fig)


# 3. Distribution by person

table = pd.crosstab(data["person"], data["gesture"])

fig, ax = plt.subplots(figsize=(8, 5))

table.plot(kind="bar", ax=ax)

ax.set_title("Gesture Distribution by Person")
ax.set_xlabel("Person")
ax.set_ylabel("Number of Images")
ax.tick_params(axis="x", rotation=0)

plt.tight_layout()
plt.savefig(RESULTS / "person_distribution.png", dpi=150)
plt.close(fig)


# 4. Sample photographs

fig, axes = plt.subplots(1, 3, figsize=(9, 3))

for ax, gesture in zip(axes, gestures):

    sample = data[data["gesture"] == gesture].iloc[0]

    image = sample[PIXEL_COLUMNS].to_numpy(
        dtype=float
    ).reshape(32, 32)

    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.set_title(gesture.capitalize())
    ax.axis("off")

plt.tight_layout()
plt.savefig(RESULTS / "sample_images.png", dpi=150)
plt.close(fig)


# 5. Average-hand images

fig, axes = plt.subplots(1, 3, figsize=(9, 3))

for ax, gesture in zip(axes, gestures):

    group = data[data["gesture"] == gesture]

    average = group[PIXEL_COLUMNS].mean().to_numpy()

    average_image = average.reshape(32, 32)

    ax.imshow(average_image, cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"Average {gesture}")
    ax.axis("off")

plt.tight_layout()
plt.savefig(RESULTS / "average_hands.png", dpi=150)
plt.close(fig)

print("\nAll four visualisations saved successfully.")
