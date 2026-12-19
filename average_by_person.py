import matplotlib.pyplot as plt
from tools import load_data, PIXEL_COLUMNS, PEOPLE, GESTURES

data = load_data()

fig, axes = plt.subplots(3, 3, figsize=(8, 8))

for row, person in enumerate(PEOPLE):
    for col, gesture in enumerate(GESTURES):
        group = data[(data["person"] == person) & (data["gesture"] == gesture)]
        average = group[PIXEL_COLUMNS].mean().to_numpy().reshape(32, 32)

        ax = axes[row, col]
        ax.imshow(average, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{person}: {gesture}", fontsize=9)
        ax.axis("off")

plt.suptitle("Average hand per person and gesture")
plt.tight_layout()
plt.savefig("results/average_hands_by_person.png", dpi=150)

print(data.groupby("person")[PIXEL_COLUMNS].mean().mean(axis=1).round(1))