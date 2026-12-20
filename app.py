import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

if __name__ == "__main__" and not st.runtime.exists():
    import sys
    from streamlit.web import cli
    sys.argv = ["streamlit", "run", __file__]
    sys.exit(cli.main())

from scipy.stats import ttest_rel
from sklearn.neural_network import MLPClassifier

from tools import load_data, preprocess_image, PIXEL_COLUMNS, PEOPLE, GESTURES

RESULTS = Path(__file__).resolve().parent / "results"

st.set_page_config(page_title="Rock, paper, scissors", page_icon="✊", layout="wide")

@st.cache_data
def get_data():
    return load_data()


@st.cache_resource
def train_model(data):
    X = data[PIXEL_COLUMNS] / 255.0
    y = data["gesture"]
    model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=0)
    model.fit(X, y)
    return model


def show_hand(ax, pixels, title):
    #1row of 1024 numbers= 32 x 32 picture
    ax.imshow(np.asarray(pixels, dtype=float).reshape(32, 32), cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


data = get_data()
results = pd.read_csv(RESULTS / "final_models.csv")
cv_scores = pd.read_csv(RESULTS / "final_cv_scores.csv")
keras = json.loads((RESULTS / "keras_results.json").read_text())


def score(split, model):
    row = results[(results["Split"] == split) & (results["Model"] == model)]
    return row["Test Accuracy"].iloc[0]


st.title("✊ ✋ ✌️ Rock, paper, scissors: a computer that sees your hand")
st.caption("Final project, Introduction to Python and Machine Learning. Team: Emaan, Christian, Lakshita.")

st.header("1. Our question")
st.markdown(
    """
**Can a simple model recognise rock, paper and scissors from a photo, even the hand of a person it has never seen?**

**What we expected (written in the README before the analysis):**
- A CNN would learn the shape of the hand and generalise better than the scikit-learn models.
- All models would be worse on a person they have never seen than on random photos.
"""
)

st.header("2. Our data")
c1, c2, c3 = st.columns(3)
c1.metric("Photos", len(data))
c2.metric("People", data["person"].nunique())
c3.metric("Pixels per photo", len(PIXEL_COLUMNS))

st.markdown(
    """
We took the photos ourselves: our own hands on a plain background, about 20 per gesture per person, with no faces.
`tools.py` turns every photo into one row of numbers:

1. **Rotation fixed** with `ImageOps.exif_transpose`. Phones save some photos sideways and only store the rotation as extra data in the file.
2. **Grayscale**: 1 brightness number per pixel (0 = black, 255 = white) instead of 3 colours.
3. **Resized to 32 × 32** = 1024 numbers per photo, one row in `data/hands.csv` with the columns `gesture` and `person`.
4. **Duplicates and broken files skipped**. `load_data()` also drops missing values and unknown labels.

The original photos are not published. Only the small 32 × 32 versions are in the CSV.
"""
)

st.subheader("Photos per person and gesture")
st.dataframe(pd.crosstab(data["person"], data["gesture"], margins=True, margins_name="total"))

st.subheader("Examples of each gesture (what the model sees)")
fig, axes = plt.subplots(len(PEOPLE), len(GESTURES), figsize=(6, 6))
for r, person in enumerate(PEOPLE):
    for c, gesture in enumerate(GESTURES):
        row = data[(data["person"] == person) & (data["gesture"] == gesture)].iloc[0]
        show_hand(axes[r, c], row[PIXEL_COLUMNS], f"{person}: {gesture}")
fig.suptitle("One example photo per person and gesture (32 × 32 pixels)")
plt.tight_layout()
st.pyplot(fig, width="content")

st.header("3. What the data shows")

st.subheader("The average hand (chart that changes with the widget)")
choice = st.selectbox("Whose photos should we average?", ["Everybody"] + PEOPLE)
subset = data if choice == "Everybody" else data[data["person"] == choice]

fig, axes = plt.subplots(1, 3, figsize=(9, 3.4))
for ax, gesture in zip(axes, GESTURES):
    average = subset[subset["gesture"] == gesture][PIXEL_COLUMNS].mean()
    show_hand(ax, average, f"average {gesture}")
fig.suptitle(f"The average hand of each gesture: {choice}")
plt.tight_layout()
st.pyplot(fig, width="content")
st.caption(
    "Each picture is the mean of every pixel over all photos of one gesture. "
    "Switch between the people and you can see that each of us holds the hand differently: "
    "Emaan diagonally up, Christian straight up, Lakshita from the right and horizontally."
)

st.subheader("Brightness of the photos")
brightness = data[PIXEL_COLUMNS].mean(axis=1)   # one number per photo/mean all pixels
st.dataframe(
    brightness.groupby(data["person"])
    .agg(["count", "mean", "median", "std", "min", "max"])
    .round(1)
)

fig, ax = plt.subplots(figsize=(7, 3.5))
for person in PEOPLE:
    ax.hist(brightness[data["person"] == person], bins=15, alpha=0.5, label=person)
ax.set_title("Mean brightness of each photo, by person")
ax.set_xlabel("Mean pixel value of the photo (0 = black, 255 = white)")
ax.set_ylabel("Number of photos")
ax.legend()
plt.tight_layout()
st.pyplot(fig, width="content")

st.subheader("Statistical test: is the SVM really better than the MLP?")
first, second = "Tuned SVM", "MLP"
t_stat, p_value = ttest_rel(cv_scores[first], cv_scores[second])

st.dataframe(cv_scores.rename(index=lambda i: f"fold {i + 1}").style.format("{:.1%}"))
st.markdown(
    f"""
We trained both models on the same 5 cross-validation folds, so the scores come **in pairs** → **paired t-test** (`ttest_rel`).

- **H₀:** the SVM and the MLP have the same mean accuracy.
- Mean accuracy: SVM **{cv_scores[first].mean():.1%}**, MLP **{cv_scores[second].mean():.1%}**
- t = {t_stat:.2f}, **p = {p_value:.3f}**

**In plain words:** p > 0.05, so we **cannot** say the SVM is really better than the MLP.
With only 5 folds, a difference this size could be luck of the folds.
"""
)

st.header("4. Our model")
st.markdown(
    """
**Models:** DummyClassifier (baseline: it always guesses the most common gesture), logistic regression,
SVM (tuned with `GridSearchCV`: best C = 10, gamma = "scale", kernel = rbf) and an MLP (64 + 32 neurons).
Pixels are scaled from 0-255 to 0-1. **Metric: accuracy**, the share of photos with the right gesture.
The three gestures have about the same number of photos, so accuracy is fair, and guessing is about 33%.

**Two tests:**
- **Test 1, random photos:** a stratified 75 / 25 split of all photos (`test_size=0.25`).
- **Test 2, unseen person:** train on Emaan + Christian and test on all 60 photos of Lakshita.
"""
)

models = ["DummyClassifier", "Logistic Regression", "Tuned SVM", "MLP"]
splits = ["Test 1: random photos", "Test 2: unseen person"]
table = pd.DataFrame(
    {s: [score(s, m) for m in models] for s in splits},
    index=["DummyClassifier (baseline)", "Logistic Regression", "Tuned SVM", "MLP"],
)
table.loc["CNN (Keras, notebook)"] = [keras["keras_score"], keras["keras_score_unseen"]]
st.dataframe(table.style.format("{:.1%}"))

fig, ax = plt.subplots(figsize=(9, 4))
table.plot(kind="bar", ax=ax, color=["#6366f1", "#f59e0b"])
ax.axhline(1 / 3, color="grey", linestyle="--", label="random guess (33%)")
ax.set_title("Test accuracy: random photos vs a person the model has never seen")
ax.set_xlabel("Model")
ax.set_ylabel("Test accuracy")
ax.set_ylim(0, 1)
ax.tick_params(axis="x", rotation=15)
ax.legend()
plt.tight_layout()
st.pyplot(fig, width="content")

st.markdown(
    f"""
- **Test 1:** the tuned SVM is best ({score(splits[0], 'Tuned SVM'):.1%}), far above the baseline ({score(splits[0], 'DummyClassifier'):.1%}).
- **Test 2:** every model falls close to the baseline ({score(splits[1], 'DummyClassifier'):.1%}). The MLP is best with
  {score(splits[1], 'MLP'):.1%}, but it called 48 of Lakshita's 60 photos "scissors".
- **Why is test 2 worse?** Our models compare pixels at fixed positions. In test 1 every person is in the training data.
  In test 2 Lakshita's hand is in a different place and her photos are brighter, so the pixels are new.
- All models score 99-100% on their own training photos: they overfit.
"""
)

cm_path = RESULTS / "final_confusion_matrices.png"
if cm_path.exists():
    st.image(str(cm_path), caption="Confusion matrices of the best model on each test", width=750)

st.subheader("Our Keras network (part I, in keras_part.ipynb)")
st.markdown(
    f"""
A CNN on the 32 × 32 images ({keras['network']}, softmax over 3 classes, `sparse_categorical_crossentropy`),
trained on the **same** splits as the scikit-learn models. TensorFlow is too big for the free server,
so this page only shows the saved results and does not run the network.
"""
)
k1, k2 = st.columns(2)
k1.metric("Test 1: CNN", f"{keras['keras_score']:.1%}",
          f"{keras['keras_score'] - keras['sklearn_score']:+.1%} vs {keras['sklearn_model']}")
k2.metric("Test 2: CNN", f"{keras['keras_score_unseen']:.1%}",
          f"{keras['keras_score_unseen'] - keras['sklearn_score_unseen']:+.1%} vs {keras['sklearn_model_unseen']}")

curve = RESULTS / "keras_learning_curve.png"
if curve.exists():
    st.image(str(curve), caption="Learning curve: training loss (dots), validation loss (line)", width=650)
st.markdown(
    "**Did the CNN win?** No, not on either test. With only about 140 training photos it has little to learn from. "
    "Its score also changes with its random start: on another computer the same notebook got 55% on test 2. "
    "So one run cannot tell us whether the CNN is better on a new person."
)

st.header("5. Try it yourself")
model = train_model(data)

st.markdown(
    "Upload a photo of your hand showing rock, paper or scissors on a plain background (no face, please). "
    "The **MLP** answers. We use it and not the SVM because it has `predict_proba` built in, so it can give probabilities. "
    "`SVC(probability=True)` is deprecated in the newest scikit-learn. The MLP was also our best model on the unseen person. "
    "For this page it is trained on all 191 of our photos."
)

upload = st.file_uploader("Your photo (jpg or png)", type=["jpg", "jpeg", "png"])

st.warning(
    "**Expect \"scissors\" for most new hands.** That is our test-2 finding: a new hand means new pixels. "
    "On the person it had never seen, the MLP said \"scissors\" for 48 of 60 photos. "
    "If you get \"scissors\" for a rock, the model is not broken. It shows the limitation we found."
)

use_example = st.checkbox("No photo? Use one of our own photos (careful: the model has seen these)")
pixels, label = None, None

if upload is not None:
    pixels = preprocess_image(upload)
    label = "your photo"
elif use_example:
    i = st.slider("Photo number", 0, len(data) - 1, 0)
    pixels = data.loc[i, PIXEL_COLUMNS].to_numpy(dtype=float)
    label = f"{data.loc[i, 'person']}: {data.loc[i, 'gesture']} (a training photo)"

if pixels is not None:
    X_new = pd.DataFrame([pixels / 255.0], columns=PIXEL_COLUMNS)
    probabilities = model.predict_proba(X_new)[0]
    prediction = model.classes_[probabilities.argmax()]

    left, right = st.columns([1, 2])
    with left:
        fig, ax = plt.subplots(figsize=(3, 3))
        show_hand(ax, pixels, f"What the model sees\n({label})")
        st.pyplot(fig, width="content")
    with right:
        st.subheader(f"Prediction: {prediction}")
        fig, ax = plt.subplots(figsize=(5, 2.6))
        ax.barh(model.classes_, probabilities, color="#6366f1")
        ax.set_xlim(0, 1)
        ax.set_title("Probability of each gesture (MLP)")
        ax.set_xlabel("Probability")
        ax.set_ylabel("Gesture")
        plt.tight_layout()
        st.pyplot(fig, width="content")

st.header("6. Is our result real?")
st.markdown(
    """
**Limitations**
- Only 3 people, and test 2 is one person. We cannot say much about all hands.
- We had no shared rules for taking the photos (angle, distance, light), so each person's photos look different.
- The models score 99-100% on their training photos: they overfit.
- The t-test has only 5 folds, so it has little power.

**What surprised us:** how big the drop on the new person was (87.5% → about 50%), and that the CNN did not help.

**What the AI got wrong:** it concluded from **one** CNN run that the CNN was worse on the new person.
On another computer the same notebook gave 55% instead of 43.3%, so we noticed that one run is not enough.
It also saved the epochs in the wrong format. We noticed by comparing with the professor's template.

**With more time:** shared photo rules, more people, each person as the "unseen person" once,
and rotated or flipped copies of the photos so the model learns the gesture and not the position.
"""
)
