#final experiments: test 1 (random photos) vs test 2 (unseen person)

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import ttest_rel

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
    cross_val_score
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    ConfusionMatrixDisplay
)

from tools import load_data, PIXEL_COLUMNS


RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

UNSEEN_PERSON = "Lakshita"


data = load_data()

X = data[PIXEL_COLUMNS] / 255.0
y = data["gesture"]

print("Dataset shape:", data.shape)
print(pd.crosstab(data["person"], data["gesture"]))


#test 1: random 25% of all photos (same settings as before)
X_train1, X_test1, y_train1, y_test1 = train_test_split(
    X, y,
    test_size=0.25,
    random_state=0,
    stratify=y
)

#test 2: train on Emaan + Christian, test on all photos of Lakshita
is_unseen = data["person"] == UNSEEN_PERSON

X_train2, X_test2 = X[~is_unseen], X[is_unseen]
y_train2, y_test2 = y[~is_unseen], y[is_unseen]

splits = {
    "Test 1: random photos": (X_train1, X_test1, y_train1, y_test1),
    "Test 2: unseen person": (X_train2, X_test2, y_train2, y_test2),
}

for name, (X_tr, X_te, _, _) in splits.items():
    print(f"{name}: {len(X_tr)} training, {len(X_te)} test images")


def make_models():

    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)

    tuned_svm = GridSearchCV(
        SVC(random_state=0),
        {
            "C": [0.1, 1, 10, 100],
            "gamma": ["scale", 0.001, 0.01],
            "kernel": ["rbf"]
        },
        cv=inner_cv,
        scoring="accuracy",
        n_jobs=-1
    )

    return {
        "DummyClassifier": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=0),
        "Tuned SVM": tuned_svm,
        "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=0),
    }


rows = []
predictions = {}
best_svm_params = {}

for split_name, (X_tr, X_te, y_tr, y_te) in splits.items():

    print(f"\n=== {split_name} ===")

    for model_name, model in make_models().items():

        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)

        predictions[(split_name, model_name)] = pred

        if model_name == "Tuned SVM":
            best_svm_params[split_name] = model.best_params_

        rows.append({
            "Split": split_name,
            "Model": model_name,
            "Training Accuracy": model.score(X_tr, y_tr),
            "Test Accuracy": accuracy_score(y_te, pred),
            "F1 (macro)": f1_score(y_te, pred, average="macro", zero_division=0),
        })

        print(f"{model_name:20s} test accuracy: {rows[-1]['Test Accuracy']:.3f}")

results = pd.DataFrame(rows)
results.to_csv(RESULTS / "final_models.csv", index=False)

print("\nBest SVM parameters:", best_svm_params)

(RESULTS / "best_svm_params.json").write_text(
    json.dumps(best_svm_params, indent=2)
)


table = results.pivot(index="Model", columns="Split", values="Test Accuracy")
table = table.reindex(["DummyClassifier", "Logistic Regression", "Tuned SVM", "MLP"])

fig, ax = plt.subplots(figsize=(8, 5))
table.plot(kind="bar", ax=ax, color=["#6366f1", "#f59e0b"])
ax.set_title("Test accuracy: random photos vs unseen person")
ax.set_xlabel("Model")
ax.set_ylabel("Test accuracy")
ax.set_ylim(0, 1)
ax.tick_params(axis="x", rotation=0)
plt.tight_layout()
plt.savefig(RESULTS / "split_comparison.png", dpi=150)
plt.close(fig)


#confusion matrices of the best real model on each split

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

for ax, (split_name, (_, _, _, y_te)) in zip(axes, splits.items()):

    real = results[(results["Split"] == split_name) & (results["Model"] != "DummyClassifier")]
    best = real.sort_values("Test Accuracy", ascending=False).iloc[0]["Model"]

    ConfusionMatrixDisplay.from_predictions(
        y_te,
        predictions[(split_name, best)],
        labels=["rock", "paper", "scissors"],
        cmap="Blues",
        ax=ax,
        colorbar=False
    )
    ax.set_title(f"{split_name}\n{best}")

plt.tight_layout()
plt.savefig(RESULTS / "final_confusion_matrices.png", dpi=150)
plt.close(fig)


#paired t-test: are the best two models really different?
#both models are scored on the same 5 cross-validation folds of the
# test-1 training set, so the scores come in pairs -> ttest_rel.

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

cv_scores = {}

for model_name, model in make_models().items():

    if model_name == "DummyClassifier":
        continue

    cv_scores[model_name] = cross_val_score(
        model, X_train1, y_train1, cv=cv, scoring="accuracy"
    )
    print(f"{model_name:20s} CV mean: {cv_scores[model_name].mean():.3f}")

pd.DataFrame(cv_scores).to_csv(RESULTS / "final_cv_scores.csv", index=False)

ranking = sorted(cv_scores, key=lambda m: cv_scores[m].mean(), reverse=True)
first, second = ranking[0], ranking[1]

t_statistic, p_value = ttest_rel(cv_scores[first], cv_scores[second])

ttest = {
    "H0": f"{first} and {second} have the same mean cross-validation accuracy",
    "model_1": first,
    "model_2": second,
    "mean_1": float(cv_scores[first].mean()),
    "mean_2": float(cv_scores[second].mean()),
    "t_statistic": float(t_statistic),
    "p_value": float(p_value),
    "significant_at_0.05": bool(p_value < 0.05),
}

(RESULTS / "final_ttest.json").write_text(json.dumps(ttest, indent=2))

print(f"\nPaired t-test {first} vs {second}: t = {t_statistic:.3f}, p = {p_value:.4f}")

if np.isnan(p_value):
    print("No test possible: both models got identical scores on every fold.")
elif p_value < 0.05:
    print("Reject H0: the difference between the two models is real.")
else:
    print("Do not reject H0: the difference could be luck of the folds.")

print("\nAll final results saved in results/.")
