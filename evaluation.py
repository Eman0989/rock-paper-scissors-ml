import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import ttest_rel

from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
    cross_val_score
)

from sklearn.metrics import (
    accuracy_score,
    ConfusionMatrixDisplay
)

from tools import load_data, PIXEL_COLUMNS


# 1. Use the same dataset and split

data = load_data()

X = data[PIXEL_COLUMNS] / 255.0
y = data["gesture"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=0,
    stratify=y
)


# 2. Cross-validation

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=0
)

inner_cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=0
)


# 3. Hyperparameter tuning

parameter_grid = {
    "C": [0.1, 1, 10, 100],
    "gamma": ["scale", 0.001, 0.01],
    "kernel": ["rbf"]
}

grid = GridSearchCV(
    SVC(random_state=0),
    parameter_grid,
    cv=inner_cv,
    scoring="accuracy",
    n_jobs=-1
)


# 4. Compare models using identical CV folds

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=0
    ),

    "MLP": MLPClassifier(
        hidden_layer_sizes=(64, 32),
        max_iter=1000,
        random_state=0
    ),

    "Tuned SVM": grid
}

scores = {}

for name, model in models.items():

    print(f"\nEvaluating {name}...")

    scores[name] = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="accuracy"
    )

    print("Scores:", scores[name])
    print("Mean:", scores[name].mean())


# 5. Find the two best models

ranking = sorted(
    scores,
    key=lambda name: scores[name].mean(),
    reverse=True
)

first = ranking[0]
second = ranking[1]

print("\nBest model:", first)
print("Second best model:", second)


# 6. Paired t-test

t_statistic, p_value = ttest_rel(
    scores[first],
    scores[second]
)

print("\nPaired t-test")
print("Models:", first, "vs", second)
print("T-statistic:", t_statistic)
print("P-value:", p_value)

if p_value < 0.05:
    print("Reject H0: statistically significant difference.")
elif np.isnan(p_value):
    print("The t-test could not determine a difference.")
else:
    print("Fail to reject H0.")


# 7. Fit tuned SVM and display best parameters

grid.fit(X_train, y_train)

print("\nBest SVM parameters:", grid.best_params_)


# 8. Confusion matrix for the best model

best_model = models[first]
best_model.fit(X_train, y_train)

predictions = best_model.predict(X_test)

print("\nBest model test accuracy:",
      accuracy_score(y_test, predictions))

fig, ax = plt.subplots(figsize=(6, 5))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    cmap="Blues",
    ax=ax
)

ax.set_title(f"Confusion Matrix - {first}")

plt.tight_layout()
plt.savefig(
    "results/preliminary_confusion_matrix.png",
    dpi=150
)

plt.close(fig)


# 9. Save cross-validation scores

pd.DataFrame(scores).to_csv(
    "results/preliminary_cv_scores.csv",
    index=False
)

print("\nEvaluation completed successfully.")
