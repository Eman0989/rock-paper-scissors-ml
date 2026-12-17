import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    StratifiedKFold
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from tools import load_data, PIXEL_COLUMNS


# 1. Load and prepare the dataset

data = load_data()

X = data[PIXEL_COLUMNS] / 255.0
y = data["gesture"]


# 2. Split the dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=0,
    stratify=y
)

print("Training images:", len(X_train))
print("Testing images:", len(X_test))


# 3. Define our models

models = {
    "DummyClassifier": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=0
    ),

    "SVM": SVC(
        kernel="rbf",
        probability=True,
        random_state=0
    ),

    "MLP": MLPClassifier(
        hidden_layer_sizes=(64, 32),
        max_iter=1000,
        random_state=0
    )
}


# 4. Set up cross-validation

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=0
)

results = []


# 5. Train and evaluate each model

for name, model in models.items():

    print(f"\nTraining {name}...")

    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="accuracy"
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    results.append({
        "Model": name,

        "Training Accuracy": model.score(
            X_train, y_train
        ),

        "CV Mean": cv_scores.mean(),

        "CV Std": cv_scores.std(),

        "Test Accuracy": accuracy_score(
            y_test, predictions
        ),

        "Precision": precision_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        ),

        "Recall": recall_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        ),

        "F1": f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )
    })

    print("CV scores:", cv_scores)


# 6. Compare the models

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "CV Mean",
    ascending=False
)

print("\nModel Comparison:")
print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    "results/preliminary_models.csv",
    index=False
)

print("\nPreliminary results saved successfully.")
