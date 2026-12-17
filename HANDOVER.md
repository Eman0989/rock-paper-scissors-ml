# Project Progress and Remaining Work

## Current Progress

We have processed 131 hand photos from Emaan and Christian.

Preliminary test accuracy:
- Tuned SVM: 84.85%
- MLP: 81.82%
- Logistic Regression: 78.79%
- CNN: 72.73%
- DummyClassifier: 36.36%

Paired t-test p-value: 0.1389.

## Lakshita

1. Collect 20 photos of each gesture.
2. Add photos to Lakshita/rock, Lakshita/paper and Lakshita/scissors.
3. Run tools.py and analysis.py.
4. Rerun model training and hyperparameter tuning.
5. Implement the unseen-person experiment.
6. Compare CNN and scikit-learn models on both splits.
7. Update final results and statistical interpretation.

The unseen-person experiment must use only Emaan and Christian
for training and Lakshita for testing.

## Christian

1. Create app.py using the professor's template.
2. Display research question, hypothesis and dataset.
3. Add graphs and model comparison.
4. Implement an interactive chart.
5. Implement photo upload and prediction probabilities.
6. Display statistical results and limitations.
7. Deploy on Streamlit Community Cloud.

The results folder contains preliminary graphs and scores.

## Data

Original photos and hands.csv are excluded from GitHub for now.
They must be shared privately within the team or published
after everyone agrees.

## CNN

TensorFlow is used locally in a separate environment.
The notebook is keras_part.ipynb.

All existing experimental results are preliminary until
the full dataset and both experiments are complete.
