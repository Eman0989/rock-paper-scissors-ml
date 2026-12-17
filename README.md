# Rock, Paper, Scissors — Hand Gesture Recognition

## Project

Final project — Introduction to Python and Machine Learning
Kozminski University

## Team

- Emaan Javaid
- Christian
- Lakshita Arora

## Research Question

Can machine learning models accurately classify rock, paper,
and scissors hand gestures, including gestures from a person
whose hand the model has never seen during training?

## Hypothesis

A convolutional neural network is expected to learn spatial
features of hand gestures and potentially generalise better
than traditional machine learning classifiers.

We also expect performance on an unseen person to be lower
than performance on randomly selected photographs.

## Methodology

- Collect at least 180 original hand photographs.
- Convert images to grayscale and resize to 32 x 32 pixels.
- Compare DummyClassifier, Logistic Regression, SVM, MLP and CNN.
- Apply GridSearchCV and cross-validation.
- Perform a paired t-test.
- Compare random-split and unseen-person experiments.
- Develop an interactive Streamlit website.

## Planned Responsibilities

| Member | Responsibilities |
|--------|------------------|
| Emaan | Machine learning, CNN, model evaluation and current data preprocessing |
| Christian | Data collection, Streamlit website and deployment |
| Lakshita | Data collection, data verification and statistical analysis support |

## Current Status

Initial preprocessing and exploratory experiments have been
completed using photographs from Emaan and Christian.

The README was added after preliminary experiments began.
The final unseen-person experiment is still pending.

