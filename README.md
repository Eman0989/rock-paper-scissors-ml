# Rock, Paper, Scissors — Hand Gesture Recognition

## Project

Final project — Introduction to Python and Machine Learning
Kozminski University

**Website:** https://rps-hand-gesture-ml.streamlit.app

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

## Data

- **Source:** our own photos of our hands on a plain background: 191 photos (Emaan 64, Christian 67, Lakshita 60)
- **Cleaning** (tools.py): rotation fixed, grayscale, 32 × 32 pixels, one row of 1024 pixels + gesture + person per photo; duplicates and broken files skipped. Saved as `data/hands.csv`. The original photos aren't published

## Method

- **Test 1, random photos:** stratified 75 / 25 split of all photos.
- **Test 2, unseen person:** train on Emaan + Christian, test on all 60 photos of Lakshita.
- **Models:** DummyClassifier (baseline), Logistic Regression, SVM with GridSearchCV, MLP, and a CNN in Keras (keras_part.ipynb). Metric: accuracy.

## Results

| Model | Test 1: random photos | Test 2: unseen person |
|-------|----------------------:|----------------------:|
| DummyClassifier (baseline) | 35.4% | 33.3% |
| Logistic Regression | 83.3% | 38.3% |
| Tuned SVM | **87.5%** | 41.7% |
| MLP | 81.2% | **51.7%** |
| CNN (Keras) | 79.2% | 43.3% |

- **Test 2 is much worse:** the best model drops from 87.5% to 51.7%, so our second hypothesis is supported. The MLP called 48 of Lakshita's 60 photos "scissors".
- **CNN:** it did not beat the best scikit-learn model on either test. Its score also changes with its random start, so one run cannot show which model is better on the new person. Our first hypothesis is not supported.
- **Paired t-test** on the 5 cross-validation scores of the two best models (SVM 86.0%, MLP 80.4%): H₀ = both have the same mean accuracy; p = 0.075 > 0.05, so we cannot say the SVM is really better than the MLP.

## Is our result real?

![Average hand per person and gesture](results/average_hands_by_person.png)

- **Why test 2 fails:** each of us held the hand differently. Emaan's hand points diagonally up, Christian's straight up, Lakshita's comes in from the right and lies horizontally. Lakshita's photos are also brighter overall. Our models compare pixels at fixed positions, so they learned how Emaan and Christian hold their hands, not the gesture.
- **Limitations:** only 3 people (test 2 is one person); no shared rules for taking the photos; the models score 99–100% on their training photos (overfitting); the t-test has only 5 folds.
- **What surprised us:** how big the drop was, and that the CNN did not help.
- **What the AI got wrong:** it concluded from one CNN run that the CNN was worse on the new person; on another computer the same notebook gave 55% instead of 43.3%. It also saved epochs in the wrong format; we noticed by comparing with the professor's template.
- **With more time:** shared photo rules, more people, each person as the unseen person once, and rotated or flipped copies of the photos.

## How to run

```bash
pip install -r requirements.txt
python tools.py          # photos -> data/hands.csv (needs the photo folders)
python analysis.py       # charts
python experiments.py    # both tests, all models, t-test
streamlit run app.py     # website
```

keras_part.ipynb needs TensorFlow (not in requirements.txt) and models.py and evaluation.py are our first experiments with two people.

## Responsibilities

| Member | Who did what |
|--------|--------------|
| Emaan | preprocessing, charts, first models, GridSearchCV, first CNN |
| Christian | photos, Streamlit website and deployment |
| Lakshita | photos, completed dataset, unseen-person experiment, CNN on both tests, t-test and results |

