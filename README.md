# Linear Regression vs Logistic Regression — Modular Implementation

## 1. Project Overview

This project implements the binary-classification assignment using the provided dataset and compares two models:

- **Linear Regression**
- **Logistic Regression**

Both models are trained using **scikit-learn**. The classification decision is based on a **0.5 threshold**, and the models are evaluated by counting how many of the ten data points are classified correctly.

The modularization is intended to improve readability and maintainability **without changing the dataset, model choices, prediction logic, evaluation method, or visualization behavior**.

---

## 2. Project Structure

```text
linear_vs_logistic_modular/
│
├── data.py
├── models.py
├── evaluation.py
├── visualization.py
├── main.py
└── README.md
```

### `data.py`

Responsible only for providing the assignment dataset.

The function:

```python
load_dataset()
```

returns:

- `X` — the input feature values
- `y` — the binary class labels

Keeping the dataset in its own module means that the rest of the project does not need to contain or recreate the raw data.

---

### `models.py`

Contains the machine-learning part of the project.

The function:

```python
train_models(X, y)
```

creates and fits:

- `LinearRegression`
- `LogisticRegression`

The module also contains:

```python
predict_models(linear_model, logistic_model, X)
```

which generates predictions from both trained models.

For Linear Regression, the continuous output is converted into a binary prediction using:

```python
prediction >= 0.5
```

Logistic Regression uses its normal class prediction.

---

### `evaluation.py`

This module is responsible only for evaluating the predictions.

The function:

```python
calculate_accuracy(y, linear_preds, logistic_preds)
```

uses `accuracy_score` to calculate the accuracy of each model.

Separating evaluation from model training makes it possible to change or extend the evaluation process later without modifying the model implementation.

---

### `visualization.py`

Contains the plotting logic.

The function:

```python
plot_decision_boundaries(X, y, linear_model, logistic_model)
```

creates the comparison plot between the two models.

It displays:

- the original data points,
- the Linear Regression prediction,
- the Logistic Regression probability curve,
- the `0.5` classification threshold.

The plotting range and threshold are kept consistent with the original implementation so that modularization does not alter the intended visualization.

---

### `main.py`

This is the entry point of the project.

It connects all modules in the correct order:

```text
Load Dataset
     ↓
Train Models
     ↓
Generate Predictions
     ↓
Calculate Accuracy
     ↓
Display Visualization
```

The `run()` function performs the complete workflow.

When `main.py` is executed directly, the following block starts the program:

```python
if __name__ == "__main__":
    run()
```

This keeps the individual modules reusable while still allowing the entire assignment to be executed with one command.

---

## 3. Program Workflow

The complete execution process is as follows.

### Step 1 — Load the Dataset

`main.py` calls:

```python
X, y = load_dataset()
```

The dataset contains one input feature `x` and one binary label `y`.

The labels are either:

```text
0
```

or

```text
1
```

---

### Step 2 — Train Both Models

The dataset is passed to:

```python
train_models(X, y)
```

Two independent models are fitted:

```text
Linear Regression
Logistic Regression
```

No preprocessing or additional transformation is introduced, keeping the implementation aligned with the original assignment.

---

### Step 3 — Generate Predictions

After training, both models receive the original `X` values.

Linear Regression produces continuous numerical values. Since this is a binary-classification task, these values are converted into class labels using the required threshold:

```text
0.5
```

Therefore:

```text
prediction < 0.5  →  class 0
prediction ≥ 0.5  →  class 1
```

Logistic Regression produces class predictions through its classifier.

---

### Step 4 — Calculate Accuracy

The predicted labels are compared with the original `y` labels.

Accuracy is calculated as:

```text
number of correctly classified points
--------------------------------------
          total number of points
```

For this dataset, there are ten observations.

The resulting accuracies are:

```text
Linear Regression:   60%
Logistic Regression: 100%
```

These values are preserved from the original implementation.

---

### Step 5 — Visualize the Models

Finally, the trained models and original data are passed to:

```python
plot_decision_boundaries(...)
```

The resulting graph makes it possible to visually compare the behavior of the two approaches.

The horizontal line at `0.5` represents the classification threshold.

---

## 4. Why Linear Regression Performs Worse Here

Linear Regression is designed to predict continuous numerical values rather than probabilities for binary classes.

In this assignment, its output is converted into classes using the `0.5` threshold. Because the fitted line is influenced by the numerical positions of the input values, its predictions do not represent binary-class probabilities in the same way as Logistic Regression.

The dataset also contains an input value of `20`, which is far from the other observations. This affects the fitted linear model and contributes to incorrect classification of some of the points.

As a result, the Linear Regression model correctly classifies only **6 out of 10 observations**, giving an accuracy of **60%**.

---

## 5. Why Logistic Regression Performs Better

Logistic Regression is specifically designed for binary classification.

Instead of directly fitting an unrestricted continuous output, it models the probability of belonging to the positive class. The probability is then converted into a class decision using the `0.5` threshold.

For this dataset, the resulting classifications correctly match all ten labels:

```text
0 0 0 0 0 1 1 1 1 1
```

Therefore, Logistic Regression achieves:

```text
10 / 10 = 100%
```

accuracy.

---

## 6. Expected Predictions

Using the supplied dataset, the predictions are:

### Linear Regression

```text
[0 0 0 0 0 0 0 0 0 1]
```

This gives:

```text
6 correct classifications out of 10
→ 60% accuracy
```

### Logistic Regression

```text
[0 0 0 0 0 1 1 1 1 1]
```

This gives:

```text
10 correct classifications out of 10
→ 100% accuracy
```

---

## 7. How to Run the Project

Make sure Python is installed and the required packages are available.

The project uses:

```text
numpy
scikit-learn
matplotlib
```

Install them with:

```bash
pip install numpy scikit-learn matplotlib
```

Then open a terminal in the project directory and run:

```bash
python main.py
```

The program will:

1. load the dataset,
2. train both models,
3. generate predictions,
4. calculate the accuracies,
5. display the comparison plot.

---

## 8. Module Dependencies

The modules are connected in the following way:

```text
                 ┌──────────┐
                 │  data.py │
                 └────┬─────┘
                      │
                      ▼
                 ┌───────────┐
                 │ models.py │
                 └─────┬─────┘
                       │
                       ▼
              ┌─────────────────┐
              │  evaluation.py  │
              └────────┬────────┘
                       │
                       ▼
              ┌──────────────────┐
              │ visualization.py │
              └──────────────────┘
                       ▲
                       │
                  ┌────┴────┐
                  │ main.py │
                  └─────────┘
```

`main.py` acts as the coordinator, while the other files handle their own specific responsibilities.

---

## 9. Design Principle

The main principle used in this refactoring is **separation of responsibilities**.

Each module answers one specific question:

| Module | Responsibility |
|---|---|
| `data.py` | Where does the data come from? |
| `models.py` | How are the models trained and used for prediction? |
| `evaluation.py` | How are the predictions evaluated? |
| `visualization.py` | How are the results visualized? |
| `main.py` | How are all steps executed together? |

This makes the project easier to understand, test, modify, and reuse while preserving the original assignment's behavior.

---

## 10. Result

The modular implementation preserves the important behavior of the original assignment:

- the same dataset,
- the same two scikit-learn models,
- the same binary classification threshold,
- the same prediction logic,
- the same accuracy calculation,
- and the same visualization concept.

The final comparison is:

| Model | Correct Predictions | Accuracy |
|---|---:|---:|
| Linear Regression | 6 / 10 | 60% |
| Logistic Regression | 10 / 10 | 100% |

The result demonstrates why Logistic Regression is a more suitable choice than Linear Regression for this binary-classification task.
