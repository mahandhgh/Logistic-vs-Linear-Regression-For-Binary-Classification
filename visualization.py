import numpy as np
import matplotlib.pyplot as plt


def plot_decision_boundaries(X, y, linear_model, logistic_model):
    x_range = np.linspace(-5, 22, 500).reshape(-1, 1)
    linear_decision = linear_model.predict(x_range)
    logistic_decision = logistic_model.predict_proba(x_range)[:, 1]

    plt.scatter(X, y, color='green', label='Data Points')
    plt.plot(x_range, linear_decision, label='Linear Regression', color='blue')
    plt.plot(x_range, logistic_decision, label='Logistic Regression', color='red')
    plt.axhline(0.5, color='black', linestyle='dotted',
                label='Threshold (0.5)')
    plt.title('Decision Boundaries')
    plt.legend()
    plt.show()
