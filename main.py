from data import load_dataset
from models import train_models, predict_models
from evaluation import calculate_accuracy
from visualization import plot_decision_boundaries


def run():
    X, y = load_dataset()

    linear_model, logistic_model = train_models(X, y)

    linear_preds, logistic_preds = predict_models(
        linear_model, logistic_model, X
    )

    linear_accuracy, logistic_accuracy = calculate_accuracy(
        y, linear_preds, logistic_preds
    )

    plot_decision_boundaries(X, y, linear_model, logistic_model)

    return {
        "linear_accuracy": linear_accuracy,
        "logistic_accuracy": logistic_accuracy,
    }


if __name__ == "__main__":
    run()
