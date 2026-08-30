from sklearn.metrics import accuracy_score


def calculate_accuracy(y, linear_preds, logistic_preds):
    linear_accuracy = accuracy_score(y, linear_preds)
    logistic_accuracy = accuracy_score(y, logistic_preds)
    return linear_accuracy, logistic_accuracy
