from sklearn.linear_model import LinearRegression, LogisticRegression


def train_models(X, y):
    linear_model = LinearRegression()
    linear_model.fit(X, y)

    logistic_model = LogisticRegression()
    logistic_model.fit(X, y)

    return linear_model, logistic_model


def predict_models(linear_model, logistic_model, X):
    linear_preds = (linear_model.predict(X) >= 0.5).astype(int)
    logistic_preds = logistic_model.predict(X)
    return linear_preds, logistic_preds
