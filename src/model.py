
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


def train_model():

    # Generate sample house-price-like data
    X, y = make_regression(
        n_samples=200,
        n_features=4,
        noise=10,
        random_state=42
    )

    # Split the dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train the model
    model = LinearRegression()
    model.fit(X_train, y_train)

    return model, X_test, y_test


def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    score = r2_score(y_test, predictions)

    return score


def predict(model, features):

    return model.predict(features)
