
import numpy as np

from src.model import train_model, evaluate_model, predict


def test_model_training():

    model, X_test, y_test = train_model()

    assert model is not None
    assert len(X_test) > 0
    assert len(y_test) > 0


def test_model_evaluation():

    model, X_test, y_test = train_model()

    score = evaluate_model(model, X_test, y_test)

    assert isinstance(score, float)
    assert score > 0


def test_prediction():

    model, X_test, y_test = train_model()

    predictions = predict(model, X_test)

    assert len(predictions) == len(y_test)
    assert np.all(np.isfinite(predictions))
