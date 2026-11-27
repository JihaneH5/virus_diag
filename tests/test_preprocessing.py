import numpy as np

from utils.preprocessing import Preprocessor, train_test_split


def test_preprocessor_standardizes_data():
    X = np.array([
        [1.0, 10.0],
        [3.0, np.nan],
        [5.0, 30.0]
    ])

    preprocessor = Preprocessor()
    X_transformed = preprocessor.fit_transform(X)

    assert X_transformed.shape == (3, 2)
    assert np.allclose(X_transformed.mean(axis=0), 0.0)
    assert np.allclose(X_transformed.std(axis=0), 1.0)
    assert not np.isnan(X_transformed).any()


def test_preprocessor_handles_constant_features():
    X = np.array([
        [5.0, 10.0],
        [5.0, 20.0],
        [5.0, 30.0]
    ])

    preprocessor = Preprocessor()
    X_transformed = preprocessor.fit_transform(X)

    assert np.all(np.isfinite(X_transformed))
    assert np.allclose(X_transformed[:, 0], 0.0)


def test_train_test_split():
    X = np.arange(100).reshape(10, 10)
    y = np.arange(10)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, seed=42
    )

    assert len(X_train) == 8
    assert len(X_test) == 2
    assert len(y_train) == 8
    assert len(y_test) == 2


def test_train_test_split_is_reproducible():
    X = np.arange(50).reshape(10, 5)
    y = np.arange(10)

    result1 = train_test_split(X, y, seed=42)
    result2 = train_test_split(X, y, seed=42)

    for a, b in zip(result1, result2):
        assert np.array_equal(a, b)