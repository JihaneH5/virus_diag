import numpy as np

from core.dataset import Dataset, FEATURES, generate_fictive_data


def test_generate_fictive_data():
    X, y = generate_fictive_data(n=50, seed=42)

    assert X.shape == (50, len(FEATURES))
    assert y.shape == (50,)
    assert set(np.unique(y)).issubset({0, 1})


def test_generate_fictive_data_is_reproducible():
    X1, y1 = generate_fictive_data(n=50, seed=42)
    X2, y2 = generate_fictive_data(n=50, seed=42)

    assert np.array_equal(X1, X2)
    assert np.array_equal(y1, y2)


def test_dataset_create_and_load(tmp_path):
    csv_path = tmp_path / "patient_data.csv"

    dataset = Dataset(str(csv_path))
    dataset.create_csv(n=30, seed=42)

    X, y = dataset.load()

    assert csv_path.exists()
    assert X.shape == (30, len(FEATURES))
    assert y.shape == (30,)
    assert len(dataset) == 30
    assert dataset.X is not None
    assert dataset.y is not None