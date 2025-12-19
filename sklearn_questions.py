"""Assignment - making a sklearn estimator and cv splitter.

The goal of this assignment is to implement by yourself:

- a scikit-learn estimator for the KNearestNeighbors for classification
  tasks and check that it is working properly.
- a scikit-learn CV splitter where the splits are based on a Pandas
  DateTimeIndex.

Detailed instructions for question 1:
The nearest neighbor classifier predicts for a point X_i the target y_k of
the training sample X_k which is the closest to X_i. We measure proximity with
the Euclidean distance. The model will be evaluated with the accuracy (average
number of samples corectly classified). You need to implement the `fit`,
`predict` and `score` methods for this class. The code you write should pass
the test we implemented. You can run the tests by calling at the root of the
repo `pytest test_sklearn_questions.py`. Note that to be fully valid, a
scikit-learn estimator needs to check that the input given to `fit` and
`predict` are correct using the `validate_data, check_is_fitted` functions
imported in this file.
You can find more information on how they should be used in the following doc:
https://scikit-learn.org/stable/developers/develop.html#rolling-your-own-estimator.
Make sure to use them to pass `test_nearest_neighbor_check_estimator`.


Detailed instructions for question 2:
The data to split should contain the index or one column in
datatime format. Then the aim is to split the data between train and test
sets when for each pair of successive months, we learn on the first and
predict of the following. For example if you have data distributed from
november 2020 to march 2021, you have have 4 splits. The first split
will allow to learn on november data and predict on december data, the
second split to learn december and predict on january etc.

We also ask you to respect the pep8 convention: https://pep8.org. This will be
enforced with `flake8`. You can check that there is no flake8 errors by
calling `flake8` at the root of the repo.

Finally, you need to write docstrings for the methods you code and for the
class. The docstring will be checked using `pydocstyle` that you can also
call at the root of the repo.

Hints
-----
- You can use the function:

from sklearn.metrics.pairwise import pairwise_distances

to compute distances between 2 sets of samples.
"""
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator
from sklearn.base import ClassifierMixin

from sklearn.model_selection import BaseCrossValidator

from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted
from sklearn.utils.validation import validate_data
from sklearn.metrics.pairwise import pairwise_distances
from pandas.api.types import is_datetime64_any_dtype
from numbers import Integral


class KNearestNeighbors(ClassifierMixin, BaseEstimator):
    """KNearestNeighbors classifier."""

    def __init__(self, n_neighbors=1):  # noqa: D107
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        """Fitting function.

        Parameters
        ----------
        X : ndarray, shape (n_samples, n_features)
            Data to train the model.
        y : ndarray, shape (n_samples,)
            Labels associated with the training data.

        Returns
        -------
        self : instance of KNearestNeighbors
            The current instance of the classifier
        """
        if not isinstance(self.n_neighbors, Integral) or self.n_neighbors < 1:
            raise ValueError("n_neighbors must be a positive integer.")

        X, y = validate_data(
            self,
            X,
            y,
            accept_sparse=False,
            ensure_2d=True,
            y_numeric=False,
        )
        check_classification_targets(y)

        if self.n_neighbors > X.shape[0]:
            raise ValueError(
                "Expected n_neighbors <= n_samples, but "
                f"n_samples = {X.shape[0]}, n_neighbors = {self.n_neighbors}"
            )

        self.X_ = X
        self.y_ = np.asarray(y)
        self.classes_, y_encoded = np.unique(self.y_, return_inverse=True)
        self._y_encoded = y_encoded
        return self

    def predict(self, X):
        """Predict function.

        Parameters
        ----------
        X : ndarray, shape (n_test_samples, n_features)
            Data to predict on.

        Returns
        -------
        y : ndarray, shape (n_test_samples,)
            Predicted class labels for each test data sample.
        """
        check_is_fitted(self, ["X_", "y_", "_y_encoded", "classes_"])
        X = validate_data(self, X, reset=False)

        distances = pairwise_distances(X, self.X_)
        n_neighbors = self.n_neighbors
        nearest_indices = np.argpartition(
            distances, kth=n_neighbors - 1, axis=1
        )[:, :n_neighbors]
        neighbor_labels = self._y_encoded[nearest_indices]

        n_classes = self.classes_.shape[0]
        y_pred_indices = np.empty(X.shape[0], dtype=int)
        for i, labels in enumerate(neighbor_labels):
            counts = np.bincount(labels, minlength=n_classes)
            y_pred_indices[i] = np.argmax(counts)

        return self.classes_[y_pred_indices]

    def score(self, X, y):
        """Calculate the score of the prediction.

        Parameters
        ----------
        X : ndarray, shape (n_samples, n_features)
            Data to score on.
        y : ndarray, shape (n_samples,)
            target values.

        Returns
        ----------
        score : float
            Accuracy of the model computed for the (X, y) pairs.
        """
        X, y = validate_data(self, X, y, reset=False)
        check_classification_targets(y)
        y_pred = self.predict(X)
        return np.mean(y_pred == y)


class MonthlySplit(BaseCrossValidator):
    """CrossValidator based on monthly split.

    Split data based on the given `time_col` (or default to index). Each split
    corresponds to one month of data for the training and the next month of
    data for the test.

    Parameters
    ----------
    time_col : str, defaults to 'index'
        Column of the input DataFrame that will be used to split the data. This
        column should be of type datetime. If split is called with a DataFrame
        for which this column is not a datetime, it will raise a ValueError.
        To use the index as column just set `time_col` to `'index'`.
    """

    def __init__(self, time_col='index'):  # noqa: D107
        self.time_col = time_col

    def get_n_splits(self, X, y=None, groups=None):
        """Return the number of splitting iterations in the cross-validator.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, where `n_samples` is the number of samples
            and `n_features` is the number of features.
        y : array-like of shape (n_samples,)
            Always ignored, exists for compatibility.
        groups : array-like of shape (n_samples,)
            Always ignored, exists for compatibility.

        Returns
        -------
        n_splits : int
            The number of splits.
        """
        return len(self._build_splits(X))

    def split(self, X, y=None, groups=None):
        """Generate indices to split data into training and test set.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, where `n_samples` is the number of samples
            and `n_features` is the number of features.
        y : array-like of shape (n_samples,)
            Always ignored, exists for compatibility.
        groups : array-like of shape (n_samples,)
            Always ignored, exists for compatibility.

        Yields
        ------
        idx_train : ndarray
            The training set indices for that split.
        idx_test : ndarray
            The testing set indices for that split.
        """
        splits = self._build_splits(X)
        for train_idx, test_idx in splits:
            yield train_idx, test_idx

    def _build_splits(self, X):
        """Compute train/test splits for consecutive months."""
        time_values = self._get_time_values(X)
        if time_values.size == 0:
            return []

        time_array = np.asarray(time_values, dtype="datetime64[ns]")
        order = np.argsort(time_array)
        sorted_times = time_array[order]
        months = pd.PeriodIndex(sorted_times, freq="M")

        month_to_indices = {}
        ordered_months = []
        for idx, month in zip(order, months):
            if month not in month_to_indices:
                month_to_indices[month] = []
                ordered_months.append(month)
            month_to_indices[month].append(idx)

        splits = []
        for current_month, next_month in zip(ordered_months[:-1], ordered_months[1:]):
            if (next_month.ordinal - current_month.ordinal) != 1:
                continue
            train_idx = np.asarray(month_to_indices[current_month], dtype=int)
            test_idx = np.asarray(month_to_indices[next_month], dtype=int)
            splits.append((train_idx, test_idx))

        return splits

    def _get_time_values(self, X):
        """Return numpy array of datetime values from index or specified column."""
        if self.time_col == 'index':
            if not hasattr(X, 'index'):
                raise ValueError("Input must provide a datetime index.")
            index = X.index
            if not isinstance(index, pd.DatetimeIndex):
                raise ValueError("The index must be of datetime type.")
            return index.to_numpy()

        if isinstance(X, pd.Series):
            data = X.to_frame(name='value')
        elif isinstance(X, pd.DataFrame):
            data = X
        else:
            raise ValueError("MonthlySplit requires a pandas DataFrame when using a column.")

        if self.time_col not in data.columns:
            raise ValueError(f"Column {self.time_col} not found in X")
        time_column = data[self.time_col]
        if not is_datetime64_any_dtype(time_column):
            raise ValueError("The provided column must be of datetime type.")
        return pd.to_datetime(time_column).to_numpy()
