"""Group 1 (w03) - clothes_sorter: how well does a network sort the clothes photos, per kind, and which kinds does it mix up?

Authors: Adam, Maksym, Natan, Yehor
"""
import numpy as np
import pandas as pd

from ml_base import FASHION_LABELS, ImageAnalysis      # NO keras here - the website has none

NAMES = np.array(FASHION_LABELS)


class ClothesSorter(ImageAnalysis):
    """Sorts the photos with a trained network and shows where it goes wrong (accuracy, per kind, mix-ups).

    Usage:
        model = ClothesSorter(X_test, y_test, network).fit()
        model.results_          # {"accuracy": ..., "baseline_accuracy": ..., "n_photos": ...}
        model.per_kind()        # share read right for each kind, worst first
        model.confusion()       # 10 x 10 table: real kind (rows) x what the network read (columns)
        model.most_confused(3)  # the 3 most frequent mistakes
        model.read(X_test[0])   # ("Ankle boot", 0.98) for ONE photo
    """

    def __init__(self, images, labels, network):
        """images: (n, 28, 28) photos, pixels 0-255; labels: n labels 0-9; network: a network from load_network().

        Raises:
            TypeError: images is not a NumPy array, or network is not a loaded network
            ValueError: images is not (n, 28, 28)-like, or labels don't match the photos
        """
        super().__init__(images, labels)               # checks + self.images, self.labels, self.results_ = None
        self.network = self.check_network(network)     # TypeError if it is not a loaded network

    def fit(self):
        """Read every photo with the network -> self.predictions_ (labels 0-9).

        self.results_ = {"accuracy", "baseline_accuracy", "n_photos"} (3 decimals);
        the baseline always says the most frequent kind of `labels`. Returns self.
        """
        self.predictions_ = np.asarray(self.network.predict(self.images)).astype(int)
        accuracy = (self.predictions_ == self.labels).mean()
        baseline = np.bincount(self.labels, minlength=len(FASHION_LABELS)).max() / len(self.labels)
        self.results_ = {"accuracy": round(float(accuracy), 3),
                         "baseline_accuracy": round(float(baseline), 3),
                         "n_photos": int(len(self.labels))}
        return self

    def per_kind(self):
        """Series, index = kind names: the share of the photos of each kind read right (3 decimals), worst first.

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()
        right = pd.Series(self.predictions_ == self.labels)
        shares = right.groupby(NAMES[self.labels]).mean().round(3).sort_values(kind="stable")
        shares.index.name = "kind"
        shares.name = "read right"
        return shares

    def confusion(self):
        """DataFrame 10 x 10: rows = the real kind, columns = what the network read (names), values = number of photos.

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()
        real = pd.Categorical(NAMES[self.labels], categories=FASHION_LABELS)
        read = pd.Categorical(NAMES[self.predictions_], categories=FASHION_LABELS)
        return pd.crosstab(real, read, rownames=["real"], colnames=["read"], dropna=False)

    def most_confused(self, k=3):
        """DataFrame of the k most frequent mistakes (real != read): columns real, read, photos (most photos first).

        Raises:
            ValueError: k is not an int >= 1
            RuntimeError: if fit() was not called
        """
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError(f"k must be a whole number >= 1, got {k!r}")
        self.check_fitted()
        pairs = self.confusion().stack().rename("photos").reset_index()
        pairs.columns = ["real", "read", "photos"]
        mistakes = pairs[(pairs["real"] != pairs["read"]) & (pairs["photos"] > 0)]
        top = mistakes.sort_values("photos", ascending=False, kind="stable").head(int(k))
        return top.reset_index(drop=True).astype({"real": str, "read": str, "photos": int})

    def read(self, image):
        """(name, probability) for ONE photo of shape (28, 28), e.g. ("Sneaker", 0.993) - probability with 3 decimals.

        Raises:
            ValueError: image is not a (28, 28) array
            RuntimeError: if fit() was not called
        """
        self.check_fitted()
        image = np.asarray(image)
        if image.shape != (28, 28):
            raise ValueError(f"read() takes ONE photo of shape (28, 28), got {image.shape}")
        probabilities = self.network.predict_proba(image[np.newaxis])[0]
        best = int(np.argmax(probabilities))
        return FASHION_LABELS[best], round(float(probabilities[best]), 3)

    def probabilities(self, image):
        """Series of the 10 probabilities (index = kind names) for ONE photo (28, 28) - for the bar chart on the page."""
        self.read(image)                                   # the same checks as read()
        return pd.Series(self.network.predict_proba(np.asarray(image)[np.newaxis])[0], index=FASHION_LABELS,
                         name="probability")
