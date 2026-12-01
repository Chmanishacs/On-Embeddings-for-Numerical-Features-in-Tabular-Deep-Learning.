import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.metrics import roc_auc_score, root_mean_squared_error


def raw(X_train, X_test, seed):
    return X_train, X_test


def periodic(X_train, X_test, seed, k=8):
    frequencies = np.random.default_rng(seed).normal(
        0, 1, (X_train.shape[1], k)
    )

    def encode(X):
        angles = 2 * np.pi * X[:, :, None] * frequencies
        values = np.concatenate(
            [np.sin(angles), np.cos(angles)], axis=2
        )
        return values.reshape(len(X), -1)

    return encode(X_train), encode(X_test)


def ple(X_train, X_test, seed, bins=(8,)):
    def encode(X):
        output = []

        for n_bins in bins:
            for column in range(X.shape[1]):
                edges = np.unique(
                    np.quantile(
                        X_train[:, column],
                        np.linspace(0, 1, n_bins + 1),
                    )
                )
                values = (
                    (X[:, [column]] - edges[:-1])
                    / (edges[1:] - edges[:-1])
                )
                output.append(np.clip(values, 0, 1))

        return np.hstack(output)

    return encode(X_train), encode(X_test)


def multi_ple(X_train, X_test, seed):
    return ple(X_train, X_test, seed, bins=(4, 16))


methods = {
    "multi-scale PLE": multi_ple,
    "periodic": periodic,
    "PLE": ple,
    "raw": raw,
}

datasets = {
    "breast_cancer": (load_breast_cancer(return_X_y=True), "clf"),
    "diabetes": (load_diabetes(return_X_y=True), "reg"),
}

results = []

for dataset_name, ((X, y), task) in datasets.items():
    for seed in range(5):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            random_state=seed,
            test_size=0.2,
            stratify=y if task == "clf" else None,
        )

        scaler = StandardScaler().fit(X_train)
        X_train = scaler.transform(X_train)
        X_test = scaler.transform(X_test)

        if task == "reg":
            mu, sd = y_train.mean(), y_train.std()
            target = (y_train - mu) / sd
        else:
            target = y_train

        Model = MLPClassifier if task == "clf" else MLPRegressor

        for method_name, encode in methods.items():
            F_train, F_test = encode(X_train, X_test, seed)

            model = Model(
                alpha=1e-3,
                hidden_layer_sizes=(128, 64),
                max_iter=500,
                random_state=seed,
                early_stopping=True,
                n_iter_no_change=20,
            )
            model.fit(F_train, target)

            if task == "clf":
                score = roc_auc_score(
                    y_test, model.predict_proba(F_test)[:, 1]
                )
            else:
                predictions = model.predict(F_test) * sd + mu
                score = root_mean_squared_error(y_test, predictions)

            results.append((method_name, dataset_name, score))

df = pd.DataFrame(results, columns=["method", "dataset", "score"])

print(
    df.groupby(["method", "dataset"], sort=False)["score"]
    .agg(["mean", "std"])
    .round(4)
)
