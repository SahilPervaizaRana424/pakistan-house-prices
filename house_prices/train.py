"""Compare models fairly, then test the chosen one on homes it has never seen.

Run:  python -m house_prices.train
"""

import json

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict

from house_prices.clean import CLEAN_FILE, ROOT
from house_prices.model import price_model, same_home_groups, with_log_price

METRICS_FILE = ROOT / "data" / "metrics.json"
CHOSEN = "Ridge regression"


class CityRate(RegressorMixin, BaseEstimator):
    """The simple guess: the city's usual price per marla, times the size."""

    def fit(self, homes: pd.DataFrame, price: pd.Series) -> "CityRate":
        self.rates_ = (price / homes["marla"]).groupby(homes["city"]).median()
        return self

    def predict(self, homes: pd.DataFrame) -> np.ndarray:
        return (homes["city"].map(self.rates_) * homes["marla"]).to_numpy()


MODELS = {
    "Simple guess (city price per marla)": CityRate,
    "Random forest": lambda: with_log_price(
        RandomForestRegressor(150, min_samples_leaf=2, max_features=0.4, n_jobs=4, random_state=0)),
    "Gradient boosting": lambda: with_log_price(
        HistGradientBoostingRegressor(max_iter=250, learning_rate=0.04, max_leaf_nodes=12, random_state=0)),
    CHOSEN: price_model,
}


def score(price: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    error = np.abs(predicted / price - 1)
    return {
        "homes": len(price),
        "median_error_pct": round(float(error.median() * 100), 1),
        "mean_error_pct": round(float(error.mean() * 100), 1),
        "within_20_pct": round(float((error <= 0.2).mean() * 100), 1),
        "mean_error_crore": round(float(np.abs(predicted - price).mean() / 1e7), 2),
    }


def evaluate(homes: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Return every score, and the test homes with their predictions."""
    price, groups = homes["price"], same_home_groups(homes)
    train, test = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(homes, groups=groups))
    seen, unseen = homes.iloc[train], homes.iloc[test]
    folds = list(GroupKFold(5, shuffle=True, random_state=0).split(seen, groups=groups[train]))
    guesses = {name: cross_val_predict(make(), seen, seen["price"], cv=folds) for name, make in MODELS.items()}

    # 8 in 10 homes should fall between these margins. They come from training homes only.
    ratio = seen["price"] / guesses[CHOSEN]
    margins = {city: [round(float(q), 3) for q in values.quantile([0.1, 0.9])]
               for city, values in ratio.groupby(seen["city"])}

    predicted = price_model().fit(seen, price.iloc[train]).predict(unseen)
    low, high = (unseen["city"].map(lambda city, side=side: margins[city][side]) * predicted for side in (0, 1))
    inside = unseen["price"].between(low, high)
    baseline = CityRate().fit(seen, price.iloc[train]).predict(unseen)
    metrics = {
        "comparison": {name: score(seen["price"], guess) for name, guess in guesses.items()},
        "test": score(unseen["price"], predicted),
        "test_simple_guess": score(unseen["price"], baseline),
        "test_by_city": {
            city: {**score(rows["price"], predicted[unseen["city"] == city]),
                   "in_range_pct": round(float(inside[rows.index].mean() * 100), 1)}
            for city, rows in unseen.groupby("city")},
        "test_in_range_pct": round(float(inside.mean() * 100), 1),
        "margins": margins,
    }
    return metrics, unseen.assign(predicted=predicted)


def main() -> None:
    metrics, _ = evaluate(pd.read_csv(CLEAN_FILE))
    METRICS_FILE.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print("Typical (median) error when comparing models:")
    for name, result in metrics["comparison"].items():
        print(f"  {result['median_error_pct']:>5}%  {name}")
    print(f"\n{CHOSEN} on unseen homes: {metrics['test']}")
    print("Simple guess on the same homes:", metrics["test_simple_guess"])
    for city, result in metrics["test_by_city"].items():
        print(f"  {city:<10} {result}")
    print("Price inside the shown range:", metrics["test_in_range_pct"], "%")


if __name__ == "__main__":
    main()
