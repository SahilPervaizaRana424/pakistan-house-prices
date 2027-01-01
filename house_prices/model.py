"""The price model: how homes are described to it, how it is trained and how it predicts."""

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor, make_column_transformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

PLACES = ["city", "city_area", "city_neighbourhood", "type"]
NUMBERS = ["log_marla", "bedrooms", "bathrooms"]
MIN_HOMES = 5  # Neighbourhoods with fewer homes share one "rare" group.


def describe(homes: pd.DataFrame) -> pd.DataFrame:
    """Build the model's inputs. DHA exists in every city, so places include the city name."""
    return homes.assign(
        city_area=homes["city"] + " | " + homes["area"],
        city_neighbourhood=homes["city"] + " | " + homes["neighbourhood"],
        log_marla=np.log(homes["marla"]),
    )[PLACES + NUMBERS]


def with_log_price(regressor) -> TransformedTargetRegressor:
    """Learn the log of the price, so that a 10% error counts the same for cheap and costly homes."""
    places = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=MIN_HOMES, sparse_output=False)
    columns = make_column_transformer((places, PLACES), remainder="passthrough")
    pipeline = make_pipeline(FunctionTransformer(describe), columns, regressor)
    return TransformedTargetRegressor(pipeline, func=np.log, inverse_func=np.exp)


def price_model() -> TransformedTargetRegressor:
    return with_log_price(Ridge(alpha=1.0))


def same_home_groups(homes: pd.DataFrame) -> np.ndarray:
    """Number homes so that likely repeats of one listing share a number.

    Several agents often list the same home at slightly different prices. Keeping these
    together stops a home from being in both the training data and the test data.
    """
    return homes.groupby(["city", "area", "type", "marla", "bedrooms", "bathrooms"]).ngroup().to_numpy()


def predict_range(model, home: dict, margins: dict[str, list[float]]) -> tuple[float, float, float]:
    """Return the low, middle and high price for one home."""
    price = float(model.predict(pd.DataFrame([home]))[0])
    low, high = margins[home["city"]]
    return price * low, price, price * high
