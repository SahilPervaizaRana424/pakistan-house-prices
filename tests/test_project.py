import json

import pandas as pd
import pytest
from sklearn.model_selection import GroupShuffleSplit
from streamlit.testing.v1 import AppTest

from house_prices.clean import CITIES, CLEAN_FILE, MARLA_UNITS, PRICE_UNITS, ROOT, clean, parse_amount
from house_prices.model import price_model, same_home_groups
from house_prices.train import METRICS_FILE


@pytest.fixture(scope="module")
def homes():
    return pd.read_csv(CLEAN_FILE)


@pytest.fixture(scope="module")
def model(homes):
    return price_model().fit(homes, homes["price"])


def listing(**changes):
    row = {"location_city": " Lahore", "location": "Johar Town", "type": "House", "purpose": "For Sale",
           "area": "10 Marla", "bedroom": "4", "bath": "5", "price": "PKR\n3.5 Crore", "added": "4 days ago",
           "url": "https://www.zameen.com/Property/johar_town-1-2-1.html"}
    return {**row, **changes}


def test_prices_and_sizes_are_read_correctly():
    prices = parse_amount(pd.Series(["PKR\n2.65 Crore", "PKR\n85 Lakh", "PKR\n1.6 Arab", "Call"]), PRICE_UNITS)
    assert prices[:3].round().tolist() == [26_500_000, 8_500_000, 1_600_000_000] and pd.isna(prices[3])
    sizes = parse_amount(pd.Series(["1,000 Sq. Yd.", "2 Kanal", "7.5 Marla", "3 Acres"]), MARLA_UNITS)
    assert sizes[:3].tolist() == [40, 40, 7.5] and pd.isna(sizes[3])


def test_unsuitable_listings_are_removed():
    good = [listing(price=f"PKR\n{number} Crore") for number in range(1, 26)]
    bad = [listing(price="PKR\n1 Crore"), listing(purpose="For Rent"), listing(added="5 years ago"), listing(area="0.1 Marla"),
           listing(type="Flat", area="115 Marla"), listing(bedroom="-"), listing(location_city=" Peshawar"), listing(type="Flat")]
    result, steps = clean(pd.DataFrame(good + bad))
    assert len(result) == 25 and list(steps.values())[0] == 33


def test_dha_homes_get_their_phase():
    rows = [listing(location="DHA Defence", price=f"PKR\n{number} Crore", url=f"https://x/Property/dha_phase_6_{number}-1-2-1.html")
            for number in range(1, 26)]
    result, _ = clean(pd.DataFrame(rows))
    assert set(result["neighbourhood"]) == {"DHA Defence Phase 6"} and set(result["area"]) == {"DHA Defence"}


def test_clean_data_is_sound(homes):
    assert sorted(homes["city"].unique()) == CITIES
    assert homes["city"].value_counts().min() > 500
    assert not homes.isna().any().any() and not homes.duplicated().any()


def test_repeated_listings_stay_on_one_side_of_the_split(homes):
    groups = same_home_groups(homes)
    train, test = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(homes, groups=groups))
    assert not set(groups[train]) & set(groups[test])


@pytest.mark.parametrize("feature", ["marla", "bedrooms", "bathrooms"])
def test_more_space_never_lowers_the_price(homes, model, feature):
    sample = homes.sample(200, random_state=0)
    assert (model.predict(sample.assign(**{feature: sample[feature] + 1})) > model.predict(sample)).all()


def test_neighbourhood_and_city_change_the_price(model):
    home = {"city": "Lahore", "area": "DHA Defence", "neighbourhood": "DHA Defence Phase 6", "type": "House",
            "marla": 10, "bedrooms": 4, "bathrooms": 5}
    other = {**home, "area": "Raiwind Road", "neighbourhood": "Raiwind Road"}
    new = {**home, "area": "A new place", "neighbourhood": "A new place"}
    prices = model.predict(pd.DataFrame([home, other, new]))
    assert prices[0] > prices[1] and prices[2] > 0


def test_model_is_better_than_the_simple_guess():
    metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    assert metrics["test"]["median_error_pct"] < metrics["test_simple_guess"]["median_error_pct"]
    assert 70 <= metrics["test_in_range_pct"] <= 90


@pytest.mark.parametrize("city", CITIES)
def test_app_works_for_every_city_and_type(city):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.selectbox[0].set_value(city).run()
    for kind in app.selectbox(key=f"type-{city}").options:
        app.selectbox(key=f"type-{city}").set_value(kind).run()
        assert not app.exception and app.metric[0].value.startswith("PKR ")
    for unit in ["Kanal", "Square feet"]:
        app.selectbox(key=f"unit-{city}").set_value(unit).run()
        assert not app.exception
