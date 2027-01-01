"""Web app that estimates asking prices.  Run:  streamlit run app.py"""

import json

import pandas as pd
import streamlit as st

from house_prices.clean import CLEAN_FILE, MARLA_UNITS, MAX_FLAT_MARLA, MAX_MARLA, MIN_MARLA
from house_prices.model import MIN_HOMES, predict_range, price_model
from house_prices.train import METRICS_FILE

UNITS = {"Marla": "Marla", "Kanal": "Kanal", "Square yards": "Sq. Yd.", "Square feet": "Sq. Ft."}


@st.cache_resource
def load():
    """Training takes under a second, so the app trains on start and needs no model file."""
    homes = pd.read_csv(CLEAN_FILE)
    return homes, price_model().fit(homes, homes["price"]), json.loads(METRICS_FILE.read_text(encoding="utf-8"))


def rupees(amount: float) -> str:
    return f"{amount / 1e7:.2f} crore" if amount >= 1e7 else f"{amount / 1e5:.0f} lakh"


def similar_homes(homes: pd.DataFrame, home: dict) -> pd.DataFrame:
    """The listings closest in size, from the same neighbourhood and type."""
    same = homes[(homes["city"] == home["city"]) & (homes["neighbourhood"] == home["neighbourhood"])
                 & (homes["type"] == home["type"])]
    return same.loc[(same["marla"] - home["marla"]).abs().sort_values(kind="stable").index[:5]]


st.set_page_config(page_title="Pakistan House Prices", page_icon="🏠", layout="centered")
homes, model, metrics = load()

st.title("Pakistan House Prices")
st.write("Estimate the asking price of a home in Islamabad, Karachi, Lahore or Multan.")

left, right = st.columns(2)
city = left.selectbox("City", sorted(homes["city"].unique()))
in_city = homes[homes["city"] == city]
counts = in_city["neighbourhood"].value_counts()
neighbourhood = right.selectbox(
    "Neighbourhood", sorted(counts[counts >= MIN_HOMES].index), key=f"place-{city}",
    format_func=lambda name: "DHA Defence (phase not known)" if name == "DHA Defence" else name,
    help=f"Only neighbourhoods with at least {MIN_HOMES} listings are shown.",
)
in_place = in_city[in_city["neighbourhood"] == neighbourhood]
kind = left.selectbox("Type", list(in_city["type"].value_counts().index), key=f"type-{city}")

unit_names = list(UNITS)
size_column, unit_column = right.columns(2)
unit = unit_column.selectbox("Unit", unit_names, index=2 if city == "Karachi" else 0, key=f"unit-{city}")
to_marla = MARLA_UNITS[UNITS[unit]]
largest = MAX_FLAT_MARLA if kind == "Flat" else MAX_MARLA
usual = in_city[in_city["type"] == kind][["marla", "bedrooms", "bathrooms"]].median()
size = size_column.number_input(
    "Size", min_value=round(MIN_MARLA / to_marla, 2), max_value=round(largest / to_marla, 2),
    value=round(usual["marla"] / to_marla, 1 if unit == "Kanal" else 0), step=1.0 if to_marla == 1 else round(1 / to_marla, 2), key=f"size-{city}-{kind}-{unit}",
)
bedrooms = left.number_input("Bedrooms", 1, int(homes["bedrooms"].max()), int(usual["bedrooms"]), key=f"beds-{city}-{kind}")
bathrooms = right.number_input("Bathrooms", 1, int(homes["bathrooms"].max()), int(usual["bathrooms"]), key=f"baths-{city}-{kind}")

home = {"city": city, "area": in_place["area"].iloc[0], "neighbourhood": neighbourhood, "type": kind,
        "marla": size * to_marla, "bedrooms": bedrooms, "bathrooms": bathrooms}
low, middle, high = predict_range(model, home, metrics["margins"])

with st.container(border=True):
    st.metric("Estimated asking price", f"PKR {rupees(middle)}")
    st.write(f"Likely between **{rupees(low)}** and **{rupees(high)}**.")
    st.caption("In tests, about 8 in 10 homes were inside this range. Prices are from January 2025 listings. "
               "This is a student project, not a property valuation.")

similar = similar_homes(homes, home)
if len(similar) < 5:
    st.warning(f"There are only {len(similar)} listings of this type in {neighbourhood}, so this estimate is less certain.")
elif not in_place.loc[in_place["type"] == kind, "marla"].between(home["marla"] / 1.5, home["marla"] * 1.5).any():
    st.warning(f"No listing in {neighbourhood} is close to this size, so this estimate is less certain.")

if len(similar):
    st.subheader("Similar homes in the data")
    st.dataframe(
        similar.assign(Price=similar["price"].map(rupees))[["type", "marla", "bedrooms", "bathrooms", "Price"]]
        .rename(columns=str.capitalize), hide_index=True, width="stretch",
    )

with st.expander("How accurate is this?"):
    test, guess = metrics["test"], metrics["test_simple_guess"]
    st.write(
        f"On {test['homes']} homes the model had never seen, half of the estimates were within "
        f"{test['median_error_pct']}% of the asking price. Using only the city's usual price per marla, "
        f"that figure is {guess['median_error_pct']}%."
    )
    st.dataframe(
        pd.DataFrame([{"City": name, "Test homes": row["homes"], "Typical error": f"{row['median_error_pct']}%",
                       "Inside the range": f"{row['in_range_pct']}%"} for name, row in metrics["test_by_city"].items()]),
        hide_index=True, width="stretch",
    )
    st.write("The model does not know a home's age, condition or exact street.")
