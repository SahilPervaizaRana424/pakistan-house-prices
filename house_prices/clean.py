"""Turn the raw Zameen.com listings into a clean table of homes for sale.

Run:  python -m house_prices.clean
"""

from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_FILE = ROOT / "data" / "raw" / "data.zip"
CLEAN_FILE = ROOT / "data" / "homes.csv"
SOURCE = "https://www.kaggle.com/api/v1/datasets/download/hassaanmustafavi/real-estate-dataset-pakistan"

CITIES = ["Islamabad", "Karachi", "Lahore", "Multan"]
TYPES = ["House", "Flat", "Upper Portion", "Lower Portion"]
MIN_MARLA, MAX_MARLA, MAX_FLAT_MARLA = 1, 100, 40
MIN_HOMES_PER_TYPE = 20

PRICE_UNITS = {"Thousand": 1e3, "Lakh": 1e5, "Crore": 1e7, "Arab": 1e9}
# Zameen.com uses 1 marla = 225 sq ft = 25 sq yd in every city.
MARLA_UNITS = {"Marla": 1, "Kanal": 20, "Sq. Yd.": 1 / 25, "Sq. Ft.": 1 / 225}


def parse_amount(text: pd.Series, units: dict[str, float]) -> pd.Series:
    """Read values such as '2.65 Crore' or '1,000 Sq. Yd.'. Unknown units become missing."""
    parts = text.str.extract(r"([\d,]*\.?\d+)\s*([A-Za-z][A-Za-z. ]*)")
    number = pd.to_numeric(parts[0].str.replace(",", ""), errors="coerce")
    return number * parts[1].str.strip().map(units)


def name_neighbourhoods(area: pd.Series, url: pd.Series) -> pd.Series:
    """Add the phase to DHA homes. Phases differ a lot in price, but only the link names them."""
    phase = url.str.extract(r"phase[_-]*(\d{1,2})(?!\d)")[0]
    is_dha = area.eq("DHA Defence") & phase.notna()
    return area.mask(is_dha, area + " Phase " + phase.fillna(""))


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return the clean homes and how many rows were left after each step."""
    homes = pd.DataFrame({
        "city": raw["location_city"].str.strip(),
        "area": raw["location"].str.strip(),
        "neighbourhood": name_neighbourhoods(raw["location"].str.strip(), raw["url"]),
        "type": raw["type"].str.strip(),
        "marla": parse_amount(raw["area"], MARLA_UNITS).round(2),
        "bedrooms": pd.to_numeric(raw["bedroom"], errors="coerce"),
        "bathrooms": pd.to_numeric(raw["bath"], errors="coerce"),
        "price": parse_amount(raw["price"], PRICE_UNITS),
    })
    steps = {"All listings": len(homes)}

    def keep(name: str, rows: pd.Series) -> None:
        nonlocal homes
        homes = homes[rows.reindex(homes.index)]
        steps[name] = len(homes)

    keep("Homes for sale in the four cities",
         homes["city"].isin(CITIES) & homes["type"].isin(TYPES) & raw["purpose"].str.strip().eq("For Sale"))
    # Old listings show old prices, and prices have risen a lot.
    keep("Listed within the last month", ~raw["added"].str.contains("month|year"))
    largest = homes["type"].map(lambda kind: MAX_FLAT_MARLA if kind == "Flat" else MAX_MARLA)
    keep("Believable size", homes["marla"].between(MIN_MARLA, largest) & homes["price"].notna())
    keep("Bedrooms and bathrooms given", homes[["bedrooms", "bathrooms"]].notna().all(axis=1))
    keep("Duplicates removed", ~homes.duplicated())
    count = homes.groupby(["city", "type"])["price"].transform("size")
    keep("Enough homes of that type in the city", count >= MIN_HOMES_PER_TYPE)

    homes = homes.astype({"bedrooms": int, "bathrooms": int, "price": "int64"})
    return homes.sort_values(list(homes.columns)).reset_index(drop=True), steps


def main() -> None:
    if not RAW_FILE.exists():
        print("Downloading the dataset (2 MB) ...")
        RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
        RAW_FILE.write_bytes(urlopen(SOURCE, timeout=60).read())
    with ZipFile(BytesIO(RAW_FILE.read_bytes())) as archive:
        raw = pd.read_csv(archive.open("raw_data_zameen.csv"))
    homes, steps = clean(raw)
    homes.to_csv(CLEAN_FILE, index=False)
    for name, rows in steps.items():
        print(f"{rows:>7,}  {name}")
    print(homes["city"].value_counts().to_string())


if __name__ == "__main__":
    main()
