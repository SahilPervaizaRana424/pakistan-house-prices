# Pakistan House Prices

Estimate the asking price of a home in **Islamabad, Karachi, Lahore or Multan** from its neighbourhood, type, size, bedrooms and bathrooms.

**[Try the live app](https://pakistan-house-prices-lvxrrv8tdjljuwth8eqvne.streamlit.app/)** (it may take a minute to wake up)

![The app showing an estimate and its likely range](docs/app.png)

## Results

The model was tested on 751 homes it had never seen:

| | Typical error | Within 20% of the asking price |
|---|---|---|
| **This model** | **14.7%** | **63%** |
| Simple guess: the city's usual price per marla × size | 24.6% | 44% |

"Typical error" is the median: half of the estimates were closer than this.

| City | Test homes | Typical error | Price inside the shown range |
|---|---|---|---|
| Multan | 187 | 10.2% | 81% |
| Islamabad | 206 | 15.4% | 85% |
| Lahore | 187 | 18.7% | 81% |
| Karachi | 171 | 19.7% | 82% |

![Estimated and real prices for the test homes in each city](docs/predictions.png)

## Run it

You need Python. This project was tested with Python 3.13.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

On macOS or Linux, use `source .venv/bin/activate` for the second line.

To repeat the whole project from the raw data:

```
pip install -r requirements-dev.txt
python -m house_prices.clean
python -m house_prices.train
python -m house_prices.charts
python -m pytest
```

## How it works

1. **Clean.** From 53,255 listings, keep recent homes for sale in the four cities. Convert marla, kanal and square yards to one unit, and remove impossible sizes and duplicates. This leaves 3,779 homes.
2. **Describe.** The model uses the city, area, neighbourhood, type, size, bedrooms and bathrooms. DHA homes also get their phase, which is only found in the listing's link.
3. **Train.** The model is a Ridge regression on the log of the price, so a 10% error counts the same for cheap and expensive homes.
4. **Give a range.** The range comes from the model's errors on training homes it was not shown, and is set for about 8 in 10 homes.

### Why a simple model?

![Typical error of four models](docs/models.png)

Ridge regression did as well as the larger models in five-fold cross-validation. It is also easier to explain, and adding space, bedrooms or bathrooms never lowers its estimate.

### Keeping the test fair

- Agents often list the same home more than once at different prices. Homes with the same place, type, size and rooms always stay together, in either training or testing.
- Models were compared using training homes only. The test homes were used for the final check.

## Limits

- These are **asking prices from January 2025**, not final sale prices or today's prices.
- The data has no age, condition, floor or exact street. These explain part of the error.
- Multan has too few flats in the data, so only houses are supported there. Portions are only supported in Karachi.
- 1 marla is taken as 225 sq ft, as on Zameen.com. Some areas use a larger marla.
- This is a student project, not a property valuation.

## Project files

| Path | Purpose |
|---|---|
| `app.py` | The web app |
| `house_prices/clean.py` | Downloads and cleans the data |
| `house_prices/model.py` | The model and its inputs |
| `house_prices/train.py` | Compares and tests the models |
| `house_prices/charts.py` | Draws the charts on this page |
| `data/homes.csv` | The clean data |
| `tests/` | Automatic tests |

## Credits

- **Data:** [Zameen.com: Real Estate Dataset Pakistan](https://www.kaggle.com/datasets/hassaanmustafavi/real-estate-dataset-pakistan) by Hassaan Mustafavi, shared as CC0. The listings are originally from Zameen.com.
- This project grew out of a Machine Learning course project at COMSATS University Islamabad by Sahil Pervaiz Rana and M. Zafar Raza.
