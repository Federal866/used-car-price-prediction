# Used Car Price Prediction

Predicting the selling price of a used car from its age, current new price,
kilometres driven, fuel type, seller type, transmission and number of previous
owners, with an exploratory analysis of what drives used-car prices in the
Indian market.

The notebook combines a twelve-part EDA (price distributions, fuel and
transmission effects, depreciation/price-drop analysis) with a Linear
Regression model on log-transformed prices, evaluated both on the log scale
and back on the original price scale in lakh.

## Notebook

| Notebook | What it does |
|---|---|
| [`notebooks/used_car_price_prediction.ipynb`](notebooks/used_car_price_prediction.ipynb) | Data cleaning, twelve EDA analyses, 80/20 train/test split, log transformation, one-hot encoding with `pd.get_dummies`, standardization, Linear Regression, log-scale and original-scale metrics, leakage-free 5-fold cross-validation, coefficient table, residual analysis and a conclusion |

## Dataset

| File | Shape | Contents |
|---|---|---|
| `data/cardata.csv` | 301 × 9 | `Car_Name`, `Year`, `Selling_Price`, `Present_Price`, `Kms_Driven`, `Fuel_Type`, `Seller_Type`, `Transmission`, `Owner` |

Prices are in **lakh** (1 lakh = 100,000 INR), as in the source dataset.
Model years run from 2003 to 2018; selling prices range from 0.10 to
35.00 lakh with a median of 3.60 lakh. There are no missing values; after
removing 2 duplicate rows, 299 cars remain for EDA and modeling.
`Car_Name` is used in the EDA (top models) and dropped before modeling.

> **Dataset source/licence:** the file was provided with the project and its
> exact origin is unconfirmed. It resembles the widely circulated Kaggle
> "Car Price Prediction" / CarDekho-style used-car dataset, but that
> attribution has not been verified. Confirm the source and licence terms
> before redistributing the data publicly; if redistribution is not
> permitted, replace `data/` with a download link and keep the same filename.
>
> **The dataset is not included in this repository** (source/licence
> unconfirmed, so it is not redistributed). To run the notebook(s), obtain
> the dataset from its original source and place it under `data/` with the
> filename(s) shown above.

## EDA highlights

- **Present price anchors resale value:** `Present_Price` correlates 0.876
  with `Selling_Price` — what the car costs new is the single best guide to
  what it sells for used.
- **Petrol dominates the market:** 79.9% petrol, 19.4% diesel and only
  0.7% CNG (2 cars) in the deduplicated data.
- **Automatics cost far more on average:** 9.07 lakh vs 3.92 lakh for manual
  cars, and dealer listings average much more than individual sellers —
  though both gaps largely reflect newer, more expensive models rather than
  the transmission or seller alone.
- **Most cars are single-owner:** 288 of 299 cars have 0 previous owners,
  10 have 1 and 1 car has 3.
- **Depreciation scales with price:** the price drop
  (`Present_Price − Selling_Price`) correlates 0.87 with present price, so
  premium cars lose the most value in absolute lakh.
- **Most listed models:** City (26 listings), Corolla Altis (16) and
  Verna (14); most cars were built between 2012 and 2016.

## Methods

- **Target:** `Selling_Price`, modeled as `log(Selling_Price + 1)` to reduce
  the skew from a few very expensive cars.
- **Features:** `Year`, `Present_Price` and `Kms_Driven` (the latter two also
  log-transformed), `Owner`, and one-hot encoded `Fuel_Type`, `Seller_Type`
  and `Transmission` (`pd.get_dummies`, `drop_first=True`, test columns
  aligned to train with `reindex`).
- **Split:** random 80/20 train/test split (`random_state=42`):
  239 train / 60 test cars.
- **Preprocessing:** `StandardScaler` fitted on the training set only.
- **Model:** plain `LinearRegression` — no regularization or tuning, by
  design, so coefficients stay directly interpretable.
- **Evaluation:** metrics on the log scale *and* converted back to the
  original lakh scale with `expm1`; 5-fold cross-validation on the training
  set through a `Pipeline`, so the scaler is refit inside every fold.

## Key results

Test set: 60 cars. All numbers are from the executed notebook in this
repository.

| Scale | R² | MAE | RMSE | MAPE |
|---|---|---|---|---|
| Log scale `log(price + 1)` | 0.9179 | 0.1543 | 0.2315 | 22.42%* |
| **Original scale (lakh)** | **0.8899** | **0.96 lakh** | **1.68 lakh** | **34.14%** |

\* The log-scale MAPE is the percentage error of `log(price + 1)`, **not** of
the price itself; the original-scale row is the honest price error. The
34% MAPE alongside a sub-lakh MAE reflects the many cheap cars in the data
(median 3.5 lakh), where a small absolute error is a large percentage.

5-fold cross-validation on the training set gives log-scale R² = 0.969 ± 0.003,
noticeably above the single test split's 0.9179. With only 299 cars, the
60-car test score is one draw and a few expensive listings (largest error
6.21 lakh) move it substantially; the honest summary is log-scale R² roughly
0.92–0.97 on data like this. See the notebook conclusion for the full
discussion.

Standardized coefficients (effect on `log(Selling_Price + 1)` per
one-standard-deviation change) confirm the EDA: `Present_Price` dominates
(+0.72), followed by `Year` (+0.18) and diesel fuel (+0.11 vs the CNG
baseline); kilometres driven, individual sellers and manual transmission
pull the price down slightly. Replacing `Year` with car age
(`2018 − Year`) gives identical predictions, as expected for a linear model —
it only changes interpretability.

## Repository structure

```
used-car-price-prediction/
├── notebooks/
│   └── used_car_price_prediction.ipynb   # EDA + modeling, executed top to bottom
├── data/
│   └── cardata.csv                       # 301 × 9
├── requirements.txt
├── CHANGES.md                            # every fix vs. the original notebook
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook used_car_price_prediction.ipynb
```

Run all cells top to bottom; the notebook reads `../data/cardata.csv` and
needs no other input. Results are deterministic (fixed split seed).

## Limitations

- **Small, single-market snapshot:** 299 cars, model years 2003–2018, one
  market. Results will not transfer directly to other markets or years, and
  a 60-car test set makes the headline score noisy.
- **Brand/model is dropped:** `Car_Name` is excluded from the model, so
  model-specific value differences (trim, reputation, demand) are invisible.
  Target encoding or grouping rare models would be the next step.
- **Tiny categories:** 2 CNG cars and 1 car with 3 previous owners make
  those coefficients unreliable.
- **One linear model:** no regularization, hyperparameter tuning or
  non-linear comparison. Tree-based models (Random Forest, Gradient
  Boosting) are the natural next step, ideally with cross-validated
  comparison on the original price scale.
- **Random split:** cars of all years appear in both train and test; a
  split that holds out the newest model years would better mimic pricing
  future listings.
- **Dataset provenance:** source and licence are unconfirmed (see the
  dataset note above), and the lakh unit is assumed from the source data.
