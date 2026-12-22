# Changes vs. the original notebook

The original notebook (`Ebrahim_Hosseini_Car_Data.ipynb`) was copied into
`notebooks/used_car_price_prediction.ipynb`. The author's code, EDA, structure
and Linear Regression model are preserved. Only the targeted fixes and
clearly-marked additions below were applied, then the notebook was executed
cleanly top to bottom (46 code cells, execution counts 1–46, no errors, no
warnings in outputs, 16 plots).

## Investigation findings

- **Original metrics reproduce exactly** on the supplied `cardata.csv`:
  log-scale R² 0.9179, MSE 0.0536, MAE 0.1543, "MAPE" 22.4158, and 5-fold CV
  R² scores averaging 0.9691. The author's modeling flow (deduplicate →
  80/20 split with `random_state=42` → log transform → `get_dummies` →
  `StandardScaler` on train only → `LinearRegression`) was sound.
- **The reported MAPE was not a price MAPE.** It was computed on
  `log(Selling_Price + 1)`, so 22.42% is the percentage error of the
  log-transformed target. On the original lakh scale the same predictions
  give R² 0.8899, MAE 0.96 lakh, RMSE 1.68 lakh and MAPE 34.14%.
- **Dummy columns happened to align** in this split (all fuel/seller/
  transmission categories appear on both sides), but `get_dummies` run
  separately on train and test breaks silently whenever a category is
  missing from one side.
- **CV scaler leakage was present but immaterial:** cross-validation ran on
  the already-scaled `X_train_scaled`. Refitting the scaler inside each fold
  via a `Pipeline` gives identical scores to 4 decimal places (linear
  regression is scale-equivariant), so the method is now correct and the
  numbers are unchanged.
- **EDA/modeling row mismatch:** the model used the deduplicated `df2`
  (299 rows) while every EDA chart used the raw `df` (301 rows, including
  2 duplicates), so several markdown numbers described slightly different
  data than the model saw.
- **Swapped seller-type labels:** the seller violin plot forced tick labels
  `['Individual', 'Dealer']`, but seaborn orders the categories
  Dealer-first, so the two violins were mislabelled. (The transmission
  plot's mean markers were correct.)
- **pandas 3 incompatibilities:** `drop(columns=..., axis=1)` now raises,
  and `inplace=True` on `drop`/`drop_duplicates` is deprecated.

## Fixes

- **Data path:** `pd.read_csv('cardata.csv')` replaced with the relative
  path `../data/cardata.csv`; the CSV is in `data/`.
- **EDA consistency:** after cleaning, `df` is deduplicated as well
  (`df = df.drop_duplicates(keep='first')`, keeping `Car_Name` for the
  top-models chart), so all EDA and modeling use the same 299 cars.
  Stale markdown numbers updated to the deduplicated values: petrol/diesel
  shares 79.4%/19.9% → 79.9%/19.4%; automatic/manual mean prices
  9.42/3.93 lakh (≈2.4×) → 9.07/3.92 lakh (≈2.3×); present-vs-selling
  correlation 0.879 → 0.876; price-drop correlation 0.86 → 0.87.
- **Seller-type tick labels** corrected to `['Dealer', 'Individual']`.
- **`top_5_models` renamed to `top_10_models`** — the variable holds
  `head(10)` and the chart title already said "Top 10".
- **Encoding text aligned with code:** the markdown claimed
  `OneHotEncoder` from scikit-learn; it now says `pd.get_dummies()` from
  pandas, which is what the code uses.
- **Dummy alignment:** after the last `get_dummies`,
  `X_test = X_test.reindex(columns=X_train.columns, fill_value=0)` aligns
  test columns to train (no-op on this split, protective in general).
- **Leakage-free cross-validation:** CV now runs a
  `Pipeline([('scaler', StandardScaler()), ('model', LinearRegression())])`
  on the unscaled `X_train`, refitting the scaler inside each fold. The
  author's main fit flow (`X_train_scaled` / `X_test_scaled`) is untouched,
  and the CV scores are unchanged.
- **pandas 3 compatibility:** `drop(columns=..., axis=1)` → `drop(columns=...)`
  (two places) and `inplace=True` drops converted to assignments.
- **Seaborn future-proofing:** `hue=` + `legend=False` added to the two
  violin plots and the top-models count plot to silence the
  palette-without-hue deprecation warning; colours are identical.

## Additions (clearly marked in the notebook)

- **Original-scale metrics** right after the author's log-scale metrics:
  predictions converted back with `expm1`, reporting R² 0.8899,
  MAE 0.9648 lakh, RMSE 1.6843 lakh and MAPE 34.14%, with a note on why the
  log-scale MAPE is not a price error.
- **Coefficient table:** standardized coefficients sorted by magnitude
  (`Present_Price` +0.7234, `Year` +0.1814, `Fuel_Type_Diesel` +0.1099,
  `Fuel_Type_Petrol` +0.0678, `Kms_Driven` −0.0278,
  `Seller_Type_Individual` −0.0272, `Transmission_Manual` −0.0200,
  `Owner` +0.0123; intercept 1.4032), with dummy baselines documented.
- **Residual analysis:** actual-vs-predicted and residuals-vs-predicted
  plots on the original lakh scale (mean residual −0.11 lakh, largest
  absolute error 6.21 lakh).
- **Car-age extra experiment:** replacing `Year` with `Car_Age = 2018 − Year`
  gives identical R² (0.9179), demonstrating it is an interpretability
  change, not an accuracy one. The author's `Year` feature remains the
  model feature.
- **Conclusion section** (the original ended at cross-validation):
  findings, performance on both scales, an honest explanation of the
  CV (0.969) vs test (0.918) R² gap as small-sample variance, and
  limitations including the unconfirmed dataset source/licence.

## Verification

- Executed cleanly top to bottom: 46 code cells, counts 1–46, no errors,
  no stderr/warning outputs, 16 plots rendered.
- Author's original log-scale metrics reproduce exactly (R² 0.9179,
  MSE 0.0536, MAE 0.1543, MAPE 22.4158) and CV fold scores are unchanged
  under the leakage-free pipeline (mean 0.9691).
- Original notebook and dataset were not modified; the repo copy is the
  only changed artifact. Nothing has been published.
