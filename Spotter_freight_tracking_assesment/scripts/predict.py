from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

from clean import clean, feats, BASE

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

COLS = BASE + ["quote_signal"]
PARAMS = dict(
    objective="l1",
    learning_rate=0.03,
    num_leaves=63,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    random_state=42,
    verbose=-1,
)

train = clean(pd.read_csv(DATA / "train_test.csv", parse_dates=["date"]))
val = clean(pd.read_csv(DATA / "validation.csv", parse_dates=["date"]))

# final model on all of jan-oct
model = lgb.LGBMRegressor(n_estimators=220, **PARAMS)
model.fit(feats(train)[COLS], np.log(train.posted_rate))

# validation preds
val["predicted_rate"] = np.exp(model.predict(feats(val)[COLS])).round(2)
tmpl = pd.read_csv(DATA / "validation_predictions_template.csv")
out = tmpl[["load_id"]].merge(
    val[["load_id", "predicted_rate"]], on="load_id", how="left"
)
assert out.predicted_rate.notna().all() and len(out) == 12000  # all ids matched
out.to_csv(ROOT / "validation_predictions.csv", index=False)
print("wrote validation_predictions.csv", out.shape)

dec = pd.read_csv(DATA / "december_chart_inputs.csv", parse_dates=["date"])
both = pd.concat([train, val])

# city -> coords lookup
pick = both[["pickup", "pickup_lat", "pickup_lon"]].set_axis(
    ["city", "lat", "lon"], axis=1
)
drop = both[["delivery", "delivery_lat", "delivery_lon"]].set_axis(
    ["city", "lat", "lon"], axis=1
)
coords = pd.concat([pick, drop]).drop_duplicates("city").set_index("city")

X = dec.drop(columns="predicted_rate")
X["pickup_lat"] = X.pickup.map(coords.lat)
X["pickup_lon"] = X.pickup.map(coords.lon)
X["delivery_lat"] = X.delivery.map(coords.lat)
X["delivery_lon"] = X.delivery.map(coords.lon)
X["market_index"] = np.nan
X = clean(X)

# no quote in dec so predicting from the load
QC = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "hav",
    "weight",
    "equipment",
]
qm = lgb.LGBMRegressor(
    objective="l1",
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=31,
    random_state=42,
    verbose=-1,
)
qm.fit(feats(both)[QC], both.quote_signal)

# scale by each days quote level
both["qfac"] = both.quote_signal / qm.predict(feats(both)[QC])
day_fac = both.groupby("date").qfac.median()
X["quote_signal"] = qm.predict(feats(X)[QC]) * X.date.map(day_fac).values

dec["predicted_rate"] = np.exp(model.predict(feats(X)[COLS])).round(2)
dec["date"] = dec.date.dt.strftime("%Y-%m-%d")
dec.to_csv(DATA / "december_chart_inputs.csv", index=False)
print(dec[["date", "predicted_rate"]].to_string(index=False))
