import numpy as np
import pandas as pd

from Spotter_freight_tracking_assesment.scripts.clean import clean
import lightgbm as lgb
import matplotlib.pyplot as plt
from clean import clean, feats, BASE
import os

# feature list
# BASE = [
#     "pickup_lat",
#     "pickup_lon",
#     "delivery_lat",
#     "delivery_lon",
#     "distance",
#     "weight",
#     "w_capped",
#     "w_floor",
#     "hav",
#     "road_ratio",
#     "equipment",
#     "dow",
# ]


# load and clean the training data
train = clean(pd.read_csv("../data/train_test.csv", parse_dates=["date"]))

fit = train[train.date < "2025-09-01"].copy()
hold = train[train.date >= "2025-09-01"].copy()

print(len(fit), "fit /", len(hold), "hold")


def metrics(y, p, name):
    err = p - y
    ape = np.abs(err) / y
    print(
        f"{name:28s} MAE {np.abs(err).mean():7.1f} | RMSE {np.sqrt((err**2).mean()):7.1f} | "
        f"MAPE {ape.mean():6.2%} | MdAPE {np.median(ape):6.2%}"
    )


y = hold.posted_rate.values

metrics(y, (hold.quote_signal * hold.distance).values, "quote*dist")


fit["rpm"] = fit.posted_rate / fit.distance
lane = fit.groupby(["pickup", "delivery", "equipment"]).rpm.median().rename("lane_rpm")
fit["dbin"] = pd.cut(fit.distance, [0, 250, 500, 1000, 1500, 2500, 5000])
hold["dbin"] = pd.cut(hold.distance, [0, 250, 500, 1000, 1500, 2500, 5000])
fb = fit.groupby(["equipment", "dbin"], observed=True).rpm.median().rename("fb_rpm")

h = hold.join(lane, on=["pickup", "delivery", "equipment"]).join(
    fb, on=["equipment", "dbin"]
)
print(
    h.lane_rpm.isna().mean().round(3), "of hold rows have no lane history -> fallback"
)
rpm = h.lane_rpm.fillna(h.fb_rpm)
metrics(y, (rpm * h.distance).values, "lane median rpm")


def feats(df):
    X = df.copy()
    X["equipment"] = X.equipment.astype("category")
    X["dow"] = X.date.dt.dayofweek
    return X


fitX, holdX = feats(fit), feats(hold)

es = fitX.date >= "2025-08-01"


def run_lgb(cols, name):
    m = lgb.LGBMRegressor(
        objective="l1",
        n_estimators=5000,
        learning_rate=0.03,
        num_leaves=64,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )
    m.fit(
        fitX.loc[~es, cols],
        np.log(fitX.loc[~es, "posted_rate"]),
        eval_X=fitX.loc[es, cols],
        eval_y=np.log(fitX.loc[es, "posted_rate"]),
        callbacks=[lgb.early_stopping(200, verbose=False)],
    )
    p = np.exp(m.predict(holdX[cols]))
    metrics(y, p, f"{name} ({m.best_iteration_} it)")
    return m, p


m1, p1 = run_lgb(BASE, "lgb base")
m2, p2 = run_lgb(BASE + ["quote_signal"], "lgb +quote")
m3, p3 = run_lgb(BASE + ["market_index"], "lgb +mi")
m4, p4 = run_lgb(BASE + ["quote_signal", "market_index"], "lgb +quote +mi")


allX = feats(train)
train["lvl"] = train.posted_rate / np.exp(m1.predict(allX[BASE]))
wk = train.set_index("date").resample("W")[["lvl", "market_index"]].median()
print(wk.round(3))


fig, ax = plt.subplots(figsize=(10, 4))
ax.set_title("market_index vs price level")
ax.plot(wk.index, wk.lvl, label="price level (actual / base model)", color="tab:blue")
ax2 = ax.twinx()
ax2.plot(wk.index, wk.market_index, label="market_index", color="tab:orange")
ax.axvline(pd.Timestamp("2025-09-01"), ls="--", c="grey")  # holdout starts
ax.set_ylabel("price level")
ax2.set_ylabel("market_index")
fig.legend(loc="upper left")
fig.tight_layout()
fig.savefig("plots/mi_vs_price.png", dpi=150)

# +mi model bias on hold - neg = under predicting
print("bias +mi", np.median(np.log(p3 / y)), " bias base", np.median(np.log(p1 / y)))
