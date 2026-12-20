import pandas as pd
import numpy as np

MEDIAN_RATIO = 1.182

train = pd.read_csv("../data/train_test.csv", parse_dates=["date"])
val = pd.read_csv("../data/validation.csv", parse_dates=["date"])


def clean_weight(df):
    df = df.copy()
    df["weight"] = df.weight.abs()
    df["w_capped"] = (df.weight == 47500).astype(int)
    df["w_floor"] = (df.weight == 5000).astype(int)

    return df


def clean_dist(df):
    df = df.copy()
    # 
    df["hav"] = haversine(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)
    df["road_ratio"] = df.distance / df.hav 
    return df

def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * 3958.8 * np.arcsin(np.sqrt(a))


def clean(df):
    df = clean_weight(df)
    df = clean_dist(df)
    # mi is a daily value so fill w that days mean
    df["market_index"] = df.market_index.fillna(
        df.groupby("date").market_index.transform("mean")
    )
    return df


tr = clean(train)
va_final = clean(val)  # the 12k we submit on

# time split - last 2 months as holdout, mirrors jan-oct -> nov-dec
fit = tr[tr.date < "2025-09-01"]
hold = tr[tr.date >= "2025-09-01"]
print(len(fit), len(hold))
