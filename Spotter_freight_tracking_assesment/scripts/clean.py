import pandas as pd
import numpy as np


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * 3958.8 * np.arcsin(np.sqrt(a))


def clean_weight(df):
    df = df.copy()
    df["weight"] = df.weight.abs()  # neg = sign flips
    df["w_capped"] = (df.weight == 47500).astype(
        int
    )  # clipped heavy loads keeingp val + flag
    df["w_floor"] = (df.weight == 5000).astype(int)
    return df


def clean_dist(df):
    df = df.copy()
    df["hav"] = haversine(
        df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon
    )
    df["road_ratio"] = df.distance / df.hav
    return df


def clean(df):
    df = clean_weight(df)
    df = clean_dist(df)
    # mi is a daily value so fill w that days mean
    df["market_index"] = df.market_index.fillna(
        df.groupby("date").market_index.transform("mean")
    )
    return df


# features list
BASE = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "hav",
    "road_ratio",
    "weight",
    "w_capped",
    "w_floor",
    "equipment",
    "dow",
]


def feats(df):
    X = df.copy()
    X["equipment"] = X.equipment.astype("category")
    X["dow"] = X.date.dt.dayofweek
    return X
