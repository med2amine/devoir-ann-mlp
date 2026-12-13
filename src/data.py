import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/bank-additional-full.csv"
TARGET = "y"


def load_raw(path=DATA_PATH):
    return pd.read_csv(path, sep=";")


def clean(df):
    df = df.drop_duplicates()                 
    df = df.drop(columns=["duration"])     
    df["contacted_before"] = (df["pdays"] != 999).astype(int)
    df["pdays"] = df["pdays"].replace(999, 0)
    df[TARGET] = df[TARGET].map({"no": 0, "yes": 1})
    return df.reset_index(drop=True)


def split(df, seed=42):
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=seed)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed)
    return X_train, X_val, X_test, y_train, y_val, y_test


def prepare_data(path=DATA_PATH, seed=42):
    df = clean(load_raw(path))
    X_train, X_val, X_test, y_train, y_val, y_test = split(df, seed)

    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X_train.columns if c not in num_cols]
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])
    pre.fit(X_train)                    

    data = {}
    for name, X, y in [("train", X_train, y_train),
                       ("val", X_val, y_val),
                       ("test", X_test, y_test)]:
        data[f"X_{name}"] = pre.transform(X).astype(np.float32)
        data[f"y_{name}"] = y.to_numpy(dtype=np.float32)
    data["feature_names"] = pre.get_feature_names_out().tolist()
    return data