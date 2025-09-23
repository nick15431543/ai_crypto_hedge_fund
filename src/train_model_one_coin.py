import numpy as np
import pandas as pd
import backtrader as bt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

H = 12 # target label 1 hour ahead
WINDOW = 25000 # len of trains
STEP = 3000 # len of test for one model

def make_right_date(df):
    df_copy = df
    df_copy['datetime'] = pd.to_datetime(df_copy['timestamp'], unit='ms', utc=True).dt.tz_localize(None)
    df_copy = df_copy.drop(columns=['timestamp']).set_index('datetime').sort_index()
    return df_copy

def build_features(df):
    out = pd.DataFrame(index=df.index)
    out['ret1']   = np.log(df['close']).diff()
    out['ret5']   = df['close'].pct_change(5)
    out['vol48']  = out['ret1'].rolling(48).std()
    ema12 = df['close'].ewm(span=12, adjust=False).mean()
    ema48 = df['close'].ewm(span=48, adjust=False).mean()
    out['ema_ratio'] = ema12/(ema48+1e-12) - 1
    vma, vsd = df['volume'].rolling(96).mean(), df['volume'].rolling(96).std()
    out['vol_z']  = (df['volume'] - vma) / (vsd + 1e-12)
    return out.shift(1)

def build_labels(df, H):
    fwd = df['close'].shift(-H) - df['close']
    return (fwd > 0).astype(int)


def get_preds_for_model(df, model):
    X = build_features(df)
    y = build_labels(df, H)
    mask = (~X.isna().any(axis=1)) & y.notna()
    X, y = X[mask], y[mask]

    proba = pd.Series(index=X.index, dtype=float)

    # start of first test
    start_idx = WINDOW

    while start_idx < len(X):
        train_end = max(0, start_idx - H)
        if train_end <= 0:
            start_idx += STEP
            continue
        train_start = max(0, train_end - WINDOW)

        X_tr, y_tr = X.iloc[train_start:train_end], y.iloc[train_start:train_end]

        pipe = make_pipeline(StandardScaler(), model)
        pipe.fit(X_tr, y_tr)

        pred_start = start_idx
        pred_end = min(start_idx + STEP, len(X))
        proba.iloc[pred_start:pred_end] = pipe.predict_proba(X.iloc[pred_start:pred_end])[:,1]

        start_idx += STEP

    df_bt = df.loc[X.index].copy()
    df_bt['pred'] = proba
    df_bt['tradable'] = (~df_bt['pred'].isna()).astype(int)
    return df_bt
