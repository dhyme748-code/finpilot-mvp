"""Entraînement et variables partagées par les modèles locaux de FinPilot."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import IsolationForest, RandomForestClassifier

ASSETS = ("AAPL", "MSFT", "NVDA", "BTC-USD", "^FCHI", "EURUSD=X")
MODEL_PATH = Path(__file__).with_name("finpilot_model.joblib")
META_PATH = Path(__file__).with_name("model_meta.json")
HORIZON = 5
FEATURES = ["return_5d", "return_20d", "volatility_20d", "price_to_ma20", "rsi_14", "volume_change"]
ANOMALY_FEATURES = [*FEATURES, "return_1d"]


def trading_days(symbol):
    return 365 if symbol.endswith("-USD") and symbol.split("-")[0].isalpha() else 252


def market_history(symbol, period):
    ticker = yf.Ticker(symbol)
    history = ticker.history(period=period, interval="1d", auto_adjust=True)
    if "Close" not in history or history["Close"].dropna().empty:
        raise ValueError(f"Aucune clôture disponible pour {symbol}.")
    history = history.loc[history["Close"].gt(0)].sort_index()
    if history.empty:
        raise ValueError(f"Aucune clôture positive disponible pour {symbol}.")
    history.index = history.index.tz_localize(None).normalize()
    return history.loc[~history.index.duplicated(keep="last")]


def compute_features(history, symbol):
    close = history["Close"]
    daily = close.pct_change()
    delta = close.diff()
    gains = delta.clip(lower=0).rolling(14).mean()
    losses = (-delta.clip(upper=0)).rolling(14).mean()
    movement = gains + losses
    rsi = (100 * gains / movement).mask(movement.eq(0), 50)
    volume = history.get("Volume", pd.Series(np.nan, index=history.index))
    volume = volume.where(volume.gt(0))
    return pd.DataFrame({
        "return_5d": close.pct_change(5),
        "return_20d": close.pct_change(20),
        "volatility_20d": daily.rolling(20).std() * np.sqrt(trading_days(symbol)),
        "price_to_ma20": close / close.rolling(20).mean(),
        "rsi_14": rsi,
        # Yahoo publie notamment des volumes nuls pour certaines paires de devises.
        "volume_change": volume.pct_change(fill_method=None).fillna(0),
        "return_1d": daily,
    }).replace([np.inf, -np.inf], np.nan)


def atomic_write(path, write):
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def train_models():
    samples = []
    for symbol in ASSETS:
        history = market_history(symbol, "5y")
        frame = compute_features(history, symbol)
        frame["future_close"] = history["Close"].shift(-HORIZON)
        frame["label_date"] = history.index.to_series().shift(-HORIZON)
        frame["up"] = frame["future_close"].gt(history["Close"])
        frame = frame.dropna(subset=[*ANOMALY_FEATURES, "label_date"])
        if len(frame) < 100:
            raise ValueError(f"Historique insuffisant pour entraîner le modèle sur {symbol}.")
        samples.append(frame)

    data = pd.concat(samples).sort_index()
    dates = data.index.unique()
    cutoff = dates[int(len(dates) * 0.8)]
    # Toute cible d'entraînement doit être connue avant la première date du test.
    train = data.loc[data["label_date"].lt(cutoff)]
    test = data.loc[data.index >= cutoff]
    if train["up"].nunique() != 2:
        raise ValueError("L'historique d'entraînement doit contenir des hausses et des baisses.")
    trend = RandomForestClassifier(n_estimators=250, min_samples_leaf=15, random_state=42)
    trend.fit(train[FEATURES], train["up"])
    anomaly = IsolationForest(n_estimators=150, contamination=0.03, random_state=42)
    anomaly.fit(train[ANOMALY_FEATURES])
    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "assets": list(ASSETS),
        "accuracy": float(trend.score(test[FEATURES], test["up"])),
        "anomaly_rate": float((anomaly.predict(test[ANOMALY_FEATURES]) == -1).mean()),
        "test_start": cutoff.date().isoformat(),
        "test_samples": len(test),
    }
    bundle = {"trend": trend, "anomaly": anomaly, "meta": meta}
    # Les métadonnées intégrées restent cohérentes avec le modèle lu par l'application.
    atomic_write(META_PATH, lambda path: path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8"))
    atomic_write(MODEL_PATH, lambda path: joblib.dump(bundle, path, compress=3))
    return bundle


if __name__ == "__main__":
    print(json.dumps(train_models()["meta"], indent=2))
