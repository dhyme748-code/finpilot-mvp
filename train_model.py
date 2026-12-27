"""Entraînement et variables partagées par les modèles locaux de MECA."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import IsolationForest, RandomForestClassifier

import db
from web_scraper import (
    NewsUnavailable, article_date, article_key, lexical_score, scrape_financial_news,
    seed_sentiment_model, weak_label,
)

ASSETS = ("AAPL", "MSFT", "NVDA", "BTC-USD", "^FCHI", "EURUSD=X")
MODEL_PATH = Path(__file__).with_name("finpilot_model.joblib")
META_PATH = Path(__file__).with_name("model_meta.json")
HORIZON = 5
FEATURES = ["return_5d", "return_20d", "volatility_20d", "price_to_ma20", "rsi_14", "volume_change"]
ANOMALY_FEATURES = [*FEATURES, "return_1d"]
TREND_FEATURES = [*FEATURES, "web_sentiment", "has_web_news"]


def fetch_news(symbol, max_items=12):
    articles = scrape_financial_news(symbol, max_items)
    return articles, datetime.now(timezone.utc).isoformat()


def collect_news(symbols):
    batches = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {symbol: pool.submit(fetch_news, symbol, 100) for symbol in symbols}
        for symbol, job in jobs.items():
            try:
                batches[symbol] = job.result()
            except NewsUnavailable:
                continue
    return batches


def load_supabase_news(symbols, limit=5000):
    """Charge l'historique accumulé dans Supabase pour éviter de dépendre des flux RSS directs."""
    if not db.is_configured():
        return {}
    fetched_at = datetime.now(timezone.utc).isoformat()
    batches = {}
    for symbol in symbols:
        try:
            articles = db.read_market_news(symbol, limit=limit)
            if articles:
                batches[symbol] = (articles, fetched_at)
                print(f"[MECA] {symbol} : {len(articles)} actualités chargées depuis Supabase.", flush=True)
        except Exception as exc:
            print(f"[MECA] Lecture Supabase ignorée pour {symbol} : {exc}", flush=True)
    return batches


def merge_news(bundle, batches):
    """Archive les titres uniques et entraîne le classifieur sur les nouveaux labels faibles."""
    meta = dict(bundle["meta"])
    archive = dict(bundle.get("news_archive", {}))
    for symbol, (articles, _) in batches.items():
        existing = dict(archive.get(symbol, {}))
        for article in articles:
            existing.setdefault(article_key(article), article)
        archive[symbol] = existing

    sentiment = bundle.get("sentiment_model")
    if sentiment is None:
        sentiment = seed_sentiment_model()
    learned = set(bundle.get("learned_titles", ()))
    rows = {}
    for articles, _ in batches.values():
        for article in articles:
            key = article_key(article)
            label = weak_label(article["title"])
            if label is not None and key not in learned:
                rows[key] = (article["title"], label)
    updated = (value for _, value in batches.values())
    last_web = max(filter(None, [meta.get("last_web_connection"), *updated]), default=None)
    if rows:
        vectorizer, classifier = sentiment
        classifier = deepcopy(classifier)
        titles, labels = zip(*rows.values())
        classifier.partial_fit(vectorizer.transform(titles), labels)
        sentiment = vectorizer, classifier
        learned.update(rows)
    meta.update({
        "articles_scraped": len({key for articles in archive.values() for key in articles}),
        "articles_learned": len(learned),
        "last_web_connection": last_web,
    })
    return {**bundle, "meta": meta, "news_archive": archive,
            "sentiment_model": sentiment, "learned_titles": learned}


def add_web_features(frame, articles):
    """Aligne les titres des sept jours précédents sans lire le jour de la clôture."""
    frame = frame.copy()
    daily = {}
    for article in articles:
        if (published := article_date(article)) is not None:
            day = pd.Timestamp(published.date())
            total, count = daily.get(day, (0.0, 0))
            daily[day] = total + lexical_score(article["title"]), count + 1
    if not daily:
        return frame.assign(web_sentiment=0.0, has_web_news=0)
    news = pd.DataFrame.from_dict(daily, orient="index", columns=["total", "count"])
    start = min(frame.index.min() - pd.Timedelta(days=7), news.index.min())
    dates = pd.date_range(start, frame.index.max())
    past = news.reindex(dates, fill_value=0).rolling(7, min_periods=1).sum().shift(1)
    past = past.reindex(frame.index).fillna(0)
    return frame.assign(
        web_sentiment=past["total"].div(past["count"].where(past["count"].gt(0))).fillna(0),
        has_web_news=past["count"].gt(0).astype(int),
    )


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


def save_bundle(bundle):
    atomic_write(MODEL_PATH, lambda path: joblib.dump(bundle, path, compress=3))
    atomic_write(META_PATH, lambda path: path.write_text(
        json.dumps(bundle["meta"], indent=2) + "\n", encoding="utf-8"
    ))


def update_online(symbol, articles, fetched_at):
    """Recharge l'état persistant avant d'appliquer chaque collecte au plus une fois."""
    bundle = joblib.load(MODEL_PATH)
    if bundle.get("news_fetched_at", {}).get(symbol, "") >= fetched_at:
        return bundle
    bundle = merge_news(bundle, {symbol: (articles, fetched_at)})
    bundle["news_fetched_at"] = {**bundle.get("news_fetched_at", {}), symbol: fetched_at}
    save_bundle(bundle)
    return bundle


def train_models(news_batches=None):
    bundle = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else {"meta": {}}
    news_batches = dict(news_batches or {})
    missing = [symbol for symbol in ASSETS if symbol not in news_batches]
    if missing:
        news_batches.update(load_supabase_news(missing))
    still_missing = [symbol for symbol in ASSETS if symbol not in news_batches]
    if still_missing:
        batches = {**collect_news(still_missing), **news_batches}
    else:
        batches = news_batches
    bundle = merge_news(bundle, batches)
    bundle["news_fetched_at"] = {
        **bundle.get("news_fetched_at", {}), **{symbol: at for symbol, (_, at) in batches.items()},
    }
    samples = []
    for symbol in ASSETS:
        history = market_history(symbol, "5y")
        frame = add_web_features(
            compute_features(history, symbol), bundle["news_archive"].get(symbol, {}).values()
        )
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
    trend.fit(train[TREND_FEATURES], train["up"])
    anomaly = IsolationForest(n_estimators=150, contamination=0.03, random_state=42)
    anomaly.fit(train[ANOMALY_FEATURES])
    meta = {
        **bundle["meta"],
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "assets": list(ASSETS),
        "accuracy": float(trend.score(test[TREND_FEATURES], test["up"])),
        "anomaly_rate": float((anomaly.predict(test[ANOMALY_FEATURES]) == -1).mean()),
        "test_start": cutoff.date().isoformat(),
        "test_samples": len(test),
        "train_samples_with_news": int(train["has_web_news"].sum()),
        "test_samples_with_news": int(test["has_web_news"].sum()),
        "production_samples_with_news": int(data["has_web_news"].sum()),
    }
    news_data = data.loc[data["has_web_news"].eq(1)]
    news_dates = news_data.index.unique()
    meta.update(news_test_accuracy=None, news_test_samples=0)
    if len(news_dates) >= 2:
        news_cutoff = news_dates[int(len(news_dates) * 0.7)]
        news_train = data.loc[data["label_date"].lt(news_cutoff)]
        news_test = news_data.loc[news_data.index >= news_cutoff]
        if news_train["has_web_news"].sum() >= 15 and len(news_test) >= 15:
            trend.fit(news_train[TREND_FEATURES], news_train["up"])
            meta["news_test_accuracy"] = float(trend.score(news_test[TREND_FEATURES], news_test["up"]))
            meta["news_test_samples"] = len(news_test)
    # Une fois le test mesuré, le modèle de production utilise toutes les cibles maturées.
    trend.fit(data[TREND_FEATURES], data["up"])
    bundle.update(trend=trend, anomaly=anomaly, meta=meta)
    save_bundle(bundle)
    return bundle


if __name__ == "__main__":
    print(json.dumps(train_models()["meta"], indent=2))
