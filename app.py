import re
import unicodedata
from threading import Lock

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from train_model import (
    ANOMALY_FEATURES, FEATURES, MODEL_PATH, compute_features, market_history,
    trading_days, train_models,
)

st.set_page_config(page_title="FinPilot — IA financière", page_icon="📈", layout="wide")

QUICK_TICKERS = (("AAPL", "NVDA"), ("BTC-USD", "^FCHI"))
QUICK_QUESTIONS = ("Analyser la volatilité", "Identifier les risques clés", "Résumer la tendance")


@st.cache_resource
def training_lock():
    return Lock()


@st.cache_resource(max_entries=2)
def load_model(version):
    return joblib.load(MODEL_PATH)


@st.cache_data(ttl=300, max_entries=32, show_spinner=False)
def load_market_data(symbol):
    return market_history(symbol, "1y")


def market_indicators(history, symbol, model):
    close = history["Close"]
    daily = close.pct_change()
    recent = history.loc[history.index > history.index[-1] - pd.Timedelta(days=30)]
    recent_close = recent["Close"]
    returns = recent_close.pct_change().dropna()
    features = compute_features(history, symbol)
    latest = features.tail(1)
    volatility = features["volatility_20d"].iloc[-1]
    drawdown = -(recent_close / recent_close.cummax() - 1).min()
    standard_deviation = returns.std()
    # VaR historique à une séance, exprimée en perte positive.
    var = max(0, -daily.tail(252).quantile(0.05)) if daily.count() >= 60 else np.nan

    volatility_history = features["volatility_20d"].dropna()
    score = np.nan
    if len(volatility_history) >= 60 and np.isfinite(volatility):
        rank = volatility_history.rank(pct=True).iloc[-1]
        score = 100 * (0.50 * rank + 0.30 * min(drawdown / 0.20, 1) + 0.20 * min(var / 0.05, 1))

    probability = np.nan
    anomaly = None
    if model is not None and not latest[ANOMALY_FEATURES].isna().any().any():
        trend = model["trend"]
        up_class = list(trend.classes_).index(True)
        probability = trend.predict_proba(latest[FEATURES])[0, up_class]
        anomaly = bool(model["anomaly"].predict(latest[ANOMALY_FEATURES])[0] == -1)

    return {
        "recent": recent,
        "volatility": volatility,
        "drawdown": drawdown,
        "sharpe": returns.mean() / standard_deviation * np.sqrt(trading_days(symbol))
        if standard_deviation > 0 else np.nan,
        "var": var,
        "score": score,
        "probability": probability,
        "anomaly": anomaly,
        "rsi": latest["rsi_14"].iloc[0],
        "return_5d": latest["return_5d"].iloc[0],
        "return_20d": latest["return_20d"].iloc[0],
    }


def format_value(value, spec):
    return format(value, spec) if np.isfinite(value) else "Indisponible"


def assistant_reply(question, symbol, indicators):
    normalized = unicodedata.normalize("NFKD", question.lower())
    query = "".join(char for char in normalized if not unicodedata.combining(char))
    sections = {
        "volatil": "La volatilité mesure l'amplitude des fluctuations à partir des rendements journaliers.",
        "risque": "Le score FinPilot combine la volatilité relative, le drawdown et la VaR.",
        "tendance": "La probabilité haussière estime la chance d'une clôture supérieure dans cinq séances.",
        "var": "La VaR historique à 95 % estime le seuil de perte à une séance dépassé par environ 5 % des rendements observés.",
        "rsi": "Le RSI mesure la dynamique récente sur une échelle de 0 à 100. Les seuils usuels sont 30 et 70.",
        "sharpe": "Le ratio de Sharpe rapporte le rendement au risque. FinPilot utilise un taux sans risque de 0 %.",
        "drawdown": "Le drawdown maximal mesure le recul le plus marqué depuis un sommet de la période.",
        "anomal": "Le modèle d'anomalies repère les configurations inhabituelles de prix et de volume, quand ce dernier est disponible.",
    }
    explanations = [value for key, value in sections.items() if re.search(rf"\b{key}", query)]
    if indicators is None:
        return " ".join(explanations + ["Sélectionnez un actif avec des données disponibles pour obtenir une analyse chiffrée."])

    data = indicators
    date = data["recent"].index[-1].strftime("%d/%m/%Y")
    trend = (
        f"**Tendance.** Probabilité haussière à 5 séances {format_value(data['probability'], '.1%')}. "
        f"Rendements à 5 et 20 séances {format_value(data['return_5d'], '+.1%')} "
        f"et {format_value(data['return_20d'], '+.1%')}. RSI 14 séances {format_value(data['rsi'], '.1f')}."
    )
    risk = (
        f"**Risque.** Volatilité annualisée sur 20 séances {format_value(data['volatility'], '.1%')}. "
        f"VaR 95 % à une séance {format_value(data['var'], '.2%')}. "
        f"Score FinPilot {format_value(data['score'], '.0f')}/100, "
        f"Sharpe {format_value(data['sharpe'], '.2f')}, "
        f"drawdown maximal sur 30 jours {format_value(data['drawdown'], '.1%')}."
    )
    anomaly = {
        True: "Le détecteur signale une configuration de marché atypique.",
        False: "Le détecteur ne signale aucune anomalie sur la dernière observation.",
        None: "Le détecteur d'anomalies est indisponible pour cette observation.",
    }[data["anomaly"]]
    summary = [trend, risk] if "tendance" in query or "rsi" in query else [risk, trend]
    if not explanations:
        explanations = ["Voici la synthèse disponible pour l'actif sélectionné."]
    return "\n\n".join([f"**{symbol} · Données au {date}**", *explanations, *summary, anomaly])


st.session_state.setdefault("symbol", "AAPL")
st.session_state.setdefault("messages", [])
st.session_state.setdefault("training_attempted", False)

with st.sidebar:
    st.subheader("Configuration")
    with st.container(border=True):
        st.markdown("**Moteur FinTech Propriétaire**")
        status = st.container()
        retrain = st.button("Réentraîner sur les dernières données", key="retrain", width="stretch")
    st.markdown("#### Accès rapide")
    for pair in QUICK_TICKERS:
        for column, ticker in zip(st.columns(2), pair):
            column.button(
                ticker, key=f"ticker_{ticker}", width="stretch",
                on_click=st.session_state.update, args=({"symbol": ticker},),
            )
    symbol = st.text_input(
        "Symbole financier", key="symbol", placeholder="AAPL, BTC-USD, ^FCHI, EURUSD=X"
    ).strip().upper()
    st.caption("Source des cours ajustés · Yahoo Finance. Les données peuvent être retardées.")

st.badge("MARCHÉ & IA LOCALE", color="green")
st.title("FinPilot")
st.markdown("### Votre copilote IA pour la finance")

model = None
with status:
    if retrain or (not MODEL_PATH.exists() and not st.session_state.training_attempted):
        st.session_state.training_attempted = True
        try:
            with st.spinner("Entraînement sur cinq ans de données…"):
                with training_lock():
                    if retrain or not MODEL_PATH.exists():
                        train_models()
            if retrain:
                load_market_data.clear()
        except Exception as exc:
            st.warning(f"Entraînement indisponible · {exc}")
    try:
        if MODEL_PATH.exists():
            model = load_model(MODEL_PATH.stat().st_mtime_ns)
    except Exception as exc:
        st.warning(f"Chargement du modèle impossible · {exc}")
    if model is None:
        st.error("Moteur indisponible")
    else:
        meta = model["meta"]
        st.success("Moteur actif")
        st.metric("Précision sur le test chronologique", format_value(meta["accuracy"], ".1%"))
        st.caption(f"Entraîné le {meta['trained_at'][:10]} · {', '.join(meta['assets'])}")

indicators = None
if symbol and not re.fullmatch(r"[A-Z0-9.^=\-]{1,24}", symbol):
    st.warning("Saisissez un symbole financier valide.")
    symbol = ""
if symbol:
    with st.spinner(f"Chargement des données de {symbol}…"):
        try:
            history = load_market_data(symbol)
            indicators = market_indicators(history, symbol, model)
        except Exception as exc:
            st.warning(f"Analyse indisponible pour {symbol} · {exc}")

if indicators is not None:
    data = indicators
    recent = data["recent"]
    close = recent["Close"]
    st.markdown(f"#### Marché · {symbol} · 30 derniers jours")
    if model is not None and symbol not in model["meta"]["assets"]:
        st.caption("Actif hors du périmètre d'entraînement. Les signaux IA sont extrapolés.")
    market_cards = (
        ("Dernier cours", format_value(close.iloc[-1], ",.2f")),
        ("Variation période", format_value(close.iloc[-1] / close.iloc[0] - 1, "+.2%")),
        ("Plus haut", format_value(recent["High"].max(), ",.2f")),
        ("Plus bas", format_value(recent["Low"].min(), ",.2f")),
        ("Volatilité annualisée", format_value(data["volatility"], ".1%")),
    )
    for column, (label, value) in zip(st.columns(5), market_cards):
        column.metric(label, value, border=True)
    risk_cards = (
        ("Score de Risque FinPilot (/100)", format_value(data["score"], ".0f"),
         "50 % rang de volatilité sur un an, 30 % drawdown sur 30 jours (plafond de 20 %), "
         "20 % VaR à 95 % (plafond de 5 %). Un score élevé indique un risque plus marqué."),
        ("Probabilité haussière IA", format_value(data["probability"], ".1%"),
         "Estimation du modèle pour les cinq prochaines séances."),
        ("Ratio de Sharpe", format_value(data["sharpe"], ".2f"),
         "Annualisé sur les rendements des 30 derniers jours, avec un taux sans risque nul."),
        ("Drawdown maximal (30j)", format_value(data["drawdown"], ".1%"),
         "Plus fort recul de clôture depuis un sommet des 30 derniers jours."),
    )
    for column, (label, value, help_text) in zip(st.columns(4), risk_cards):
        column.metric(label, value, help=help_text, border=True)
    if data["anomaly"]:
        st.warning("Anomalie de marché détectée sur la dernière observation.")

    price_chart = go.Figure(go.Scatter(
        x=close.index, y=close, mode="lines", name="Clôture ajustée",
        line={"color": "#00D4AA", "width": 2.5, "shape": "spline"},
        fill="tozeroy",
        fillgradient={
            "type": "vertical",
            "colorscale": [[0, "rgba(0, 212, 170, 0.015)"], [1, "rgba(0, 212, 170, 0.22)"]],
        },
        hovertemplate="%{x|%d %b %Y}<br>%{y:,.2f}<extra></extra>",
    ))
    price_chart.update_layout(
        height=360, margin={"l": 12, "r": 12, "t": 24, "b": 12},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#F8FAFC"}, hovermode="x unified", showlegend=False,
        xaxis={"gridcolor": "rgba(148, 163, 184, 0.12)", "zeroline": False},
        yaxis={"title": "Cours en devise de cotation", "gridcolor": "rgba(148, 163, 184, 0.12)",
               "zeroline": False, "rangemode": "normal"},
    )
    st.plotly_chart(
        price_chart, width="stretch", theme=None,
        alt=f"Évolution du cours de clôture de {symbol} sur 30 jours",
    )
    st.caption(f"Clôtures ajustées du {close.index[0]:%d/%m/%Y} au {close.index[-1]:%d/%m/%Y}.")

st.divider()
st.markdown("#### Questions rapides")
quick_prompt = None
for column, question, key in zip(st.columns(3), QUICK_QUESTIONS, ("volatility", "risks", "trend")):
    if column.button(question, key=f"quick_{key}", width="stretch"):
        quick_prompt = question

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Posez une question sur les indicateurs ou l'actif sélectionné…") or quick_prompt
if prompt:
    for role, content in (("user", prompt), ("assistant", assistant_reply(prompt, symbol, indicators))):
        st.session_state.messages.append({"role": role, "content": content})
        with st.chat_message(role):
            st.markdown(content)

if st.session_state.messages and st.button("Effacer la conversation"):
    st.session_state.messages = []
    st.rerun()
