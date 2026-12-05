import re
from html import escape
from threading import Lock
from urllib.parse import quote

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from knowledge_base import CONFIDENCE_THRESHOLD, find_best_card, normalize
from train_model import (
    ANOMALY_FEATURES, FEATURES, MODEL_PATH, TREND_FEATURES, add_web_features,
    compute_features, fetch_news, market_history, trading_days, train_models, update_online,
)
from web_scraper import (
    NewsUnavailable, article_date, impact_label, score_articles, scrape_general_concept,
    scrape_macro_news,
)

st.set_page_config(page_title="TECHNO — Terminal IA FinTech", layout="wide")
st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

.stApp {
    --techno-cyan: #00e5ff;
    --techno-muted: #9aaac1;
    --techno-line: rgba(125, 161, 197, .2);
    --techno-mono: "JetBrains Mono", ui-monospace, monospace;
    --techno-display: "Space Grotesk", system-ui, sans-serif;
    background: radial-gradient(ellipse at 75% 0%, #0c2537 0%, transparent 42%),
        linear-gradient(155deg, #04070f 20%, #0a1120 100%);
}

#MainMenu, footer, [data-testid="stToolbarActions"] { display: none; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { max-width: 1540px; padding-top: 3.4rem; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { font-family: var(--techno-display); }
.stApp a { color: #77ecff; }

.techno-hero {
    display: flex;
    align-items: center;
    gap: clamp(1rem, 3vw, 2rem);
    padding: clamp(1.4rem, 3vw, 2.7rem);
    min-height: 150px;
    border: 1px solid var(--techno-line);
    border-radius: 20px;
    background: radial-gradient(ellipse at 92% 20%, #0c324a 0%, transparent 63%),
        repeating-linear-gradient(90deg, transparent 0 39px, #51bace13 39px 40px),
        repeating-linear-gradient(0deg, transparent 0 39px, #51bace13 39px 40px), #091321;
    box-shadow: inset 0 1px 0 #53def333, 0 20px 55px #0004;
}
.techno-hero img { width: clamp(48px, 7vw, 82px); flex: 0 0 auto; }
.techno-hero h1 {
    margin: 0;
    padding: 0;
    color: #f0fbff;
    font-weight: 700;
    font-size: clamp(2.4rem, 7vw, 4.9rem);
    letter-spacing: -.075em;
    line-height: .96;
}
.techno-hero p { margin: .55rem 0 0; color: #b3c9df; font: 500 .78rem var(--techno-mono); }

[data-testid="stSidebar"] {
    background: linear-gradient(168deg, #0d1929, #070e19 72%);
    border-right: 1px solid var(--techno-line);
}
.st-key-techno_engine {
    padding: 1rem;
    border-radius: 14px;
    border: 1px solid #00e5ff30;
    background: linear-gradient(145deg, #10304470, #0b1525 70%);
    box-shadow: inset 2px 0 #00e5ff9c;
}
.techno-system {
    display: flex;
    align-items: center;
    gap: .5rem;
    color: #77efd1;
    font: 600 .68rem var(--techno-mono);
    letter-spacing: .025em;
}
.techno-system.is-limited { color: #fbbf80; }
.techno-system .techno-dot { font-size: .85rem; text-shadow: 0 0 12px currentColor; }
[data-testid="stSidebar"] .stButton button, [data-testid="stSidebar"] input {
    font-family: var(--techno-mono);
}
.stApp button[kind="secondary"] { transition: border-color .2s, background-color .2s; }
.stApp button[kind="secondary"]:hover { border-color: var(--techno-cyan); background: #102a3a; }

.st-key-techno_chart, .st-key-techno_news {
    height: 100%;
    background: linear-gradient(153deg, #102035b8, #0a1422c7 70%);
    border: 1px solid var(--techno-line);
    border-radius: 16px;
    padding: clamp(.85rem, 2vw, 1.35rem);
}
.st-key-techno_kpis [data-testid="stMetric"],
.st-key-techno_chart [data-testid="stMetric"] {
    border: 1px solid var(--techno-line);
    border-radius: 13px;
    background: linear-gradient(145deg, #14283bba, #0c1729a8);
    backdrop-filter: blur(14px);
}
.st-key-techno_kpis [data-testid="stMetric"] { box-shadow: inset 0 2px 0 #00e5ff70; }
[data-testid="stMetricValue"] { font-family: var(--techno-mono); font-size: clamp(1.1rem, 2vw, 1.65rem); }
[data-testid="stMetricLabel"] p { color: #b7c8dc; }
.st-key-techno_chart [data-testid="stMetricValue"] { font-size: clamp(.85rem, 1.5vw, 1.15rem); }
[data-testid="stCaptionContainer"] { color: var(--techno-muted); }

.techno-feed { display: grid; gap: .65rem; }
.techno-article {
    display: grid;
    gap: .4rem;
    padding: .75rem .85rem;
    min-width: 0;
    border: 1px solid #344962;
    border-radius: 11px;
    background: #0a1525;
}
.techno-article a { color: #e4effa; text-decoration: none; font-weight: 600; overflow-wrap: anywhere; }
.techno-article a:hover { color: var(--techno-cyan); text-decoration: underline; }
.techno-article-meta {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: .35rem .65rem;
    color: var(--techno-muted);
    font: 400 .66rem var(--techno-mono);
}
.techno-impact {
    border: 1px solid currentColor;
    border-radius: 4px;
    padding: .13rem .38rem;
    color: #abbcd2;
    background: #25364b;
}
.techno-impact.haussier { color: #6ee7b7; background: #12392e; }
.techno-impact.baissier { color: #fda4a0; background: #422433; }

[data-testid="stChatMessage"] {
    background: rgba(15, 23, 42, .78);
    backdrop-filter: blur(14px);
    border: 1px solid #4755698c;
    border-radius: 14px;
    padding: 1.05rem 1.15rem;
}
[data-testid="stChatMessage"]:has(.techno-analysis-label) {
    border-color: #00e5ff64;
    box-shadow: inset 0 1px #00e5ff26;
}
.techno-analysis-label {
    color: #72edff;
    font: 600 .68rem var(--techno-mono);
    letter-spacing: .11em;
}
[data-testid="stBottomBlockContainer"] { background: #080f1beb; backdrop-filter: blur(18px); }
[data-testid="stChatInput"] [data-baseweb="textarea"] {
    background: #101e30;
    border: 1px solid #2d4d69;
    border-radius: 13px;
}
[data-testid="stChatInput"] [data-baseweb="textarea"]:focus-within {
    border-color: var(--techno-cyan);
    box-shadow: 0 0 0 2px #00e5ff22;
}
[data-testid="stChatInputSubmitButton"] { color: var(--techno-cyan); }

@media (max-width: 960px) {
    .st-key-techno_market [data-testid="stHorizontalBlock"],
    .st-key-techno_kpis [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
    .st-key-techno_market [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        flex: 1 1 100%;
    }
    .st-key-techno_quotes [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
    .st-key-techno_kpis [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        flex: 1 1 28%;
    }
}
</style>
""")

AVATARS = {
    role: "data:image/svg+xml;utf8," + quote(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48">{shapes}</svg>'
    )
    for role, shapes in {
        "assistant": (
            '<rect x="2" y="2" width="44" height="44" rx="11" fill="#070C14" stroke="#00E5FF" stroke-width="2"/>'
            '<path d="M12 14h24v6h-9v15h-6V20h-9z" fill="#00E5FF"/>'
            '<path d="M14 15h20" stroke="#B6FAFF" stroke-width="1.5"/>'
        ),
        "user": (
            '<circle cx="24" cy="24" r="21.5" fill="#1E293B" stroke="#475569" stroke-width="2"/>'
            '<path d="m19 16 9 8-9 8" fill="none" stroke="#F8FAFC" stroke-width="2.5" '
            'stroke-linecap="round" stroke-linejoin="round"/>'
        ),
    }.items()
}

QUICK_TICKERS = (("AAPL", "NVDA"), ("BTC-USD", "^FCHI"))
QUICK_QUESTIONS = ("Analyser la volatilité", "Identifier les risques clés", "Résumer la tendance")
TICKER_ALIASES = {
    "apple": "AAPL", "aapl": "AAPL", "nvidia": "NVDA", "nvda": "NVDA",
    "bitcoin": "BTC-USD", "btc": "BTC-USD", "btc-usd": "BTC-USD",
    "cac": "^FCHI", "cac 40": "^FCHI", "^fchi": "^FCHI", "fchi": "^FCHI",
    "microsoft": "MSFT", "msft": "MSFT", "tesla": "TSLA", "tsla": "TSLA",
    "euro": "EURUSD=X", "eur/usd": "EURUSD=X", "eurusd=x": "EURUSD=X",
}
TICKER_ALIAS_PATTERN = re.compile(
    r"(?<!\w)(?:" + "|".join(
        re.escape(alias).replace(r"\ ", r"\s+").replace("/", r"\s*/\s*")
        for alias in sorted(TICKER_ALIASES, key=len, reverse=True)
    ) + r")(?!\w)",
    re.IGNORECASE,
)
NON_TICKER_WORDS = {
    "VAR", "RSI", "SHARPE", "USD", "EUR", "IA", "AI", "WEB", "RSS", "API", "ETF", "CEO", "PE",
    "LE", "LA", "LES", "UN", "UNE", "DE", "DU", "DES", "EN", "ET", "EST", "CE",
    "SUR", "POUR", "QUI", "QUE", "QUOI", "QUEL", "QUELS", "DANS", "PEUX", "AVEC",
    "TU", "ME", "MOI", "SON", "SES", "TOUT", "MERCI", "STP", "SVP", "RISQUE",
    "RATIO", "COURS", "PRIX", "ACTION", "MARCHE", "DEFINE", "WHAT", "THE", "HOW",
    "BCE", "FED", "PER", "PEA", "PIB", "GDP", "BFR", "WACC", "DCF", "SMA", "EMA",
    "TER", "IPC", "TAUX", "MOYEN", "ACHAT", "VENTE", "FAIRE", "FONDS", "CRYPTO", "INDICE",
}


def detect_ticker_from_text(text):
    """Reconnaît les alias explicites, puis les symboles écrits en majuscules."""
    if match := TICKER_ALIAS_PATTERN.search(text):
        alias = re.sub(r"\s*/\s*", "/", " ".join(match.group().lower().split()))
        return TICKER_ALIASES[alias]
    if match := re.search(r"(?<!\w)\$([A-Z]{2,6})(?!\w)", text):
        return match.group(1)
    return next(
        (word for word in re.findall(r"(?<!\w)[A-Z]{2,6}(?!\w)", text) if word not in NON_TICKER_WORDS),
        None,
    )


def select_chat_ticker():
    if ticker := detect_ticker_from_text(st.session_state["chat_prompt"]):
        st.session_state["symbol"] = ticker


@st.cache_resource
def training_lock():
    return Lock()


@st.cache_resource(max_entries=2)
def load_model(version):
    return joblib.load(MODEL_PATH)


@st.cache_data(ttl=300, max_entries=32, show_spinner=False)
def load_market_data(symbol):
    return market_history(symbol, "1y")


@st.cache_data(ttl=600, max_entries=32, show_spinner=False)
def load_news(symbol):
    return fetch_news(symbol, 100)


@st.cache_data(ttl=600, show_spinner=False)
def load_macro_news():
    return scrape_macro_news()


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def load_general_concept(question):
    return scrape_general_concept(question)


def is_macro_question(question):
    query = normalize(question).replace("’", "'")
    current = re.search(r"\b(?:aujourd'hui|actuel\w*|recent\w*|dernie\w*|cette semaine|en ce moment)\b", query)
    market_topic = re.search(
        r"\b(?:marches?|bourse|economie|macro\w*|inflation|taux|emploi|croissance|actualites?|"
        r"bce|fed|financ\w*|indices|conjoncture)\b", query
    )
    if current and market_topic:
        return True
    theoretical = re.search(r"\b(?:comment|pourquoi|explique\w*|definition|c'est quoi|qu'est-ce)\b", query)
    return not theoretical and bool(
        re.search(
            r"\b(?:actualites?|point (?:de )?marche|point macro|tour d'horizon|"
            r"situation economique|etat des marches|bilan economique)\b", query
        )
        or query.strip(" ?!.") in {"marche", "marches", "economie", "bourse", "macro", "macroeconomie", "conjoncture"}
    )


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
        columns = list(getattr(trend, "feature_names_in_", FEATURES))
        if columns == TREND_FEATURES:
            articles = model.get("news_archive", {}).get(symbol, {}).values()
            latest = add_web_features(latest, articles)
        probability = trend.predict_proba(latest[columns])[0, up_class]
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


def escape_markdown(text):
    return re.sub(r"([\\`*_{}\[\]<>|])", r"\\\1", text)


def article_line(article):
    title = escape_markdown(article["title"])
    source = escape_markdown(article["source"])
    url = quote(article["url"], safe=":/?&=+%#;,@!$'~")
    published = article_date(article)
    date = published.strftime("%d/%m/%Y") if published else "Date indisponible"
    line = f"[{title}]({url}) · {source} · {date}"
    if "sentiment" in article:
        line += f" · **{impact_label(article['sentiment'])}**"
    return line


def render_news_cards(articles):
    cards = []
    for article in articles[:5]:
        impact = impact_label(article["sentiment"])
        published = article_date(article)
        date = published.strftime("%d/%m/%Y") if published else "Date indisponible"
        title = escape(article["title"])
        url = escape(article["url"], quote=True)
        headline = f'<a href="{url}" target="_blank" rel="noopener noreferrer">{title}</a>'
        cards.append(
            '<article class="techno-article">'
            f'{headline}<div class="techno-article-meta">'
            f'<span>{escape(article["source"])} · {date}</span>'
            f'<span class="techno-impact {impact.lower()}">{impact.upper()}</span>'
            '</div></article>'
        )
    st.html('<div class="techno-feed">' + "".join(cards) + '</div>')


def render_chat_message(role, content):
    with st.chat_message(role, avatar=AVATARS[role]):
        if role == "assistant":
            st.html('<div class="techno-analysis-label">TECHNO • ANALYSE IA</div>')
            content = content.replace("Score FinPilot", "Score TECHNO").replace(
                "Fonctionnement de FinPilot", "Fonctionnement de TECHNO"
            ).replace("FinPilot calcule", "TECHNO calcule")
        st.markdown(content)


def general_reply(question):
    card, similarity = find_best_card(question)
    reference = load_general_concept(question) if similarity < CONFIDENCE_THRESHOLD else None
    sections = []
    if card is not None and similarity >= 0.12:
        label = "Fiche proche · " if similarity < CONFIDENCE_THRESHOLD else ""
        sections.append(f"**{label}{card.titre}**\n\n{card.contenu}")
    if reference:
        title = escape_markdown(reference["title"])
        summary = escape_markdown(reference["summary"])
        sections.append(f"**Complément Wikipédia · {title}**\n\n{summary}\n\n[Lire l'article]({reference['url']})")
    return "\n\n".join(sections) or "Je n’ai pas trouvé de fiche financière suffisamment proche. Pouvez-vous préciser le terme ou le mécanisme à expliquer ?"


def macro_reply():
    lines = ["**Point marché · Variation depuis la clôture précédente**"]
    for symbol, name in (("^FCHI", "CAC 40"), ("^GSPC", "S&P 500"), ("BTC-USD", "Bitcoin")):
        try:
            close = load_market_data(symbol)["Close"].dropna()
            if len(close) < 2:
                raise ValueError("Deux clôtures sont nécessaires.")
            change = close.iloc[-1] / close.iloc[-2] - 1
            lines.append(f"- **{name} ({symbol})** · {change:+.2%} au {close.index[-1]:%d/%m/%Y}")
        except Exception:
            lines.append(f"- **{name} ({symbol})** · Données indisponibles")
    try:
        headlines = load_macro_news()
    except NewsUnavailable:
        headlines = []
    lines.extend(["", "**Actualité macroéconomique · Google News France**"])
    lines.extend([f"- {article_line(article)}" for article in headlines] or ["Aucun titre disponible."])
    return "\n".join(lines)


def assistant_reply(question, symbol, indicators, news):
    query = normalize(question)
    news_summary = "Aucun titre récent disponible."
    if news:
        news_summary = "**Derniers titres et sentiment estimé**\n\n" + "\n".join(
            f"- {article_line(article)}" for article in news[:3]
        )
    if indicators is None:
        return "\n\n".join([
            f"Les indicateurs de marché sont indisponibles pour **{symbol}**." if symbol
            else "Sélectionnez un actif à analyser.", news_summary,
        ])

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
        f"Score TECHNO {format_value(data['score'], '.0f')}/100, "
        f"Sharpe {format_value(data['sharpe'], '.2f')}, "
        f"drawdown maximal sur 30 jours {format_value(data['drawdown'], '.1%')}."
    )
    anomaly = {
        True: "Le détecteur signale une configuration de marché atypique.",
        False: "Le détecteur ne signale aucune anomalie sur la dernière observation.",
        None: "Le détecteur d'anomalies est indisponible pour cette observation.",
    }[data["anomaly"]]
    summary = [trend, risk] if "tendance" in query or "rsi" in query else [risk, trend]
    return "\n\n".join([f"**{symbol} · Données au {date}**", *summary, anomaly, news_summary])


st.session_state.setdefault("symbol", "AAPL")
st.session_state.setdefault("messages", [])
st.session_state.setdefault("training_attempted", False)

with st.sidebar:
    with st.container(key="techno_engine"):
        st.subheader("Moteur IA TECHNO")
        web_status = st.container()
        status = st.container()
        retrain = st.button("Scrapper & Réentraîner maintenant", key="retrain", width="stretch")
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

st.html(
    '<header class="techno-hero">'
    f'<img src="{AVATARS["assistant"]}" alt="">'
    '<div><h1>TECHNO</h1><p>Terminal IA FinTech</p></div>'
    '</header>'
)

if symbol and not re.fullmatch(r"[A-Z0-9.^=\-]{1,24}", symbol):
    st.warning("Saisissez un symbole financier valide.")
    symbol = ""

batch = None
if symbol:
    if retrain:
        load_news.clear(symbol)
    try:
        with st.spinner(f"Collecte des actualités de {symbol}…"):
            batch = load_news(symbol)
    except NewsUnavailable:
        pass

def current_model():
    if MODEL_PATH.exists():
        return load_model(MODEL_PATH.stat().st_mtime_ns)
    return None


model = None
with status:
    try:
        model = current_model()
    except Exception as exc:
        st.warning(f"Chargement du modèle impossible · {exc}")
    needs_training = model is None or list(model["trend"].feature_names_in_) != TREND_FEATURES
    if retrain or (needs_training and not st.session_state.training_attempted):
        st.session_state.training_attempted = True
        try:
            with st.spinner("Collecte des titres et entraînement sur cinq ans de cours…"):
                with training_lock():
                    model = current_model()
                    if retrain or model is None or list(model["trend"].feature_names_in_) != TREND_FEATURES:
                        model = train_models({symbol: batch} if batch is not None else None)
            if retrain:
                load_market_data.clear()
        except Exception as exc:
            st.warning(f"Entraînement indisponible · {exc}")
    if model is not None and batch is not None and model.get("news_fetched_at", {}).get(symbol, "") < batch[1]:
        try:
            with training_lock():
                model = update_online(symbol, *batch)
        except Exception as exc:
            st.warning(f"Apprentissage des titres indisponible · {exc}")
    if model is None:
        st.error("Moteur indisponible")
    else:
        meta = model["meta"]
        st.metric("Précision sur le test chronologique", format_value(meta["accuracy"], ".1%"))
        st.caption(f"Entraîné le {meta['trained_at'][:10]} · {', '.join(meta['assets'])}")
        if "articles_scraped" in meta:
            st.caption(f"{meta['articles_scraped']} titres uniques collectés · {meta['articles_learned']} appris")
        if meta.get("news_test_samples"):
            st.caption(
                f"Test sur séances avec actualités · {meta['news_test_accuracy']:.1%} "
                f"sur {meta['news_test_samples']} observations"
            )

with web_status:
    system_label = "SYSTÈME EN LIGNE" if model is not None else "MOTEUR INDISPONIBLE"
    web_label = "WEB ACTIF" if batch is not None else "FLUX WEB INDISPONIBLES"
    state_class = "" if model is not None and batch is not None else " is-limited"
    st.html(
        f'<div class="techno-system{state_class}">'
        f'<span class="techno-dot" aria-hidden="true">●</span>{system_label} • {web_label}</div>'
    )

news = score_articles(batch[0][:12], model.get("sentiment_model") if model else None) if batch else []
news_score = float(np.mean([article["sentiment"] for article in news])) if news else np.nan
indicators = None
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
    if model is not None and symbol not in model["meta"]["assets"]:
        st.caption("Actif hors du périmètre d'entraînement. Les signaux IA sont extrapolés.")
    market_cards = (
        ("Dernier cours", format_value(close.iloc[-1], ",.2f")),
        ("Variation période", format_value(close.iloc[-1] / close.iloc[0] - 1, "+.2%")),
        ("Plus haut", format_value(recent["High"].max(), ",.2f")),
        ("Plus bas", format_value(recent["Low"].min(), ",.2f")),
        ("Volatilité annualisée", format_value(data["volatility"], ".1%")),
    )
    risk_cards = (
        ("Score de Risque TECHNO /100", format_value(data["score"], ".0f"),
         "50 % rang de volatilité sur un an, 30 % drawdown sur 30 jours (plafond de 20 %), "
         "20 % VaR à 95 % (plafond de 5 %). Un score élevé indique un risque plus marqué."),
        ("Probabilité haussière IA", format_value(data["probability"], ".1%"),
         "Estimation du modèle pour les cinq prochaines séances."),
        ("Ratio de Sharpe", format_value(data["sharpe"], ".2f"),
         "Annualisé sur les rendements des 30 derniers jours, avec un taux sans risque nul."),
        ("Drawdown max. (30j)", format_value(data["drawdown"], ".1%"),
         "Plus fort recul de clôture depuis un sommet des 30 derniers jours."),
        ("Sentiment Web (Live)", format_value(news_score, "+.2f"),
         "Moyenne des scores des titres récents, de −1 à +1. Le score décrit le ton des titres."),
    )
    with st.container(key="techno_kpis"):
        for column, (label, value, help_text) in zip(st.columns(5), risk_cards):
            column.metric(label, value, help=help_text, border=True, height="stretch")
    if data["anomaly"]:
        st.warning("Anomalie de marché détectée sur la dernière observation.")

    price_chart = go.Figure(go.Scatter(
        x=close.index, y=close, mode="lines", name="Clôture ajustée",
        line={"color": "#00E5FF", "width": 2.5, "shape": "spline"},
        fill="tozeroy",
        fillgradient={
            "type": "vertical",
            "colorscale": [[0, "rgba(0, 229, 255, 0.015)"], [1, "rgba(0, 229, 255, 0.28)"]],
        },
        hovertemplate="%{x|%d %b %Y}<br>%{y:,.2f}<extra></extra>",
    ))
    price_chart.update_layout(
        height=375, margin={"l": 12, "r": 20, "t": 16, "b": 12},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "JetBrains Mono, monospace", "color": "#A7B9CF", "size": 11},
        hovermode="x unified", showlegend=False,
        hoverlabel={"bgcolor": "#0B1929", "bordercolor": "#246577", "font": {"color": "#EDF6FF"}},
        xaxis={"gridcolor": "rgba(148, 163, 184, 0.07)", "zeroline": False, "tickformat": "%d/%m"},
        yaxis={"gridcolor": "rgba(148, 163, 184, 0.09)", "zeroline": False,
               "rangemode": "normal", "side": "right"},
    )

if symbol:
    with st.container(key="techno_market"):
        if indicators is not None:
            chart_column, news_column = st.columns((2.3, 1), gap="medium")
            with chart_column.container(key="techno_chart"):
                st.subheader(f"{symbol} · Marché sur 30 jours")
                st.caption(f"Clôtures ajustées du {close.index[0]:%d/%m/%Y} au {close.index[-1]:%d/%m/%Y}.")
                with st.container(key="techno_quotes"):
                    for column, (label, value) in zip(st.columns(5), market_cards):
                        column.metric(label, value, border=True)
                st.plotly_chart(
                    price_chart, width="stretch", theme=None, config={"displaylogo": False},
                    alt=f"Évolution du cours de clôture de {symbol} sur 30 jours",
                )
        else:
            news_column = st.container()
            with st.container(key="techno_kpis"):
                st.metric("Sentiment Web (Live)", format_value(news_score, "+.2f"), border=True)
        with news_column.container(key="techno_news"):
            st.subheader("Flux d’actualités")
            if news:
                render_news_cards(news)
            else:
                st.caption("Aucun article disponible pour cet actif.")

st.divider()
st.subheader("Assistant TECHNO")
quick_prompt = None
for column, question, key in zip(st.columns(3), QUICK_QUESTIONS, ("volatility", "risks", "trend")):
    if column.button(question, key=f"quick_{key}", width="stretch"):
        quick_prompt = question

for message in st.session_state.messages:
    render_chat_message(message["role"], message["content"])

chat_prompt = st.chat_input(
    "Interroger TECHNO sur un actif, le marché ou un concept…",
    key="chat_prompt", on_submit=select_chat_ticker,
)
prompt = chat_prompt or quick_prompt
if prompt:
    if not chat_prompt or detect_ticker_from_text(prompt):
        answer = assistant_reply(prompt, symbol, indicators, news)
    elif is_macro_question(prompt):
        answer = macro_reply()
    else:
        answer = general_reply(prompt)
    for role, content in (("user", prompt), ("assistant", answer)):
        st.session_state.messages.append({"role": role, "content": content})
        render_chat_message(role, content)

if st.session_state.messages and st.button("Effacer la conversation"):
    st.session_state.messages = []
    st.rerun()
