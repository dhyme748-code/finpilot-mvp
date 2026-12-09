"""Conversation and analysis shared by the two MECA interfaces."""

import re
from urllib.parse import quote

import numpy as np
import pandas as pd

from knowledge_base import CONFIDENCE_THRESHOLD, extract_sourced_sentences, find_best_card, normalize
from train_model import ANOMALY_FEATURES, FEATURES, TREND_FEATURES, add_web_features, compute_features, trading_days
from web_scraper import NewsUnavailable, academic_search_terms, article_date, impact_label, read_scraped_corpus, score_articles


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
    "SSRN", "ARXIV", "PDF", "USA",
}

def is_academic_question(question):
    return bool(re.search(
        r"\b(?:ssrn|arxiv|recherches?|etudes?|papiers?|articles? scientifiques?|academiques?|quant)\b",
        normalize(question),
    ))

def detect_ticker_from_text(text):
    """Reconnaît les alias explicites, puis les symboles écrits en majuscules."""
    if match := TICKER_ALIAS_PATTERN.search(text):
        alias = re.sub(r"\s*/\s*", "/", " ".join(match.group().lower().split()))
        return TICKER_ALIASES[alias]
    for symbol in re.findall(r"(?<!\w)\$([A-Z]{2,6})(?!\w)", text):
        if symbol not in NON_TICKER_WORDS:
            return symbol
    return next(
        (word for word in re.findall(r"(?<!\w)[A-Z]{2,6}(?!\w)", text) if word not in NON_TICKER_WORDS),
        None,
    )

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
    return format(value, spec) if value is not None and np.isfinite(value) else "Indisponible"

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

def general_reply(question, *, web_found=False, concept_loader=None, sources=None):
    card, similarity = find_best_card(question)
    reference = concept_loader(question) if concept_loader and similarity < CONFIDENCE_THRESHOLD and not web_found else None
    sections = []
    if card is not None and similarity >= 0.12:
        label = "Fiche proche · " if similarity < CONFIDENCE_THRESHOLD else ""
        sections.append(f"**{label}{card.titre}**\n\n{card.contenu}")
    if reference:
        if sources is not None:
            sources.append({"title": reference["title"], "url": reference["url"], "meta": "Wikip?dia"})
        title = escape_markdown(reference["title"])
        summary = escape_markdown(reference["summary"])
        sections.append(f"**Complément Wikipédia · {title}**\n\n{summary}\n\n[Lire l'article]({reference['url']})")
    if web_found:
        return "\n\n".join(sections)
    return "\n\n".join(sections) or "Je n’ai pas trouvé de fiche financière suffisamment proche. Pouvez-vous préciser le terme ou le mécanisme à expliquer ?"

def corpus_pages():
    try:
        return read_scraped_corpus()
    except (OSError, ValueError):
        return []

def web_synthesis(question, live_pages, archive, model, *, sources_out=None):
    extracts = extract_sourced_sentences(question, live_pages)
    from_web = bool(extracts)
    if not extracts:
        recent_pages = sorted(archive, key=lambda page: page.get("date") or "", reverse=True)[:80]
        extracts = extract_sourced_sentences(question, recent_pages)
    if not extracts:
        return ""
    classifier = model.get("sentiment_model") if model else None
    scored = score_articles([{"title": item["sentence"]} for item in extracts], classifier)
    score = float(np.mean([row["sentiment"] for row in scored]))
    origin = "pages consultées en direct" if from_web else "mémoire web locale"
    sources = {}
    lines = [f"**Synthèse web · {origin}**", ""]
    for item in extracts:
        if sources_out is not None and item["url"] not in sources:
            sources_out.append({"title": item["title"], "url": item["url"], "meta": item["source"]})
        number = sources.setdefault(item["url"], (len(sources) + 1, item["title"]))[0]
        lines.append(f"- « {escape_markdown(item['sentence'])} » [{number}]")
    lines.extend(["", f"**Sentiment des extraits · {score:+.2f} / 1 · {impact_label(score)}**", "", "**Sources**", ""])
    for url, (number, title) in sources.items():
        target = quote(url, safe=":/?&=+%#;,@!$'~")
        lines.append(f"- [{number}. {escape_markdown(title)}]({target})")
    return "\n".join(lines)

def academic_reply(question, papers):
    if not papers:
        return "Aucune étude exploitable n’a été récupérée depuis arXiv ou SSRN pour cette recherche."
    lines = ["**Recherche financière · Prépublications**"]
    terms = " ".join(academic_search_terms(question))
    for paper in papers:
        url = quote(paper["url"], safe=":/?&=+%#;,@!$'~")
        title = escape_markdown(paper["title"])
        authors = escape_markdown(", ".join(paper["authors"])) or "Auteurs non renseignés"
        date = escape_markdown((paper["date"] or "Date non renseignée").split("T", 1)[0])
        selected = extract_sourced_sentences(f"{terms} results findings conclude show evidence", [paper], top_k=2)
        if selected:
            summary = " ".join(item["sentence"] for item in selected)
        else:
            parts = re.split(r"(?<=[.!?])\s+", paper["abstract"])
            summary = " ".join(parts[-2:])
        pdf = f" · [PDF]({paper['pdf_url']})" if paper.get("pdf_url") else ""
        excerpt_label = "Extrait du résultat de recherche" if paper.get("search_excerpt") else "Extrait du résumé"
        lines.append(
            f"**[{title}]({url})**\n\n"
            f"{paper['source']} · {date} · {authors}{pdf}\n\n"
            f"**{excerpt_label}** · {escape_markdown(summary)}"
        )
    return "\n\n".join(lines)

def macro_reply(market_loader, news_loader, *, sources=None):
    lines = ["**Point marché · Variation depuis la clôture précédente**"]
    for symbol, name in (("^FCHI", "CAC 40"), ("^GSPC", "S&P 500"), ("BTC-USD", "Bitcoin")):
        try:
            close = market_loader(symbol)["Close"].dropna()
            if len(close) < 2:
                raise ValueError("Deux clôtures sont nécessaires.")
            change = close.iloc[-1] / close.iloc[-2] - 1
            lines.append(f"- **{name} ({symbol})** · {change:+.2%} au {close.index[-1]:%d/%m/%Y}")
        except Exception:
            lines.append(f"- **{name} ({symbol})** · Données indisponibles")
    try:
        headlines = news_loader()
    except NewsUnavailable:
        headlines = []
    if sources is not None:
        sources.extend({"title": row["title"], "url": row["url"], "meta": row["source"]} for row in headlines)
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
        f"Score MECA {format_value(data['score'], '.0f')}/100, "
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
