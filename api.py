"""Backend FastAPI de MECA, indépendant de Streamlit."""

import logging
import re
from functools import lru_cache
from math import isfinite
from typing import Literal
from urllib.parse import urlsplit

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import chat_engine as engine
import db
from knowledge_base import normalize
from train_model import MODEL_PATH, fetch_news, market_history
from web_scraper import (
    NewsUnavailable, deep_web_scrape, score_articles, scrape_academic_papers,
    scrape_general_concept, scrape_macro_news,
)

app = FastAPI(title="MECA API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
logger = logging.getLogger(__name__)


class Turn(BaseModel):
    role: str
    content: str = Field(max_length=100_000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[Turn] = Field(default_factory=list, max_length=100)


class FeedbackRequest(BaseModel):
    rating: Literal[-1, 1]
    ticker: str | None = Field(default=None, max_length=20)
    question: str | None = Field(default=None, max_length=1000)
    reply_excerpt: str | None = Field(default=None, max_length=2000)
    comment: str | None = Field(default=None, max_length=500)


class Source(BaseModel):
    title: str
    url: str
    meta: str


class MarketData(BaseModel):
    """Les champs change_pct, bullish_prob et volatility sont en points de pourcentage."""

    ticker: str
    price: float
    change_pct: float
    risk_score: float | None
    bullish_prob: float | None
    sharpe: float | None
    volatility: float | None
    dates: list[str]
    closes: list[float]


class ChatResponse(BaseModel):
    reply: str
    sources: list[Source]
    market_data: MarketData | None = None


@app.get("/")
@app.get("/health")
def health():
    return {"status": "ok", "engine": "MECA", "db_configured": db.is_configured()}


@app.post("/api/feedback")
def feedback(request: FeedbackRequest):
    if not db.is_configured():
        raise HTTPException(503, "Base de données non configurée.")
    try:
        db.save_feedback(
            request.rating,
            ticker=request.ticker.strip().upper() if request.ticker else None,
            question=request.question.strip() if request.question else None,
            reply_excerpt=request.reply_excerpt.strip() if request.reply_excerpt else None,
            comment=request.comment.strip() if request.comment else None,
        )
    except Exception:
        logger.exception("Impossible d'enregistrer le retour qualité")
        raise HTTPException(503, "Enregistrement indisponible.")
    return {"status": "ok"}


@lru_cache(maxsize=2)
def load_model(version):
    return joblib.load(MODEL_PATH)


def current_model():
    try:
        return load_model(MODEL_PATH.stat().st_mtime_ns)
    except Exception:
        logger.exception("Impossible de charger le modèle local")
        return None


def market_data(symbol, indicators):
    def finite(value, multiplier=1):
        return float(value) * multiplier if isfinite(value) else None

    closes = indicators["recent"]["Close"]
    return MarketData(
        ticker=symbol, price=float(closes.iloc[-1]),
        change_pct=float((closes.iloc[-1] / closes.iloc[0] - 1) * 100),
        risk_score=finite(indicators["score"]), bullish_prob=finite(indicators["probability"], 100),
        sharpe=finite(indicators["sharpe"]), volatility=finite(indicators["volatility"], 100),
        dates=[date.date().isoformat() for date in closes.index], closes=closes.tolist(),
    )


def referenced_ticker(message, history):
    ticker = engine.detect_ticker_from_text(message)
    if ticker or not re.search(r"\b(?:son|ses|cet actif|cette action|ce titre|elle|lui)\b", normalize(message)):
        return ticker
    return engine.conversation_context(history, message)["last_ticker"]


def _read_news_fallback(ticker, limit):
    if not db.is_configured():
        return []
    try:
        return db.read_market_news(ticker, limit=limit)
    except Exception:
        logger.warning("Lecture de secours market_news impossible pour %s", ticker, exc_info=True)
        return []


def _symbol_news(ticker, model, limit=10):
    try:
        articles, _ = fetch_news(ticker)
    except NewsUnavailable:
        articles = _read_news_fallback(ticker, limit=limit)
    if not articles:
        articles = _read_news_fallback(ticker, limit=limit)
    return score_articles(articles, model.get("sentiment_model") if model else None)


def load_macro_news():
    try:
        return scrape_macro_news()
    except NewsUnavailable:
        cached = _read_news_fallback("MACRO", limit=6)
        if cached:
            return cached
        raise


def academic_response(message):
    try:
        papers = scrape_academic_papers(message)
    except Exception:
        logger.exception("Recherche académique indisponible")
        papers = []
    sources = [
        {"title": paper["title"], "url": paper["url"], "meta": " · ".join(
            filter(None, (paper["source"], paper.get("date", "")[:10], ", ".join(paper.get("authors", []))))
        )}
        for paper in papers
    ]
    return engine.academic_reply(message, papers), sources


def market_response(message, ticker, model, *, focus=None):
    news = _symbol_news(ticker, model) if focus not in {"risk", "trend"} else []
    indicators = None
    data = None
    try:
        indicators = engine.market_indicators(market_history(ticker, "1y"), ticker, model)
        data = market_data(ticker, indicators)
    except Exception:
        logger.info("Données de marché indisponibles pour %s", ticker, exc_info=True)
    limit = 5 if focus in {"news", "detail"} else 3
    sources = [
        {"title": article["title"], "url": article["url"], "meta": article["source"]}
        for article in news[:limit]
    ]
    return engine.assistant_reply(message, ticker, indicators, news, focus=focus), sources, data


def comparison_response(symbols, model):
    chosen = symbols[:3]
    indicators_map = {}
    news_map = {}
    sources = []
    first_data = None
    for symbol in chosen:
        try:
            indicators = engine.market_indicators(market_history(symbol, "1y"), symbol, model)
            indicators_map[symbol] = indicators
            if first_data is None:
                first_data = market_data(symbol, indicators)
        except Exception:
            logger.info("Données de marché indisponibles pour %s", symbol, exc_info=True)
            indicators_map[symbol] = None
        news = _symbol_news(symbol, model, limit=5)
        news_map[symbol] = news
        if news:
            sources.append({"title": news[0]["title"], "url": news[0]["url"], "meta": news[0]["source"]})
    return engine.comparison_reply(chosen, indicators_map, news_map), sources, first_data


def public_sources(sources):
    unique = {}
    for source in sources:
        try:
            parts = urlsplit(source["url"])
        except ValueError:
            continue
        if parts.scheme in {"http", "https"} and parts.hostname and not parts.username:
            unique.setdefault(source["url"], Source(**source))
    return list(unique.values())


def _with_greeting(reply, has_greeting):
    if not has_greeting or not reply:
        return reply
    if re.match(r"^(?:bonjour|bonsoir|salut|hello|hey|coucou)\b", reply.lstrip(), re.IGNORECASE):
        return reply
    return f"{engine.greeting_prefix_text()}{reply}"


def _comparison_tickers(message, tickers, intent, ctx):
    wants_compare = intent == "comparison" or engine.is_comparison_hint(message)
    if not wants_compare:
        return []
    if len(tickers) >= 2:
        return tickers[:3]
    if len(tickers) == 1 and ctx["last_ticker"] and ctx["last_ticker"] != tickers[0]:
        return [ctx["last_ticker"], tickers[0]]
    if not tickers and len(ctx["recent_tickers"]) >= 2:
        return ctx["recent_tickers"][:2]
    return []


def _reply_focus(intent, message):
    if intent in engine.FOLLOWUP_FOCUS:
        return engine.FOLLOWUP_FOCUS[intent]
    if intent == "followup_detail":
        return "detail"
    norm = normalize(message)
    if len(norm.split()) <= 8 and "pourquoi" not in norm:
        if re.search(r"\b(?:risque|volatilit\w*|var|sharpe|drawdown)\b", norm):
            return "risk"
        if re.search(r"\b(?:tendance|rsi|hauss\w*|baiss\w*|momentum)\b", norm):
            return "trend"
        if re.search(r"\b(?:actus?|actualites?|news|titres?|sentiment)\b", norm):
            return "news"
    return None


@app.post("/api/chat", response_model=ChatResponse, response_model_exclude_unset=True)
def chat(request: ChatRequest):
    raw_message = request.message.strip()
    if not raw_message:
        raise HTTPException(422, "Le message est vide.")

    has_greeting, message = engine.strip_greeting(raw_message)
    ctx = engine.conversation_context(request.history, raw_message)
    intent, _ = engine.classify_intent(message)
    tickers = engine.detect_tickers_from_text(message)

    if engine.is_academic_question(message):
        reply, sources = academic_response(message)
        return ChatResponse(reply=_with_greeting(reply, has_greeting), sources=public_sources(sources))

    model = current_model()
    compare_list = _comparison_tickers(message, tickers, intent, ctx)
    if len(compare_list) >= 2:
        reply, sources, data = comparison_response(compare_list, model)
        result = ChatResponse(reply=_with_greeting(reply, has_greeting), sources=public_sources(sources))
        if data is not None:
            result.market_data = data
        return result

    is_macro = engine.is_macro_question(message)

    # Discussion courante et suivi rapide du fil : aucun scraping inutile.
    if not tickers and not is_macro:
        if intent in engine.CONVERSATIONAL_INTENTS:
            reply = engine.conversational_reply(intent, ctx=ctx, message=message)
            return ChatResponse(reply=_with_greeting(reply, has_greeting), sources=[])
        if intent == "followup_summarize":
            reply = engine.summarize_reply(ctx["last_reply"], ctx["last_ticker"])
            return ChatResponse(reply=_with_greeting(reply, has_greeting), sources=[])
        if intent == "followup_simplify":
            reply = engine.simplify_reply(ctx["last_reply"], ctx["last_ticker"])
            return ChatResponse(reply=_with_greeting(reply, has_greeting), sources=[])
        if intent in engine.FOLLOWUP_FOCUS:
            if ctx["last_ticker"]:
                reply, sources, data = market_response(
                    message, ctx["last_ticker"], model, focus=engine.FOLLOWUP_FOCUS[intent],
                )
                result = ChatResponse(reply=_with_greeting(reply, has_greeting), sources=public_sources(sources))
                if data is not None:
                    result.market_data = data
                return result
            return ChatResponse(
                reply="De quel actif parles-tu exactement ? Donne-moi un nom ou un ticker (par exemple *AAPL*, *NVDA*, *CAC 40* ou *Bitcoin*).",
                sources=[],
            )
        if intent == "followup_detail":
            if ctx["last_ticker"] and not ctx["last_topic_is_concept"]:
                reply, sources, data = market_response(message, ctx["last_ticker"], model, focus="detail")
                result = ChatResponse(reply=_with_greeting(reply, has_greeting), sources=public_sources(sources))
                if data is not None:
                    result.market_data = data
                return result
            if not ctx["last_user_message"]:
                return ChatResponse(
                    reply="Quel sujet ou quel actif veux-tu que j’approfondisse ?",
                    sources=[],
                )

    search_query = (
        f"{ctx['last_user_message']} {message}"
        if intent == "followup_detail" and ctx["last_user_message"] and not tickers
        else message
    )
    ticker = tickers[0] if tickers else referenced_ticker(message, request.history)
    focus = _reply_focus(intent, message) if ticker else None

    if ticker and focus in {"risk", "trend", "news"}:
        reply, sources, data = market_response(message, ticker, model, focus=focus)
        result = ChatResponse(reply=_with_greeting(reply, has_greeting), sources=public_sources(sources))
        if data is not None:
            result.market_data = data
        return result

    try:
        pages = deep_web_scrape(search_query)
    except Exception:
        logger.exception("Recherche web indisponible")
        pages = []
    web_sources = []
    synthesis = engine.web_synthesis(search_query, pages, [], model, sources_out=web_sources)
    if not synthesis:
        synthesis = engine.web_synthesis(search_query, [], engine.corpus_pages(), model, sources_out=web_sources)
    data = None
    if ticker:
        reply, sources, data = market_response(message, ticker, model, focus=focus)
    else:
        sources = []
        if is_macro:
            point = engine.macro_reply(
                lambda symbol: market_history(symbol, "1y"), load_macro_news, sources=sources,
            )
            reply = "\n\n".join(filter(None, (point, engine.general_reply(search_query, web_found=True))))
        else:
            reply = engine.general_reply(
                search_query, web_found=bool(synthesis), concept_loader=scrape_general_concept, sources=sources,
            )
    result = ChatResponse(
        reply=_with_greeting("\n\n".join(filter(None, (reply, synthesis))), has_greeting),
        sources=public_sources(sources + web_sources),
    )
    if data is not None:
        result.market_data = data
    return result
