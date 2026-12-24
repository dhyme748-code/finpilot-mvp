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
    if ticker or not re.search(r"\b(?:son|ses|cet actif|cette action|ce titre)\b", normalize(message)):
        return ticker
    for turn in reversed(history):
        if turn.role == "user" and not engine.is_academic_question(turn.content):
            ticker = engine.detect_ticker_from_text(turn.content)
            if ticker:
                return ticker
    return None


def _read_news_fallback(ticker, limit):
    if not db.is_configured():
        return []
    try:
        return db.read_market_news(ticker, limit=limit)
    except Exception:
        logger.warning("Lecture de secours market_news impossible pour %s", ticker, exc_info=True)
        return []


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


def market_response(message, ticker, model):
    try:
        articles, _ = fetch_news(ticker)
    except NewsUnavailable:
        articles = _read_news_fallback(ticker, limit=10)
    if not articles:
        articles = _read_news_fallback(ticker, limit=10)
    news = score_articles(articles, model.get("sentiment_model") if model else None)
    indicators = None
    data = None
    try:
        indicators = engine.market_indicators(market_history(ticker, "1y"), ticker, model)
        data = market_data(ticker, indicators)
    except Exception:
        logger.info("Données de marché indisponibles pour %s", ticker, exc_info=True)
    sources = [
        {"title": article["title"], "url": article["url"], "meta": article["source"]}
        for article in news[:3]
    ]
    return engine.assistant_reply(message, ticker, indicators, news), sources, data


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


@app.post("/api/chat", response_model=ChatResponse, response_model_exclude_unset=True)
def chat(request: ChatRequest):
    message = request.message.strip()
    if not message:
        raise HTTPException(422, "Le message est vide.")
    if engine.is_academic_question(message):
        reply, sources = academic_response(message)
        return ChatResponse(reply=reply, sources=public_sources(sources))

    ticker = referenced_ticker(message, request.history)
    model = current_model()
    try:
        pages = deep_web_scrape(message)
    except Exception:
        logger.exception("Recherche web indisponible")
        pages = []
    web_sources = []
    synthesis = engine.web_synthesis(message, pages, [], model, sources_out=web_sources)
    if not synthesis:
        synthesis = engine.web_synthesis(message, [], engine.corpus_pages(), model, sources_out=web_sources)
    data = None
    if ticker:
        reply, sources, data = market_response(message, ticker, model)
    else:
        sources = []
        if engine.is_macro_question(message):
            point = engine.macro_reply(
                lambda symbol: market_history(symbol, "1y"), load_macro_news, sources=sources,
            )
            reply = "\n\n".join(filter(None, (point, engine.general_reply(message, web_found=True))))
        else:
            reply = engine.general_reply(
                message, web_found=bool(synthesis), concept_loader=scrape_general_concept, sources=sources,
            )
    result = ChatResponse(
        reply="\n\n".join(filter(None, (reply, synthesis))),
        sources=public_sources(sources + web_sources),
    )
    if data is not None:
        result.market_data = data
    return result
