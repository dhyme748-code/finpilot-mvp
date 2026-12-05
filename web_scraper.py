"""Collecte RSS publique et sentiment financier bilingue."""

import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
from urllib.parse import urlsplit
from xml.etree import ElementTree

import requests
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

from knowledge_base import query_terms

NAMES = {
    "^FCHI": "CAC 40", "BTC-USD": "Bitcoin", "AAPL": "Apple",
    "NVDA": "Nvidia", "MSFT": "Microsoft", "EURUSD=X": "EUR/USD",
}
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/rss+xml, application/xml, text/xml;q=0.9, text/html;q=0.8",
}
POSITIVE = (
    "beats estimates", "raises guidance", "record profit", "record revenue", "price surge",
    "shares rise", "stock jumps", "growth accelerates", "buyback", "upgrade", "rally",
    "en hausse", "bondit", "rebond", "benefice record", "depasse les attentes",
    "releve ses previsions", "croissance accelere", "rachat d actions",
)
NEGATIVE = (
    "misses estimates", "cuts guidance", "profit warning", "shares fall", "stock plunges",
    "revenue drops", "bankruptcy", "downgrade", "selloff", "default risk", "loss widens",
    "en baisse", "chute", "plonge", "faillite", "abaisse ses previsions",
    "avertissement sur resultats", "sous les attentes", "pertes se creusent",
)
NEUTRAL = (
    "announces earnings date", "publishes annual report", "market calendar", "shares unchanged",
    "annonce la date des resultats", "publie son rapport annuel", "calendrier boursier",
    "cours stable",
)


class NewsUnavailable(RuntimeError):
    """Aucun des deux flux RSS n'a répondu avec un document exploitable."""


def normalize(text):
    text = unicodedata.normalize("NFKD", text.casefold())
    return " ".join(re.findall(r"\w+", "".join(c for c in text if not unicodedata.combining(c))))


def lexical_score(title):
    title = f" {normalize(title)} "
    positive = sum(f" {phrase} " in title for phrase in POSITIVE)
    negative = sum(f" {phrase} " in title for phrase in NEGATIVE)
    return (positive - negative) / max(1, positive + negative)


def weak_label(title):
    score = lexical_score(title)
    if score:
        return 1 if score > 0 else -1
    title = f" {normalize(title)} "
    return 0 if any(f" {phrase} " in title for phrase in NEUTRAL) else None


@lru_cache(maxsize=1)
def seed_sentiment_model():
    titles = [*NEGATIVE, *NEUTRAL, *POSITIVE]
    labels = [-1] * len(NEGATIVE) + [0] * len(NEUTRAL) + [1] * len(POSITIVE)
    # Un vocabulaire fixe préserve les coefficients entre deux appels partial_fit.
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), strip_accents="unicode")
    classifier = SGDClassifier(loss="log_loss", random_state=42)
    classifier.fit(vectorizer.fit_transform(titles), labels)
    return vectorizer, classifier


def article_key(article):
    return normalize(article["title"])


def impact_label(score):
    if score > 0.2:
        return "Haussier"
    if score < -0.2:
        return "Baissier"
    return "Neutre"


def article_date(article):
    return datetime.fromisoformat(article["date"]) if article["date"] else None


def _read_feed(url, params, fallback_source):
    response = requests.get(url, params=params, headers=HEADERS, timeout=(4, 8))
    response.raise_for_status()
    root = ElementTree.fromstring(response.content)
    channel = root.find("channel")
    if channel is None:
        raise ValueError(f"Flux RSS invalide pour {fallback_source}.")
    articles = []
    for item in channel.findall("item"):
        title = BeautifulSoup(item.findtext("title", ""), "html.parser").get_text(" ", strip=True)
        link = item.findtext("link", "").strip()
        try:
            target = urlsplit(link)
            valid_link = target.scheme in {"http", "https"} and target.hostname and not target.username
        except ValueError:
            continue
        if not title or not valid_link:
            continue
        source = item.findtext("source", "").strip() or fallback_source
        if title.endswith(f" - {source}"):
            title = title.removesuffix(f" - {source}").strip()
        if not title:
            continue
        try:
            published = parsedate_to_datetime(item.findtext("pubDate", ""))
            if published.tzinfo is None:
                published = published.replace(tzinfo=timezone.utc)
            date = published.astimezone(timezone.utc).isoformat()
        except (ValueError, TypeError, OverflowError):
            date = None
        articles.append({"title": title, "source": source, "date": date, "url": link})
    return articles


def scrape_financial_news(ticker, max_items=12, *, sentiment_model=None):
    """Renvoie les articles récents et leur score, avec le modèle initial par défaut."""
    if max_items <= 0:
        return []
    ticker = ticker.strip().upper()
    french = ticker == "^FCHI"
    query = NAMES.get(ticker, ticker)
    if ticker not in {"^FCHI", "BTC-USD", "EURUSD=X"}:
        query += " stock"
    feeds = (
        ("https://news.google.com/rss/search",
         {"q": query, "hl": "fr" if french else "en-US", "gl": "FR" if french else "US",
          "ceid": "FR:fr" if french else "US:en"}, "Google News"),
        ("https://feeds.finance.yahoo.com/rss/2.0/headline",
         {"s": ticker, "region": "US", "lang": "en-US"}, "Yahoo Finance"),
    )
    articles = []
    successes = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for task in [pool.submit(_read_feed, *feed) for feed in feeds]:
            try:
                articles.extend(task.result())
                successes += 1
            except (requests.RequestException, ElementTree.ParseError, ValueError):
                continue
    if not successes:
        raise NewsUnavailable("Les flux RSS Google News et Yahoo Finance sont indisponibles.")
    unique = {}
    for article in sorted(articles, key=lambda row: row["date"] or "", reverse=True):
        unique.setdefault(article_key(article), article)
    return score_articles(list(unique.values())[:max_items], sentiment_model)


def score_articles(articles, sentiment_model=None):
    if not articles:
        return []
    vectorizer, classifier = sentiment_model or seed_sentiment_model()
    matrix = vectorizer.transform([article["title"] for article in articles])
    probabilities = classifier.predict_proba(matrix)
    learned = (probabilities @ classifier.classes_) * (matrix.getnnz(axis=1) > 0)
    return [
        {**article, "sentiment": float(0.65 * lexical_score(article["title"]) + 0.35 * score)}
        for article, score in zip(articles, learned)
    ]


def scrape_general_concept(query):
    """Renvoie le titre, le résumé et le lien Wikipédia, ou None sans résultat pertinent."""
    terms = query_terms(query)[:16]
    if not terms:
        return None
    try:
        response = requests.get(
            "https://fr.wikipedia.org/w/api.php",
            params={
                "action": "query", "generator": "search", "gsrsearch": " ".join(terms),
                "gsrnamespace": 0, "gsrlimit": 3, "prop": "extracts|pageprops",
                "exintro": 1, "exchars": 500, "exlimit": 3, "ppprop": "disambiguation",
                "format": "json", "formatversion": 2,
            },
            headers={"Accept": "application/json", "User-Agent": "FinPilot/1.0 (local financial education)"},
            timeout=(4, 8),
        )
        response.raise_for_status()
        pages = response.json().get("query", {}).get("pages", [])
    except (requests.RequestException, ValueError):
        return None

    financial = re.compile(
        r"\b(?:financ\w*|econom\w*|bours\w*|monet\w*|banc\w*|"
        r"comptab\w*|investiss\w*|fiscal\w*|budg\w*|credit\w*)\b"
    )
    for page in sorted(pages, key=lambda row: row.get("index", 0)):
        if "disambiguation" in page.get("pageprops", {}) or not page.get("pageid"):
            continue
        title = page.get("title", "")
        summary = BeautifulSoup(page.get("extract", ""), "html.parser").get_text(" ", strip=True)
        if summary and set(terms).intersection(query_terms(title)) and financial.search(normalize(summary)):
            return {"title": title, "summary": summary, "url": f"https://fr.wikipedia.org/?curid={page['pageid']}"}
    return None


def scrape_macro_news(max_items=6):
    """Renvoie les titres du flux RSS Google News France, dédupliqués et triés par date."""
    if max_items <= 0:
        return []
    try:
        articles = _read_feed(
            "https://news.google.com/rss/search",
            {"q": "(macroéconomie OR économie mondiale OR inflation OR banques centrales) when:3d",
             "hl": "fr", "gl": "FR", "ceid": "FR:fr"},
            "Google News",
        )
    except (requests.RequestException, ElementTree.ParseError, ValueError) as exc:
        raise NewsUnavailable("Le flux macroéconomique est indisponible.") from exc
    unique = {}
    for article in sorted(articles, key=lambda row: row["date"] or "", reverse=True):
        unique.setdefault(article_key(article), article)
    return list(unique.values())[:max_items]
