"""Persistance PostgreSQL (Supabase) pour MECA."""

import json
import os
from datetime import datetime, timezone


def _database_url():
    url = os.getenv("DATABASE_URL", "").strip()
    if url.startswith("postgres://"):
        return "postgresql://" + url[len("postgres://"):]
    return url


def is_configured():
    return bool(_database_url())


def _connect():
    import psycopg

    url = _database_url()
    if not url:
        raise RuntimeError("DATABASE_URL n'est pas définie.")
    kwargs = {"connect_timeout": 10, "prepare_threshold": None}
    lower_url = url.lower()
    if "sslmode=" not in lower_url and "localhost" not in lower_url and "127.0.0.1" not in lower_url:
        kwargs["sslmode"] = "require"
    return psycopg.connect(url, **kwargs)


def _parse_timestamp(value):
    if not value:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def init_db():
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS scraped_documents (
                    url TEXT PRIMARY KEY,
                    title TEXT,
                    source TEXT,
                    published_date TEXT,
                    text TEXT NOT NULL,
                    abstract TEXT,
                    pdf_url TEXT,
                    authors JSONB NOT NULL DEFAULT '[]'::jsonb,
                    search_excerpt BOOLEAN NOT NULL DEFAULT FALSE,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_scraped_documents_updated_at
                ON scraped_documents (updated_at DESC);
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS market_news (
                    url TEXT NOT NULL,
                    ticker TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL,
                    source TEXT,
                    category TEXT NOT NULL DEFAULT 'market',
                    published_at TIMESTAMPTZ,
                    sentiment DOUBLE PRECISION,
                    collected_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (url, ticker)
                );
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_market_news_ticker_collected
                ON market_news (ticker, collected_at DESC);
            """)
            cur.execute("ALTER TABLE scraped_documents ENABLE ROW LEVEL SECURITY;")
            cur.execute("ALTER TABLE market_news ENABLE ROW LEVEL SECURITY;")
                        cur.execute("""
                CREATE TABLE IF NOT EXISTS user_feedback (
                    id BIGSERIAL PRIMARY KEY,
                    rating SMALLINT NOT NULL CHECK (rating IN (-1, 1)),
                    ticker TEXT,
                    question TEXT,
                    reply_excerpt TEXT,
                    comment TEXT,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
            """)
            cur.execute("ALTER TABLE user_feedback ENABLE ROW LEVEL SECURITY;")



def save_documents(pages):
    deduped = {}
    for page in pages:
        url = (page.get("url") or "").strip()
        text = page.get("text") or page.get("abstract") or ""
        if not url or not text:
            continue
        previous = deduped.get(url)
        if previous and previous.get("abstract") and not previous.get("search_excerpt") and (
            page.get("search_excerpt") or not page.get("abstract")
        ):
            continue
        deduped[url] = {**page, "url": url, "text": text}

    if not deduped:
        return 0

    rows = []
    for page in deduped.values():
        raw_authors = page.get("authors")
        authors = list(raw_authors) if isinstance(raw_authors, (list, tuple)) else []
        rows.append((
            page["url"],
            page.get("title"),
            page.get("source"),
            str(page.get("date") or ""),
            page["text"],
            page.get("abstract"),
            page.get("pdf_url"),
            json.dumps(authors),
            bool(page.get("search_excerpt", False)),
        ))

    with _connect() as conn:
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO scraped_documents (
                    url, title, source, published_date, text, abstract, pdf_url, authors, search_excerpt, updated_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, NOW())
                ON CONFLICT (url) DO UPDATE SET
                    title = EXCLUDED.title,
                    source = EXCLUDED.source,
                    published_date = EXCLUDED.published_date,
                    text = EXCLUDED.text,
                    abstract = EXCLUDED.abstract,
                    pdf_url = EXCLUDED.pdf_url,
                    authors = EXCLUDED.authors,
                    search_excerpt = EXCLUDED.search_excerpt,
                    updated_at = NOW()
                WHERE NOT (
                    (COALESCE(scraped_documents.abstract, '') <> '' AND NOT scraped_documents.search_excerpt)
                    AND (EXCLUDED.search_excerpt OR COALESCE(EXCLUDED.abstract, '') = '')
                );
                """,
                rows,
            )
    return len(rows)


def read_documents(limit=80):
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT url, title, source, published_date, text, abstract, pdf_url, authors, search_excerpt
                FROM scraped_documents
                ORDER BY updated_at DESC
                LIMIT %s
                """,
                (limit,),
            )
            rows = cur.fetchall()

    documents = []
    for url, title, source, published_date, text, abstract, pdf_url, authors, search_excerpt in rows:
        doc = {
            "url": url,
            "title": title or "",
            "date": published_date or "",
            "text": text,
        }
        if source:
            doc["source"] = source
        if abstract:
            doc["abstract"] = abstract
        if pdf_url:
            doc["pdf_url"] = pdf_url
        if authors:
            doc["authors"] = authors
        if search_excerpt:
            doc["search_excerpt"] = True
        documents.append(doc)
    return documents


def save_market_news(articles, *, ticker="", category="market"):
    deduped = {}
    for article in articles:
        url = (article.get("url") or "").strip()
        title = (article.get("title") or "").strip()
        if not url or not title:
            continue
        raw_sentiment = article.get("sentiment")
        sentiment = float(raw_sentiment) if raw_sentiment is not None else None
        deduped[(url, ticker)] = (
            url,
            ticker,
            title,
            article.get("source"),
            category,
            _parse_timestamp(article.get("date")),
            sentiment,
        )

    if not deduped:
        return 0

    with _connect() as conn:
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO market_news (
                    url, ticker, title, source, category, published_at, sentiment, collected_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, NOW())
                ON CONFLICT (url, ticker) DO UPDATE SET
                    title = EXCLUDED.title,
                    source = EXCLUDED.source,
                    category = EXCLUDED.category,
                    published_at = COALESCE(EXCLUDED.published_at, market_news.published_at),
                    sentiment = COALESCE(EXCLUDED.sentiment, market_news.sentiment),
                    collected_at = NOW();
                """,
                list(deduped.values()),
            )
    return len(deduped)
def read_market_news(ticker, limit=10):
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT url, title, source, published_at, sentiment
                FROM market_news
                WHERE ticker = %s
                ORDER BY COALESCE(published_at, collected_at) DESC
                LIMIT %s
                """,
                (ticker, limit),
            )
            rows = cur.fetchall()

    articles = []
    for url, title, source, published_at, sentiment in rows:
        article = {
            "url": url,
            "title": title,
            "source": source or "Archive MECA",
            "date": published_at.astimezone(timezone.utc).isoformat() if published_at else None,
        }
        if sentiment is not None:
            article["sentiment"] = float(sentiment)
        articles.append(article)
    return articles


def save_feedback(rating, *, ticker=None, question=None, reply_excerpt=None, comment=None):
    if rating not in (-1, 1):
        raise ValueError("La note doit valoir -1 ou 1.")
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO user_feedback (rating, ticker, question, reply_excerpt, comment)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (rating, ticker, question, reply_excerpt, comment),
            )

