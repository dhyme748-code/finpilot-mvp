"""Point d'entrée exécuté par GitHub Actions pour alimenter Supabase."""

import time
from datetime import datetime, timezone

import db
import web_scraper

TICKERS = ("^FCHI", "BTC-USD", "AAPL", "NVDA", "MSFT", "EURUSD=X")
ACADEMIC_TOPICS = (
    "portfolio risk management",
    "volatility forecasting",
    "quantitative finance",
    "machine learning equities",
    "interest rates inflation",
    "market liquidity",
    "moving average returns",
    "corporate cash flow",
)


def main():
    if not db.is_configured():
        raise SystemExit("Erreur : la variable d'environnement DATABASE_URL est absente.")

    print("[MECA] Initialisation des tables Supabase...", flush=True)
    db.init_db()

    news_saved = 0
    for ticker in TICKERS:
        try:
            articles = web_scraper.scrape_financial_news(ticker, max_items=10)
            saved = db.save_market_news(articles, ticker=ticker, category="market")
            news_saved += saved
            print(f"[MECA] Actus {ticker} : {saved} lignes enregistrées.", flush=True)
        except Exception as exc:
            print(f"[MECA] Actus {ticker} ignorées : {exc}", flush=True)
        time.sleep(1.0)

    macro_saved = 0
    try:
        macro_articles = web_scraper.scrape_macro_news(max_items=8)
        macro_saved = db.save_market_news(macro_articles, ticker="MACRO", category="macro")
        print(f"[MECA] Macro : {macro_saved} lignes enregistrées.", flush=True)
    except Exception as exc:
        print(f"[MECA] Macro ignorée : {exc}", flush=True)

    now = datetime.now(timezone.utc)
    slot = now.timetuple().tm_yday * 4 + (now.hour // 6)
    topics = (
        ACADEMIC_TOPICS[slot % len(ACADEMIC_TOPICS)],
        ACADEMIC_TOPICS[(slot + 1) % len(ACADEMIC_TOPICS)],
    )

    docs_saved = 0
    for topic in topics:
        try:
            papers = web_scraper.scrape_academic_papers(topic, max_results=4)
            saved = db.save_documents(papers) if papers else 0
            docs_saved += saved
            print(f"[MECA] Études '{topic}' : {saved} documents enregistrés.", flush=True)
        except Exception as exc:
            print(f"[MECA] Études '{topic}' ignorées : {exc}", flush=True)
        time.sleep(1.5)

    print(
        f"[MECA] Terminé — actus: {news_saved}, macro: {macro_saved}, études: {docs_saved}",
        flush=True,
    )
    if news_saved == 0 and macro_saved == 0 and docs_saved == 0:
        raise SystemExit("Erreur : aucune donnée collectée lors de cette exécution.")


if __name__ == "__main__":
    main()
