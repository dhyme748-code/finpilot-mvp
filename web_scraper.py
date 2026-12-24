"""Collecte RSS publique et sentiment financier bilingue."""

import ipaddress
import json
import os
import re
import socket
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.parse import parse_qs, urljoin, urlsplit
from xml.etree import ElementTree

import requests
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

from knowledge_base import query_terms
import db

__all__ = [
    "NewsUnavailable",
    "academic_search_terms",
    "article_date",
    "article_key",
    "deep_web_scrape",
    "impact_label",
    "lexical_score",
    "normalize",
    "read_scraped_corpus",
    "score_articles",
    "scrape_academic_papers",
    "scrape_financial_news",
    "scrape_general_concept",
    "scrape_macro_news",
    "seed_sentiment_model",
    "weak_label",
]

CORPUS_PATH = Path(__file__).with_name("scraped_corpus.json")
CORPUS_LOCK = Lock()
SEARCH_URL = "https://html.duckduckgo.com/html/"

NAMES = {
    "^FCHI": "CAC 40", "BTC-USD": "Bitcoin", "AAPL": "Apple",
    "NVDA": "Nvidia", "MSFT": "Microsoft", "EURUSD=X": "EUR/USD",
}
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/rss+xml, application/xml, text/xml;q=0.9, text/html;q=0.8",
}
HTML_HEADERS = {**HEADERS, "Accept": "text/html, application/xhtml+xml", "Accept-Language": "fr-FR,fr;q=0.9"}
PREFERRED_DOMAINS = (
    "wikipedia.org", "banque-france.fr", "ecb.europa.eu", "insee.fr", "amf-france.org",
    "oecd.org", "imf.org", "lesechos.fr", "boursorama.com", "zonebourse.com",
    "finance.yahoo.com", "investopedia.com", "reuters.com", "ft.com",
)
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
            headers={"Accept": "application/json", "User-Agent": "MECA/1.0 (local financial education)"},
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


def _public_http_url(url):
    parts = urlsplit(url)
    if (parts.scheme not in {"https", "http"} or not parts.hostname or parts.username is not None
            or parts.port not in {None, 80, 443} or "\\" in url or any(char.isspace() for char in url)):
        raise ValueError("Adresse web invalide.")
    results = socket.getaddrinfo(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80))
    addresses = [ipaddress.ip_address(row[4][0]) for row in results]
    if not addresses or any(not address.is_global or address.is_multicast for address in addresses):
        raise ValueError("Adresse web non publique.")
    return parts._replace(fragment="").geturl()


def _fetch_html(url, *, params=None):
    for _ in range(4):
        url = _public_http_url(url)
        with requests.get(url, params=params, headers=HTML_HEADERS, timeout=6, stream=True,
                          allow_redirects=False) as response:
            if response.is_redirect:
                url = urljoin(url, response.headers["Location"])
                params = None
                continue
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "").lower()
            if response.status_code != 200 or not any(kind in content_type for kind in ("text/html", "application/xhtml+xml")):
                raise ValueError("Document HTML indisponible.")
            content = bytearray()
            for chunk in response.iter_content(chunk_size=65536):
                content.extend(chunk)
                if len(content) > 2_000_000:
                    raise ValueError("Document HTML trop volumineux.")
            return url, BeautifulSoup(bytes(content), "html.parser")
    raise ValueError("Trop de redirections.")


def _search_hits(query):
    _, soup = _fetch_html(SEARCH_URL, params={"q": query, "kl": "fr-fr"})
    results = {}
    for anchor in soup.select("a.result__a[href]")[:20]:
        target = urljoin(SEARCH_URL, anchor["href"])
        try:
            parts = urlsplit(target)
            if parts.hostname in {"duckduckgo.com", "html.duckduckgo.com"}:
                target = parse_qs(parts.query).get("uddg", [""])[0]
                parts = urlsplit(target)
            if parts.scheme in {"http", "https"} and parts.hostname:
                result = anchor.find_parent(class_="result")
                snippet = result.select_one(".result__snippet") if result else None
                results.setdefault(parts._replace(fragment="").geturl(), {
                    "host": parts.hostname,
                    "title": anchor.get_text(" ", strip=True),
                    "snippet": snippet.get_text(" ", strip=True) if snippet else "",
                })
        except ValueError:
            continue
    preferred = lambda host: any(host == domain or host.endswith("." + domain) for domain in PREFERRED_DOMAINS)
    return sorted(results.items(), key=lambda item: not preferred(item[1]["host"]))


def _search_results(query):
    return [url for url, _ in _search_hits(query)]


def _scrape_page(url):
    try:
        final_url, soup = _fetch_html(url)
    except (requests.RequestException, OSError, ValueError):
        return None
    for node in soup.select("nav, footer, aside, script, style, form, [role='navigation']"):
        node.decompose()
    main = soup.select_one("article, main, [role='main']") or soup
    paragraphs = dict.fromkeys(
        text for p in main.find_all("p", limit=160)
        if len(text := " ".join(p.get_text(" ", strip=True).split())) > 60
    )
    if not paragraphs:
        return None
    heading = soup.title or main.find("h1")
    return {
        "url": final_url,
        "title": heading.get_text(" ", strip=True)[:300] if heading else urlsplit(final_url).hostname,
        "date": datetime.now(timezone.utc).isoformat(),
        "text": "\n\n".join(paragraphs)[:40_000],
    }


def _read_local_corpus():
    if not CORPUS_PATH.exists():
        return []
    with CORPUS_PATH.open(encoding="utf-8") as file:
        return json.load(file)


def read_scraped_corpus():
    if db.is_configured():
        try:
            return db.read_documents()
        except Exception as exc:
            print(f"[MECA] Lecture Supabase impossible, repli JSON local : {exc}", flush=True)
    return _read_local_corpus()


def _save_pages(pages):
    pages = list(pages)
    if not pages:
        return
    if db.is_configured():
        try:
            db.save_documents(pages)
            return
        except Exception as exc:
            print(f"[MECA] Écriture Supabase impossible, repli JSON local : {exc}", flush=True)
    with CORPUS_LOCK:
        index = {page["url"]: page for page in _read_local_corpus()}
        for page in pages:
            previous = index.get(page["url"], {})
            if previous.get("abstract") and not previous.get("search_excerpt") and (
                page.get("search_excerpt") or not page.get("abstract")
            ):
                continue
            index[page["url"]] = page
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=CORPUS_PATH.parent, delete=False) as file:
            temp_path = Path(file.name)
            try:
                json.dump(list(index.values()), file, ensure_ascii=False, indent=2)
                file.close()
                os.replace(temp_path, CORPUS_PATH)
            finally:
                temp_path.unlink(missing_ok=True)


def deep_web_scrape(query, max_pages=4):
    """Recherche en français, ouvre des pages publiques et conserve les textes extraits."""
    query = " ".join(query.split())[:350]
    if not query or max_pages <= 0:
        return []
    try:
        urls = _search_results(query)
    except (requests.RequestException, OSError, ValueError):
        return []
    pages = {}
    with ThreadPoolExecutor(max_workers=min(4, max_pages)) as pool:
        pending = iter(urls[:max_pages * 2])
        while len(pages) < max_pages:
            batch = [url for _ in range(max_pages - len(pages)) if (url := next(pending, None))]
            if not batch:
                break
            for page in pool.map(_scrape_page, batch):
                if page:
                    pages.setdefault(page["url"], page)
    if pages:
        _save_pages(pages.values())
    return list(pages.values())


ACADEMIC_TERMS = {
    "gestion du risque": "risk management", "moyenne mobile": "moving average",
    "taux directeurs": "interest rates", "finance quantitative": "quantitative finance",
    "portefeuille": "portfolio", "volatilite": "volatility", "actions": "equities",
    "obligations": "bonds", "diversification": "diversification",
    "rendement": "returns", "liquidite": "liquidity", "tresorerie": "cash flow",
    "prevision": "forecasting", "apprentissage automatique": "machine learning",
}


def academic_search_terms(query):
    text = normalize(query)
    for french, english in ACADEMIC_TERMS.items():
        text = re.sub(rf"\b{french}\b", english, text)
    ignored = {
        "scrap", "scrape", "scraper", "des", "sources", "source",
        "ssrn", "arxiv", "recherche", "recherches", "etude", "etudes", "papier", "papiers",
        "article", "articles", "scientifique", "scientifiques", "academique", "academiques",
        "quant", "trouve", "trouver", "cherche", "chercher", "resume", "montre", "derniers", "dernieres",
        "donne", "recents", "recentes", "quelques", "financiere", "financier", "existe", "existent",
    }
    return [word for word in query_terms(text) if word not in ignored][:10]


def _arxiv_papers(terms, limit):
    categories = " OR ".join(f"cat:q-fin.{code}" for code in ("CP", "EC", "GN", "MF", "PM", "PR", "RM", "ST", "TR"))
    keywords = " OR ".join(f'all:"{term}"' for term in terms)
    search = f"({categories}) AND ({keywords})" if keywords else f"({categories})"
    response = requests.get(
        "https://export.arxiv.org/api/query",
        params={"search_query": search, "max_results": limit, "sortBy": "relevance" if keywords else "submittedDate"},
        headers={"User-Agent": "MECA/1.0 (financial research reader)", "Accept": "application/atom+xml"},
        timeout=6,
    )
    response.raise_for_status()
    root = ElementTree.fromstring(response.content)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    papers = []
    for entry in root.findall("atom:entry", ns):
        identifier = entry.findtext("atom:id", "", ns).strip()
        match = re.fullmatch(r"https?://(?:www\.)?arxiv\.org/abs/([\w./-]+)", identifier)
        if not match:
            continue
        abstract = " ".join(entry.findtext("atom:summary", "", ns).split())
        title = " ".join(entry.findtext("atom:title", "", ns).split())
        if not title or not abstract:
            continue
        papers.append({
            "url": f"https://arxiv.org/abs/{match[1]}",
            "pdf_url": f"https://arxiv.org/pdf/{match[1]}",
            "title": title, "source": "arXiv", "text": abstract, "abstract": abstract,
            "date": entry.findtext("atom:published", "", ns),
            "authors": [node.text for node in entry.findall("atom:author/atom:name", ns) if node.text],
        })
    return papers


def _ssrn_papers(terms, limit):
    query = " ".join(terms) or "quantitative finance recent working papers"
    candidates = {}
    for url, hit in _search_hits(f"site:papers.ssrn.com {query}"):
        parts = urlsplit(url)
        if parts.hostname != "papers.ssrn.com":
            continue
        abstract_id = parse_qs(parts.query).get("abstract_id", [""])[0]
        if abstract_id.isascii() and abstract_id.isdigit():
            candidates.setdefault(abstract_id, hit)
    papers = []
    scan_limit = limit if terms else limit * 2
    for abstract_id, hit in list(candidates.items())[:scan_limit]:
        url = f"https://papers.ssrn.com/sol3/papers.cfm?abstract_id={abstract_id}"
        paper = {
            "url": url, "title": hit["title"], "source": "SSRN", "text": hit["snippet"],
            "abstract": hit["snippet"], "date": "", "authors": [], "search_excerpt": True,
        }
        try:
            _, soup = _fetch_html(url)
        except (requests.RequestException, OSError, ValueError):
            if paper["title"] and paper["text"]:
                papers.append(paper)
            continue
        title = soup.select_one('meta[name="citation_title"]')
        summary = soup.select_one('meta[name="citation_abstract"], meta[name="description"]')
        paragraphs = soup.select(".abstract-text p, div.abstract p")
        abstract = " ".join(p.get_text(" ", strip=True) for p in paragraphs)
        if not abstract and summary:
            abstract = summary.get("content", "").strip()
        if not title or not title.get("content") or not abstract:
            if paper["title"] and paper["text"]:
                papers.append(paper)
            continue
        date = soup.select_one(
            'meta[name="citation_publication_date"], meta[name="citation_date"], meta[name="citation_online_date"]'
        )
        papers.append({
            "url": url, "title": title["content"], "source": "SSRN", "text": abstract,
            "abstract": abstract, "date": date.get("content", "") if date else "",
            "authors": [author["content"] for author in soup.select('meta[name="citation_author"][content]')],
        })
    if not terms:
        papers.sort(key=lambda paper: _publication_date(paper["date"]), reverse=True)
    return papers[:limit]


def _publication_date(value):
    value = value.strip()
    try:
        return datetime.fromisoformat(value).date().isoformat()
    except ValueError:
        for date_format in ("%Y/%m/%d", "%m/%d/%Y", "%d %b %Y"):
            try:
                return datetime.strptime(value, date_format).date().isoformat()
            except ValueError:
                continue
    return ""


def scrape_academic_papers(query, max_results=5):
    """Collecte et archive des prépublications financières accessibles publiquement."""
    if max_results <= 0:
        return []
    terms = academic_search_terms(query[:600])
    groups = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for task in [pool.submit(fetch, terms, max_results) for fetch in (_arxiv_papers, _ssrn_papers)]:
            try:
                groups.append(task.result())
            except (requests.RequestException, OSError, ValueError, ElementTree.ParseError):
                groups.append([])
    if re.search(r"\bssrn\b", normalize(query)) and not re.search(r"\barxiv\b", normalize(query)):
        groups.reverse()
    papers = {}
    for index in range(max_results):
        for group in groups:
            if index < len(group):
                paper = group[index]
                papers.setdefault(article_key(paper), paper)
    results = list(papers.values())[:max_results]
    if results:
        _save_pages(results)
    return results
