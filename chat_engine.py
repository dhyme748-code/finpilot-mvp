"""Conversation and analysis shared by the two MECA interfaces."""

import random
import re
from functools import lru_cache
from urllib.parse import quote

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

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
    "OK", "VS", "MECA", "TLDR", "HELLO", "SALUT", "HEY", "HI", "BYE", "CIAO", "SLT", "BJR",
    "MRC", "SUPER", "COOL", "TOP", "NICKEL", "BREF", "COURT", "SIMPLE", "AIDE", "HELP",
    "INFO", "INFOS", "NEWS", "MACRO", "POINT", "STOP", "TEST", "OUI", "NON", "PAS", "TROP",
    "PLUS", "BIEN", "TRES", "BON", "TOI", "NOUS", "VOUS", "ELLE", "ELLES", "ILS", "LUI",
    "CA", "VA", "FAIS", "FAIT", "DIS", "DIT", "VOIS", "VOIR", "VEUX", "PEUT", "SONT",
    "SANS", "VERS", "CHEZ", "DONT", "COMME", "MAIS", "DONC", "CAR", "ALORS", "AUSSI",
    "MEME", "AUTRE", "TOUS", "TOUTE", "BUY", "SELL", "HOLD", "BULL", "BEAR", "LONG",
    "SHORT", "PUT", "CALL", "LLM", "NLP", "RGPD", "GDPR", "EBITDA", "EBIT", "EPS", "FCF",
    "ROE", "ROA", "ROIC", "CAGR", "CPI", "PPI", "NFP", "FOMC", "ECB", "FMI", "OCDE",
    "OECD", "VIX", "CAC", "ESG", "ISR", "SRI", "KYC", "AML", "IPO", "LBO", "NAV", "AUM",
    "YOY", "QOQ", "MOM", "SQL", "CSV", "JSON", "HTML", "HTTP", "HTTPS", "RAM", "VPS",
    "GPU", "CPU",
}

GREETING_PREFIX_PATTERN = re.compile(
    r"^(?:bonjour|bonsoir|salut|hello|hey|coucou|yo|slt|bjr|hi)"
    r"(?:[\s,!.:;]+meca)?[\s,!.:;-]+(.+)$",
    re.IGNORECASE | re.DOTALL,
)

COMPARISON_HINT_PATTERN = re.compile(
    r"\b(?:compar\w*|vs\.?|versus|par rapport a|face a|lequel(?:\s+est)?|laquelle(?:\s+est)?|"
    r"mieux entre|entre\s+\S+\s+et\s+\S+)\b"
)

IDENTITY_CUE_PATTERN = re.compile(
    r"\b(?:tu|t|toi|es|meca|ton|tes|ta|vous|votre|modele|ia|ai|chatgpt|openai|"
    r"independant\w*|donnees|comment|qui|fonctionn\w*|cree\w*|source\w*|entraine\w*|nom)\b"
)

HELP_CUE_PATTERN = re.compile(
    r"\b(?:tu|toi|meca|faire|aide\w*|exemples?|comment|quoi|actifs?|debuter|commencer|utiliser|sais)\b"
)

ASSISTANT_TICKER_HEADER = re.compile(
    r"^\*\*([A-Z0-9^=.\-]{1,12})\s*·\s*(?:Données|Focus|Actualités|Analyse)"
)

CONVERSATIONAL_INTENTS = {
    "greeting", "smalltalk_mood", "thanks", "farewell",
    "identity", "help", "ack", "off_topic",
}

FOLLOWUP_FOCUS = {
    "followup_risk": "risk",
    "followup_trend": "trend",
    "followup_news": "news",
}

INTENT_EXAMPLES = {
    "greeting": [
        "salut", "bonjour", "bonsoir", "hello", "hey", "coucou", "yo",
        "salut meca", "bonjour meca", "slt", "bjr", "hi", "bonjour a tous",
        "salut l equipe", "hello there", "hey meca", "coucou tu es la",
    ],
    "smalltalk_mood": [
        "ca va", "tu vas bien", "comment tu vas", "comment vas tu", "la forme",
        "tout va bien", "how are you", "tu fais quoi", "quoi de neuf",
        "comment ca se passe", "tu tiens la forme", "bien ou quoi",
    ],
    "thanks": [
        "merci", "merci beaucoup", "merci bien", "top merci", "super merci",
        "parfait merci", "cool merci", "c est clair merci", "thanks",
        "thank you", "mrc", "nickel merci", "genial merci", "impeccable merci",
        "merci pour ton aide", "merci de ta reponse", "ok merci",
    ],
    "farewell": [
        "au revoir", "a plus", "a bientot", "bonne journee", "bonne soiree",
        "bonne nuit", "bye", "ciao", "a demain", "je dois y aller",
        "salut a plus", "merci bonne soiree", "merci bonne journee", "a tout a l heure",
    ],
    "identity": [
        "qui es tu", "tu es qui", "c est quoi meca", "presente toi",
        "tu utilises chatgpt", "tu es un llm", "tu depends d openai",
        "tu es independant", "comment tu fonctionnes", "d ou viennent tes donnees",
        "comment es tu entraine", "c est quoi ton modele", "qui t a cree",
        "comment tu t appelles", "quel est ton nom", "what are you",
        "es tu une vraie ia", "tu tournes sur quel modele",
    ],
    "help": [
        "que peux tu faire", "tu sais faire quoi", "aide", "aide moi",
        "comment t utiliser", "exemples de questions", "tu fais quoi exactement",
        "quels actifs tu suis", "comment commencer", "donne moi des exemples",
        "quoi demander", "tu peux m aider", "liste des fonctions",
        "qu est ce que tu sais faire", "help",
    ],
    "ack": [
        "ok", "d accord", "compris", "super", "genial", "parfait", "nickel",
        "cool", "top", "bien vu", "je vois", "c est note", "tres bien",
        "ca marche", "entendu", "parfait compris", "dac", "okay", "ok super",
    ],
    "followup_simplify": [
        "explique plus simplement", "plus simple", "en termes simples", "vulgarise",
        "j ai pas compris", "c est trop technique", "comme si j avais 10 ans",
        "en francais simple", "simplifie", "peux tu simplifier", "tu peux reformuler",
        "reformule", "redis le autrement", "pas clair", "en clair",
        "explique moi simplement", "j ai rien compris", "c est complique",
    ],
    "followup_summarize": [
        "resume", "en resume", "en bref", "fais court", "plus court",
        "en 3 points", "en quelques mots", "version courte", "tldr",
        "l essentiel", "synthetise", "en une phrase", "donne moi l essentiel",
        "resume moi ca", "tu peux resumer", "trop long resume",
    ],
    "followup_detail": [
        "developpe", "detaille", "plus de details", "approfondis", "dis m en plus",
        "va plus loin", "explique mieux", "peux tu detailler", "donne un exemple",
        "concretement", "c est a dire", "peux tu developper", "en detail",
        "ajoute des details", "tu peux preciser", "precise",
    ],
    "followup_risk": [
        "et son risque", "quel est le risque", "c est risque", "et la volatilite",
        "et la var", "et le sharpe", "et le drawdown", "niveau de risque",
        "est ce dangereux", "c est volatile", "et le score meca", "risque de l action",
        "et cote risque", "c est sur comme actif",
    ],
    "followup_trend": [
        "et la tendance", "ca monte ou ca baisse", "et le rsi", "quel est le pronostic",
        "va t il monter", "est ce haussier", "est ce baissier", "les perspectives",
        "rendement recent", "momentum", "et les performances", "et cote tendance",
        "ca baisse ou pas", "probabilite de hausse",
    ],
    "followup_news": [
        "et les actus", "et les actualites", "quelles nouvelles", "pourquoi ca bouge",
        "les derniers titres", "et le sentiment", "que disent les medias", "des news",
        "les infos recentes", "et cote actualite", "y a t il des news",
    ],
    "comparison": [
        "compare apple et microsoft", "apple vs nvidia", "difference entre aapl et msft",
        "et par rapport a apple", "compare a bitcoin", "lequel est le plus risque",
        "qui est mieux entre", "compare avec tesla", "versus", "compare les",
        "par rapport au precedent", "met les cote a cote", "face a nvidia",
    ],
    "off_topic": [
        "quelle heure est il", "quel temps fait il", "meteo paris",
        "raconte une blague", "recette de pates", "ecris un poeme",
        "qui a gagne le match", "score foot ce soir", "fais mes devoirs d anglais",
        "traduis ce texte en espagnol", "conseille moi un film",
        "quelle musique ecouter", "ecris un mail d absence",
    ],
    "finance_question": [
        "analyse nvidia", "que penses tu d apple", "c est quoi le per",
        "comment fonctionne le dcf", "explique le rsi", "definition de la var",
        "point macro aujourd hui", "inflation en europe", "taux de la bce",
        "etude sur le momentum arxiv", "papier ssrn finance", "prix du bitcoin",
        "comment calculer le wacc", "difference entre action et obligation",
        "c est quoi un etf", "que fait la fed", "quel est le cours du cac 40",
        "bilan de tesla", "comment diversifier un portefeuille",
        "explique l effet de levier", "qu est ce que le ratio de sharpe",
        "actualite bourse", "tendance eurusd", "cours microsoft",
        "qu est ce que le bfr", "comment evaluer une entreprise",
        "pourquoi les taux montent", "pourquoi l inflation baisse",
        "c est quoi la politique monetaire", "que veut dire ebitda",
    ],
}

JARGON_GLOSSARY = (
    (r"\bvolatilit\w*", "Volatilité", "mesure l’amplitude des variations de prix : plus elle est élevée, plus l’actif bouge fort à la hausse comme à la baisse."),
    (r"\bvar\b|value at risk", "VaR 95 %", "estimation de la perte maximale habituelle sur une séance dans 95 % des cas historiques (elle ne couvre pas les krachs extrêmes)."),
    (r"\bsharpe\b", "Ratio de Sharpe", "compare le rendement obtenu au risque pris : au-dessus de 1 c’est plutôt favorable, proche de 0 ou négatif le risque est mal rémunéré."),
    (r"\bdrawdown\b", "Drawdown maximal", "la plus forte baisse enregistrée depuis un sommet récent."),
    (r"\brsi\b", "RSI (14 séances)", "jauge de vitesse entre 0 et 100 : au-dessus de 70 l’actif a beaucoup monté récemment (zone dite surachetée), sous 30 il a beaucoup baissé (survendue)."),
    (r"\bscore meca\b", "Score MECA (/100)", "note maison de risque relatif : plus elle est élevée, plus la volatilité, les pertes récentes et la VaR sont importantes."),
    (r"\bprobabilite haussiere\b", "Probabilité haussière à 5 séances", "probabilité estimée par le modèle statistique de voir le prix plus haut dans 5 séances de bourse — c’est un indicateur, pas une certitude."),
    (r"\batypique\b|\banomalie\b", "Anomalie de marché", "signale un comportement récent (rendement, volume ou volatilité) inhabituel par rapport à l’historique normal."),
    (r"\bper\b|price[- ]to[- ]earnings", "PER", "nombre d’années de bénéfices nécessaires pour rembourser le prix actuel d’une action."),
    (r"\bdcf\b", "DCF", "méthode qui évalue une entreprise en additionnant ses cash-flows futurs ramenés en euros d’aujourd’hui."),
    (r"\bwacc\b", "WACC", "coût moyen de financement d’une entreprise (mélange du coût de la dette et de ce qu’attendent les actionnaires)."),
    (r"\bbfr\b", "BFR", "trésorerie immobilisée pour faire tourner l’activité (stocks + clients à encaisser − fournisseurs à payer)."),
    (r"\betf\b", "ETF", "fonds coté en bourse qui réplique un panier d’actions ou un indice entier en une seule ligne."),
    (r"\bebitda\b", "EBITDA", "résultat généré par l’activité courante avant impôts, intérêts et amortissements."),
    (r"\beffet de levier\b", "Effet de levier", "utiliser de l’emprunt ou des produits dérivés pour amplifier les gains… mais aussi les pertes."),
    (r"\binflation\b", "Inflation", "hausse générale des prix qui réduit peu à peu le pouvoir d’achat de la monnaie."),
    (r"\btaux directeur\w*", "Taux directeur", "taux fixé par une banque centrale (BCE, Fed) qui influence le coût du crédit pour toute l’économie."),
    (r"\bmomentum\b", "Momentum", "tendance d’un actif à continuer temporairement dans sa direction récente."),
    (r"\bsentiment\b", "Score de sentiment", "note entre −1 (négatif) et +1 (positif) estimée automatiquement à partir des titres de presse."),
    (r"\bdiversif\w*", "Diversification", "répartir ses placements sur plusieurs actifs peu liés pour éviter qu’une seule chute fasse tout baisser."),
    (r"\bobligation\w*", "Obligation", "prêt fait à un État ou une entreprise en échange d’intérêts réguliers et d’un remboursement à l’échéance."),
    (r"\bspread\b", "Spread", "écart entre deux prix ou deux taux (par exemple entre achat et vente, ou entre deux emprunts)."),
    (r"\bdividende\w*", "Dividende", "part des bénéfices reversée par une entreprise à ses actionnaires."),
)


def _pick(options):
    return random.choice(options)


def _intent_text(text):
    cleaned = normalize(text).replace("’", "'").replace("-", " ")
    cleaned = re.sub(r"['\"?!.,;:()\[\]]+", " ", cleaned)
    return " ".join(cleaned.split())


@lru_cache(maxsize=1)
def _intent_classifier():
    texts = []
    labels = []
    for label, samples in INTENT_EXAMPLES.items():
        for sample in samples:
            texts.append(_intent_text(sample))
            labels.append(label)
    pipeline = Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ])),
        ("clf", LogisticRegression(C=6.0, max_iter=1000)),
    ])
    pipeline.fit(texts, labels)
    return pipeline


def strip_greeting(message):
    """Sépare une salutation initiale ('Salut, analyse NVDA') du cœur de la question."""
    match = GREETING_PREFIX_PATTERN.match(message.strip())
    if not match:
        return False, message.strip()
    remainder = match.group(1).strip()
    return (True, remainder) if len(remainder) >= 2 else (False, message.strip())


def greeting_prefix_text():
    return _pick(("Salut ! ", "Bonjour ! ", "Hello ! "))


def classify_intent(message):
    """Retourne (intention, confiance) via le classifieur local scikit-learn."""
    cleaned = _intent_text(message)
    if not cleaned:
        return "finance_question", 0.0
    classifier = _intent_classifier()
    probabilities = classifier.predict_proba([cleaned])[0]
    best_idx = int(np.argmax(probabilities))
    label = str(classifier.classes_[best_idx])
    confidence = float(probabilities[best_idx])
    word_count = len(cleaned.split())

    if label in {"greeting", "smalltalk_mood", "thanks", "farewell", "ack"}:
        if confidence >= 0.34 and word_count <= 9:
            return label, confidence
        return "finance_question", confidence
    if label == "identity":
        if confidence >= 0.36 and word_count <= 14 and IDENTITY_CUE_PATTERN.search(cleaned):
            return label, confidence
        return "finance_question", confidence
    if label == "help":
        if confidence >= 0.36 and word_count <= 14 and HELP_CUE_PATTERN.search(cleaned):
            return label, confidence
        return "finance_question", confidence
    if label == "off_topic":
        if confidence >= 0.45 and word_count <= 16:
            return label, confidence
        return "finance_question", confidence
    if label in {"followup_simplify", "followup_summarize", "followup_detail", *FOLLOWUP_FOCUS}:
        if confidence >= 0.32 and word_count <= 12:
            return label, confidence
        return "finance_question", confidence
    if label == "comparison":
        if confidence >= 0.38 or COMPARISON_HINT_PATTERN.search(cleaned):
            return label, confidence
        return "finance_question", confidence
    return label, confidence


def is_comparison_hint(message):
    return bool(COMPARISON_HINT_PATTERN.search(_intent_text(message)))


def is_academic_question(question):
    return bool(re.search(
        r"\b(?:ssrn|arxiv|recherches?|etudes?|papiers?|articles? scientifiques?|academiques?|quant)\b",
        normalize(question),
    ))


def detect_tickers_from_text(text):
    """Retourne tous les tickers uniques détectés, dans l'ordre d'apparition."""
    found = []
    occupied = []
    for match in TICKER_ALIAS_PATTERN.finditer(text):
        alias = re.sub(r"\s*/\s*", "/", " ".join(match.group().lower().split()))
        found.append((match.start(), TICKER_ALIASES[alias]))
        occupied.append((match.start(), match.end()))

    def overlaps(start, end):
        return any(not (end <= a or start >= b) for a, b in occupied)

    for pattern in (r"(?<!\w)\$([A-Z]{2,6})(?!\w)", r"(?<!\w)([A-Z]{2,6})(?!\w)"):
        for match in re.finditer(pattern, text):
            symbol = match.group(1)
            if symbol not in NON_TICKER_WORDS and not overlaps(match.start(), match.end()):
                found.append((match.start(), symbol))
                occupied.append((match.start(), match.end()))

    found.sort(key=lambda item: item[0])
    unique = []
    for _, symbol in found:
        if symbol not in unique:
            unique.append(symbol)
    return unique


def detect_ticker_from_text(text):
    """Reconnaît les alias explicites, puis les symboles écrits en majuscules."""
    tickers = detect_tickers_from_text(text)
    return tickers[0] if tickers else None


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


def conversation_context(history, current_message=""):
    """Extrait le contexte utile des échanges précédents (sans appel externe)."""
    turns = list(history or [])
    norm_current = _intent_text(current_message) if current_message else ""
    if turns and getattr(turns[-1], "role", "") == "user" and _intent_text(turns[-1].content) == norm_current:
        turns = turns[:-1]

    last_reply = ""
    last_user_message = ""
    last_ticker = None
    recent_tickers = []
    last_topic_is_concept = False
    found_latest_substantive = False

    for turn in reversed(turns):
        role = getattr(turn, "role", "")
        content = getattr(turn, "content", "") or ""
        if role == "assistant":
            if not last_reply and content.strip():
                last_reply = content.strip()
            header_match = ASSISTANT_TICKER_HEADER.match(content.strip())
            if header_match:
                symbol = header_match.group(1)
                if symbol not in recent_tickers:
                    recent_tickers.append(symbol)
                if last_ticker is None:
                    last_ticker = symbol
        elif role == "user" and content.strip():
            _, stripped = strip_greeting(content)
            if not is_academic_question(stripped):
                for symbol in detect_tickers_from_text(stripped):
                    if symbol not in recent_tickers:
                        recent_tickers.append(symbol)
                    if last_ticker is None:
                        last_ticker = symbol
            intent, _ = classify_intent(stripped)
            if not last_user_message and intent not in {
                *CONVERSATIONAL_INTENTS,
                "followup_simplify", "followup_summarize", "followup_detail",
                *FOLLOWUP_FOCUS,
            }:
                last_user_message = stripped
                if not found_latest_substantive:
                    last_topic_is_concept = not bool(detect_tickers_from_text(stripped))
                    found_latest_substantive = True

    return {
        "last_reply": last_reply,
        "last_user_message": last_user_message,
        "last_ticker": last_ticker,
        "recent_tickers": recent_tickers,
        "last_topic_is_concept": last_topic_is_concept,
    }


def conversational_reply(intent, *, ctx=None, message=""):
    """Réponses naturelles et rapides pour la discussion courante et l'orientation."""
    ctx = ctx or {}
    last_ticker = ctx.get("last_ticker")

    if intent == "greeting":
        if last_ticker:
            return _pick((
                f"Salut ! On était sur **{last_ticker}** tout à l’heure — tu veux continuer dessus (risque, actus, comparaison) ou passer à un autre sujet ?",
                f"Bonjour ! On reprend sur **{last_ticker}**, ou tu veux analyser un nouvel actif / concept financier ?",
            ))
        return _pick((
            "Salut ! De quoi veux-tu parler côté finance ou marchés aujourd’hui ? Tu peux me demander une analyse (ex. *NVDA*, *CAC 40*, *Bitcoin*), une comparaison, un point macro ou l’explication d’un concept.",
            "Bonjour ! Je suis prêt. Analyse d’actif, actus macro, comparaison ou définition financière — dis-moi ce qui t’intéresse.",
            "Hello ! Dis-moi ce que tu veux regarder : un actif en particulier, une notion à vulgariser ou une étude académique.",
        ))

    if intent == "smalltalk_mood":
        return _pick((
            "Je vais bien, merci — les indicateurs et les bases d’actus tournent au calme. De ton côté, qu’est-ce que je peux analyser pour toi ?",
            "Toujours prêt à décortiquer les marchés ! Tu veux qu’on regarde un actif, la macro ou une question de cours ?",
        ))

    if intent == "thanks":
        if last_ticker:
            return _pick((
                f"Avec plaisir ! Si tu veux creuser **{last_ticker}** (risque, actus, résumé plus simple) ou comparer avec un autre actif, je suis là.",
                f"De rien ! Dis-moi si tu veux aller plus loin sur **{last_ticker}** ou passer à un autre sujet.",
            ))
        return _pick((
            "Avec plaisir ! N’hésite pas si tu veux un résumé plus court, une explication simple ou l’analyse d’un autre actif.",
            "De rien ! Si une autre question finance te vient, envoie-la.",
            "Content que ça aide. Tu veux qu’on regarde autre chose ?",
        ))

    if intent == "farewell":
        return _pick((
            "À bientôt ! Reviens quand tu veux pour un point marché ou une analyse.",
            "Bonne continuation, et à plus tard sur MECA !",
        ))

    if intent == "ack":
        if last_ticker:
            return _pick((
                f"Nickel. Si tu veux, je peux détailler le risque, les actus ou comparer **{last_ticker}** avec un autre titre.",
                f"Parfait. On creuse **{last_ticker}** ou on change de sujet ?",
            ))
        return _pick((
            "Parfait ! Dis-moi si tu veux approfondir, résumer ou passer à un autre sujet.",
            "Nickel. Envoie ta prochaine question quand tu es prêt.",
        ))

    if intent == "identity":
        return (
            "Je suis **MECA**, un assistant financier indépendant qui combine mes propres modèles statistiques "
            "(`RandomForest`, `IsolationForest`, classifieur de sentiment), des données de marché, des actualités "
            "archivées et des prépublications académiques (arXiv/SSRN) — sans dépendre d’une API d’IA externe.\n\n"
            "Je peux aussi suivre le fil de la discussion : résumer, simplifier, zoomer sur le risque ou comparer deux actifs."
        )

    if intent == "help":
        return (
            "Voici ce que je peux faire pour toi :\n\n"
            "- **Analyser un actif** : *« Analyse NVDA »*, *« Que donne le CAC 40 ? »*, *« Prix du Bitcoin »*\n"
            "- **Comparer deux actifs** : *« Apple vs Microsoft »*, *« et par rapport à Tesla ? »*\n"
            "- **Suivre la discussion** : *« explique plus simplement »*, *« résume en 3 points »*, *« et son risque ? »*, *« et les actus ? »*\n"
            "- **Faire un point macro** : *« Point macro aujourd’hui »*\n"
            "- **Expliquer un concept** : *« C’est quoi la VaR ? »*, *« Explique le WACC »*\n"
            "- **Chercher de la recherche** : *« Études arXiv sur le momentum »*"
        )

    if intent == "off_topic":
        return _pick((
            "Je suis surtout taillé pour la finance, les marchés et l’économie, donc je risque de ne pas être très utile là-dessus. En revanche, je peux analyser un actif, résumer la macro ou t’expliquer une notion financière !",
            "Ce sujet sort un peu de mon terrain de jeu (finance, marchés, économie et recherche quant). Si tu as un actif ou un concept à regarder, je m’en occupe avec plaisir.",
        ))

    return "Dis-moi ce que tu veux regarder : un actif, une comparaison, un point macro ou un concept financier."


def _clean_markdown_line(line):
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line)
    text = re.sub(r"[*_`]+", "", text)
    return " ".join(text.strip().lstrip("-• ").split())


def summarize_reply(last_reply, last_ticker=None):
    """Produit un résumé court et fidèle (sans modifier les chiffres) de la dernière réponse."""
    if not last_reply:
        return "Je n’ai pas encore de réponse précédente à résumer. Pose-moi d’abord une question ou donne-moi un actif à analyser !"

    skip_prefixes = (
        "sources", "derniers titres", "synthese web", "actualite macro",
        "reperes de lecture", "tu veux qu", "je peux aussi", "tu peux aussi",
    )
    points = []
    for raw_line in last_reply.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        cleaned = _clean_markdown_line(line)
        lowered = normalize(cleaned)
        if not cleaned or any(lowered.startswith(prefix) for prefix in skip_prefixes):
            if lowered.startswith("sources"):
                break
            continue
        if re.match(r"^\[\d+\.", cleaned) or re.match(r"^\d+\.\s", cleaned) and len(points) >= 2:
            continue
        if len(cleaned) < 12:
            continue
        # Ignore les simples en-têtes sans contenu chiffré.
        if raw_line.startswith("**") and raw_line.endswith("**") and "·" in cleaned and len(cleaned) < 55:
            continue
        points.append(cleaned)

    if not points:
        return "La réponse précédente est déjà très courte. Dis-moi quel point précis tu veux approfondir !"

    # Privilégie les lignes contenant des chiffres ou des conclusions concrètes.
    selected = points[:4]
    title = f"**En bref · {last_ticker}**" if last_ticker else "**En bref**"
    body = "\n".join(f"- {escape_markdown(point)}" for point in selected)
    return f"{title}\n\n{body}\n\nTu veux qu’on simplifie un terme précis ou qu’on zoome sur un point ?"


def simplify_reply(last_reply, last_ticker=None):
    """Explique la réponse précédente avec des mots simples sans inventer de valeurs."""
    if not last_reply:
        return "Je n’ai pas encore de réponse à vulgariser. Dis-moi quel terme ou quel actif tu veux que j’explique simplement !"

    norm_reply = normalize(last_reply)
    matched_terms = []
    for pattern, label, explanation in JARGON_GLOSSARY:
        if re.search(pattern, norm_reply):
            matched_terms.append((label, explanation))
            if len(matched_terms) >= 4:
                break

    first_takeaway = ""
    for raw_line in last_reply.splitlines():
        cleaned = _clean_markdown_line(raw_line)
        lowered = normalize(cleaned)
        if not cleaned or lowered.startswith(("sources", "synthese web", "derniers titres", "actualite macro")):
            continue
        if raw_line.startswith("**") and raw_line.endswith("**") and len(cleaned) < 55:
            continue
        if len(cleaned) >= 25:
            first_takeaway = cleaned
            break

    header = f"**En clair · {last_ticker}**" if last_ticker else "**En clair**"
    parts = [header]
    if first_takeaway:
        parts.append(f"L’idée principale : {escape_markdown(first_takeaway)}")
    if matched_terms:
        glossary_lines = "\n".join(f"- **{label}** : {explanation}" for label, explanation in matched_terms)
        parts.append(f"**Les termes clés traduits simplement**\n\n{glossary_lines}")
    if len(parts) == 1:
        return summarize_reply(last_reply, last_ticker)
    parts.append("Si un mot ou un chiffre reste flou, dis-moi lequel et je te donne un exemple concret.")
    return "\n\n".join(parts)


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
            sources.append({"title": reference["title"], "url": reference["url"], "meta": "Wikipédia"})
        title = escape_markdown(reference["title"])
        summary = escape_markdown(reference["summary"])
        sections.append(f"**Complément Wikipédia · {title}**\n\n{summary}\n\n[Lire l'article]({reference['url']})")
    if web_found:
        return "\n\n".join(sections)
    return "\n\n".join(sections) or (
        "Je n’ai pas encore de fiche suffisamment proche pour cette question. "
        "Tu peux reformuler le terme ou le mécanisme à expliquer — ou me demander d’analyser un actif précis (ex. *NVDA*, *CAC 40*, *Bitcoin*)."
    )


def corpus_pages():
    try:
        return read_scraped_corpus()
    except Exception:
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
    origin = "pages consultées en direct" if from_web else "base de connaissances MECA"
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


def comparison_reply(symbols, indicators_map, news_map=None):
    """Compare 2 ou 3 actifs dans un tableau chiffré + synthèse factuelle."""
    valid = [symbol for symbol in symbols if indicators_map.get(symbol) is not None]
    if not valid:
        return "Je n’ai pas pu récupérer les données de marché pour comparer ces actifs pour le moment."

    header_cells = " | ".join(valid)
    sep_cells = " | ".join("---" for _ in valid)
    rows = [f"| Indicateur | {header_cells} |", f"| --- | {sep_cells} |"]

    def row(label, extractor, spec):
        cells = []
        for symbol in valid:
            val = extractor(indicators_map[symbol])
            cells.append(format_value(val, spec))
        rows.append(f"| {label} | {' | '.join(cells)} |")

    row("Dernier prix", lambda d: float(d["recent"]["Close"].iloc[-1]), ".2f")
    row(
        "Variation ~30 j",
        lambda d: float(d["recent"]["Close"].iloc[-1] / d["recent"]["Close"].iloc[0] - 1)
        if len(d["recent"]["Close"]) >= 2 else np.nan,
        "+.1%",
    )
    row("Rendement 20 séances", lambda d: d["return_20d"], "+.1%")
    row("Volatilité 20 j (annual.)", lambda d: d["volatility"], ".1%")
    row("VaR 95 % (1 séance)", lambda d: d["var"], ".2%")
    row("Score MECA (/100)", lambda d: d["score"], ".0f")
    row("Ratio de Sharpe", lambda d: d["sharpe"], ".2f")
    row("Prob. haussière (5 j)", lambda d: d["probability"], ".1%")
    row("RSI (14 séances)", lambda d: d["rsi"], ".1f")

    insights = []
    scored = [(s, indicators_map[s]["score"]) for s in valid if np.isfinite(indicators_map[s]["score"])]
    if len(scored) >= 2:
        highest = max(scored, key=lambda item: item[1])
        lowest = min(scored, key=lambda item: item[1])
        if highest[0] != lowest[0]:
            insights.append(f"**Risque :** **{highest[0]}** affiche le score MECA le plus élevé ({highest[1]:.0f}/100), contre {lowest[1]:.0f}/100 pour **{lowest[0]}**.")

    perf = [(s, indicators_map[s]["return_20d"]) for s in valid if np.isfinite(indicators_map[s]["return_20d"])]
    if len(perf) >= 2:
        best = max(perf, key=lambda item: item[1])
        worst = min(perf, key=lambda item: item[1])
        if best[0] != worst[0]:
            insights.append(f"**Dynamique 20 séances :** avantage à **{best[0]}** ({best[1]:+.1%}) devant **{worst[0]}** ({worst[1]:+.1%}).")

    probs = [(s, indicators_map[s]["probability"]) for s in valid if np.isfinite(indicators_map[s]["probability"])]
    if len(probs) >= 2:
        best_p = max(probs, key=lambda item: item[1])
        insights.append(f"**Signal modèle (5 séances) :** probabilité haussière la plus haute sur **{best_p[0]}** ({best_p[1]:.1%}).")

    anomalies = [s for s in valid if indicators_map[s]["anomaly"] is True]
    if anomalies:
        insights.append(f"**Anomalie détectée** sur : {', '.join(f'**{s}**' for s in anomalies)}.")

    sections = [f"**Comparaison · {' vs '.join(valid)}**", "\n".join(rows)]
    if insights:
        sections.append("**Lecture rapide**\n\n" + "\n".join(f"- {line}" for line in insights))
    missing = [symbol for symbol in symbols if symbol not in valid]
    if missing:
        sections.append(f"*Données indisponibles pour : {', '.join(missing)}.*")
    if news_map:
        news_blocks = []
        for symbol in valid:
            articles = news_map.get(symbol) or []
            if articles:
                news_blocks.append(f"- **{symbol}** : {article_line(articles[0])}")
        if news_blocks:
            sections.append("**Un titre récent par actif**\n\n" + "\n".join(news_blocks))
    sections.append("Tu veux un focus sur le risque, les actus ou une explication plus simple sur l’un d’eux ?")
    return "\n\n".join(sections)


def assistant_reply(question, symbol, indicators, news, *, focus=None):
    query = normalize(question)
    news_limit = 5 if focus in {"news", "detail"} else 3
    news_summary = "Aucun titre récent disponible."
    if news:
        news_summary = "**Derniers titres et sentiment estimé**\n\n" + "\n".join(
            f"- {article_line(article)}" for article in news[:news_limit]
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

    if focus == "risk":
        return "\n\n".join([
            f"**{symbol} · Focus risque (au {date})**",
            risk,
            anomaly,
            f"Tu veux voir aussi la tendance ou les dernières actus sur **{symbol}** ?",
        ])
    if focus == "trend":
        return "\n\n".join([
            f"**{symbol} · Focus tendance (au {date})**",
            trend,
            anomaly,
            f"Je peux aussi détailler son risque ou regarder les actus récentes sur **{symbol}**.",
        ])
    if focus == "news":
        return "\n\n".join([
            f"**{symbol} · Actualités récentes**",
            news_summary,
            f"Veux-tu que j’affiche aussi le risque ou la tendance sur **{symbol}** ?",
        ])
    if focus == "detail":
        reading_guide = (
            "**Repères de lecture.** Un score MECA proche de 100 traduit un risque historique plus élevé ; "
            "la probabilité haussière est estimée à 5 séances par le modèle entraîné sur les prix et le sentiment, "
            "sans constituer une garantie."
        )
        return "\n\n".join([
            f"**{symbol} · Analyse détaillée au {date}**",
            risk,
            trend,
            anomaly,
            reading_guide,
            news_summary,
        ])

    summary = [trend, risk] if "tendance" in query or "rsi" in query else [risk, trend]
    nudge = f"Tu veux qu’on zoome sur le risque, les actus, une version plus simple ou une comparaison avec un autre actif ?"
    return "\n\n".join([f"**{symbol} · Données au {date}**", *summary, anomaly, news_summary, nudge])
