"""Fiches financières locales et recherche par similarité TF-IDF."""

import re
import unicodedata
from dataclasses import dataclass
from difflib import get_close_matches
from functools import lru_cache

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

__all__ = [
    "CONFIDENCE_THRESHOLD",
    "extract_relevant_sentences",
    "extract_sourced_sentences",
    "find_best_card",
    "normalize",
    "query_terms",
]


@dataclass(frozen=True)
class Fiche:
    titre: str
    mots_cles: str
    contenu: str


FICHES = (
    Fiche("Actions", "action actions titre boursier part entreprise acheter actionnaire",
          "Une action représente une part du capital d’une entreprise. Son détenteur peut bénéficier d’une hausse du cours ou d’un dividende si une distribution est décidée. Il supporte aussi le risque de baisse, jusqu’à la perte de sa mise."),
    Fiche("Obligations", "obligation obligations coupon emprunt obligataire échéance créancier",
          "Une obligation est un titre de dette. L’émetteur s’engage, selon le contrat, à payer des intérêts et à rembourser le principal. Sa valeur peut baisser lorsque les taux montent ou que le risque de défaut augmente."),
    Fiche("ETF", "etf fonds indiciel tracker fonds cote investir etf réplication",
          "Un ETF est un fonds coté en Bourse. Beaucoup cherchent à reproduire un indice. Pour comparer deux ETF, examinez les frais, l’écart de suivi, la liquidité, la méthode de réplication et l’exposition aux devises."),
    Fiche("Indices boursiers", "indice indices boursiers panier référence benchmark bourse capitalisation",
          "Un indice boursier mesure l’évolution d’un panier de titres selon des règles de composition et de pondération. Un indice de prix suit les cours. Un indice de rendement total tient également compte du réinvestissement des dividendes."),
    Fiche("Crypto-monnaies", "crypto monnaies cryptomonnaie cryptoactifs blockchain monnaie numérique wallet",
          "Les cryptoactifs sont des actifs numériques transférables sur des registres distribués. Leurs usages et leurs droits varient selon le jeton. Les risques incluent la volatilité, la perte des clés, les défaillances de plateforme et les problèmes de liquidité."),
    Fiche("Inflation", "inflation prix à la consommation pouvoir achat hausse prix déflation désinflation",
          "L’inflation est l’augmentation du niveau général des prix. Si les revenus progressent moins vite que les prix, le pouvoir d’achat recule. La désinflation correspond à une hausse des prix qui ralentit. La déflation est une baisse du niveau général des prix."),
    Fiche("Taux directeurs de la BCE et de la Fed", "taux directeurs banque centrale bce fed politique monétaire hausse baisse des taux",
          "La BCE et la Réserve fédérale américaine orientent les conditions monétaires par leurs taux directeurs. Une hausse tend à renchérir le crédit et à freiner la demande. Les effets sur l’inflation et l’activité se transmettent avec des délais variables."),
    Fiche("Diversification", "diversifier diversification portefeuille allocation corrélation répartir placements",
          "Diversifier consiste à répartir les expositions entre plusieurs actifs, secteurs ou régions dont les rendements ne réagissent pas tous de la même façon. Cela réduit le risque de concentration. En période de crise, les corrélations peuvent augmenter."),
    Fiche("Gestion du risque", "gérer risques gestion risque limite exposition portefeuille perte",
          "La gestion du risque consiste à identifier les pertes possibles, choisir une exposition compatible avec la capacité à les supporter, puis suivre cette exposition. La taille des positions, la liquidité et les scénarios défavorables sont des éléments centraux."),
    Fiche("Ratio de Sharpe", "ratio sharpe sharp ch arpe rendement ajusté risque calcul",
          "Le ratio de Sharpe divise le rendement excédentaire par rapport au taux sans risque par la volatilité de cet excédent. Comparez des ratios calculés sur la même période et à la même fréquence. La mesure traite la volatilité à la hausse et à la baisse de la même façon."),
    Fiche("VaR", "var value at risk valeur risque quantile perte seuil 95",
          "La VaR mesure un seuil de perte pour un horizon et un niveau de confiance donnés. Une VaR journalière à 95 % de 2 % signifie que le modèle estime à environ 5 % la probabilité de dépasser 2 % de perte sur une journée. Elle ne donne pas l’ampleur des pertes au-delà du seuil."),
    Fiche("Drawdown", "drawdown draw down perte sommet creux recul maximum",
          "Le drawdown mesure le recul par rapport à un précédent sommet. Le drawdown maximal retient le plus grand de ces reculs sur la période. Une baisse de 100 à 80 correspond à un drawdown de 20 %. Il faut ensuite une hausse de 25 % pour revenir à 100."),
    Fiche("RSI", "rsi relative strength index force relative surachat survente",
          "Le RSI mesure la dynamique des gains et pertes récents sur une échelle de 0 à 100, souvent sur 14 séances. Les niveaux 70 et 30 signalent respectivement un surachat ou une survente selon la convention. Un RSI extrême peut persister en tendance."),
    Fiche("Moyennes mobiles", "moyenne mobile moyennes mobiles sma ema lissage croisement tendance",
          "Une moyenne mobile lisse les cours sur une fenêtre d’observations. La moyenne simple donne le même poids à chaque cours. La moyenne exponentielle privilégie les plus récents. Toutes deux réagissent avec retard aux retournements."),
    Fiche("PER", "per p e price earnings bénéfice par action multiple valorisation",
          "Le PER, aussi appelé P/E, divise le cours par le bénéfice par action. Avec un cours de 60 et un bénéfice par action de 5, le PER vaut 12. Comparez des entreprises comparables et des bénéfices calculés sur le même horizon. Le PER est peu interprétable si les bénéfices sont négatifs."),
    Fiche("Dividendes", "dividende dividendes distribution action rendement détachement",
          "Un dividende est une distribution décidée par l’entreprise au profit de ses actionnaires. Le rendement du dividende rapporte la distribution annuelle au cours. Ce rendement peut augmenter parce que le cours baisse, et la distribution future peut être réduite."),
    Fiche("Effet de levier", "levier effet levier marge emprunt multiplicateur liquidation",
          "L’effet de levier permet de prendre une exposition supérieure au capital engagé. Avec une exposition égale à deux fois le capital, un mouvement de 5 % représente environ 10 % du capital avant les frais. Le levier amplifie aussi les pertes et peut entraîner une liquidation."),
    Fiche("Analyse fondamentale et analyse technique", "analyse fondamentale technique différence graphique valorisation comptes tendance",
          "L’analyse fondamentale examine les comptes, les flux de trésorerie et les perspectives pour évaluer un actif. L’analyse technique étudie les prix et les volumes pour caractériser le comportement du marché. Les deux approches évaluent des informations différentes."),
    Fiche("Finance d’entreprise", "finance entreprise investissement financement structure capital wacc",
          "La finance d’entreprise couvre les décisions d’investissement, de financement et de distribution. Un projet peut être évalué en actualisant ses flux futurs à un taux qui reflète leur risque. Le financement combine généralement dette et capitaux propres."),
    Fiche("Trésorerie", "trésorerie tresorie cash flux trésorerie liquidités bfr entreprise",
          "La trésorerie regroupe les liquidités mobilisables pour payer les engagements. Une entreprise rentable peut manquer de liquidités si ses clients paient tard ou si ses stocks augmentent. Le suivi des encaissements et décaissements aide à anticiper ces écarts."),
    Fiche("Volatilité", "volatilité volatilitée volatilte écart type fluctuation dispersion annualisée",
          "La volatilité mesure la dispersion des rendements, généralement par leur écart-type. À fréquence quotidienne, on multiplie souvent l’écart-type par la racine du nombre de séances annuelles pour l’annualiser. Elle mesure l’amplitude des fluctuations dans les deux sens."),
    Fiche("Produit intérieur brut", "pib gdp croissance production récession économie activité",
          "Le PIB mesure la valeur de la production finale réalisée sur un territoire durant une période. Le PIB réel corrige l’effet des prix, ce qui permet d’étudier la croissance du volume produit. Le PIB par habitant et les indicateurs de répartition répondent à d’autres questions."),
    Fiche("Courbe des taux", "courbe taux inversion pente rendements maturité échéance",
          "La courbe des taux compare les rendements d’emprunts de qualité de crédit comparable selon leur échéance. Elle peut s’inverser lorsque les taux courts dépassent les taux longs. Sa forme reflète notamment les anticipations de taux et les primes de terme."),
    Fiche("Taux de change", "taux change devise devises forex monnaie appréciation dépréciation risque",
          "Un taux de change indique le prix d’une devise dans une autre. Il varie notamment avec les écarts de taux, les perspectives économiques et les flux de capitaux. Pour un investisseur, la conversion peut amplifier ou réduire le rendement d’un placement étranger."),
    Fiche("Liquidité de marché", "liquidité marché carnet ordre spread bid ask écart achat vente",
          "La liquidité de marché décrit la facilité à acheter ou vendre rapidement sans déplacer fortement le prix. L’écart entre les meilleurs prix acheteur et vendeur donne une indication du coût immédiat. La profondeur du carnet compte aussi pour les ordres importants."),
    Fiche("Intérêts composés", "intérêts composés capitalisation rendement épargne formule",
          "Les intérêts composés s’accumulent lorsque les intérêts d’une période s’ajoutent au capital qui produit les intérêts suivants. À 5 % par an, 100 deviennent 110,25 après deux ans, hors frais et impôts."),
    Fiche("FinTech", "fintech technologie financière paiement numérique finance",
          "La FinTech regroupe les usages de la technologie dans les services financiers, par exemple les paiements numériques, l’analyse automatisée et les plateformes de financement. La qualité des données, la protection des utilisateurs et la résilience opérationnelle en font partie."),
    Fiche("Chômage", "chômage emploi taux chômage population active",
          "Le taux de chômage rapporte le nombre de chômeurs à la population active. Dans les comparaisons internationales, la définition tient notamment compte de la disponibilité et de la recherche d’un emploi. Le taux d’activité complète cet indicateur."),
    Fiche("Fonctionnement de MECA", "meca techno finpilot fonctionnement assistant moteur modèle prédiction scraping",
          "MECA calcule ses indicateurs à partir des cours et analyse les titres d’actualité avec ses modèles locaux. Pour une question théorique, il recherche une fiche par similarité textuelle. Une probabilité de hausse reste une estimation du modèle."),
    Fiche("Principes d’investissement", "comment investir débuter investissement placement épargne horizon objectif frais",
          "Pour comparer des placements, commencez par définir l’objectif, l’horizon et la perte que vous pourriez supporter. Examinez ensuite les frais, la diversification et la disponibilité des fonds. Une somme destinée à une dépense proche a des besoins différents d’une épargne de long terme."),
)

STOP_WORDS = set("""
    a ai au aux ca ce ces cet cette comment dans de des du en est et explique expliquer
    faire il je la le les leur lui ma me mes moi mon on ou par pas peux pour pourquoi
    qu quand que quel quelle quels quelles qui quoi s sa se ses son sur t ta te tes
    toi ton tu un une va veut vous votre c d l n y aujourd hui
""".split())
CONFIDENCE_THRESHOLD = 0.24


def normalize(text):
    plain = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in plain if not unicodedata.combining(char))


def query_terms(text):
    return [word for word in re.findall(r"[a-z0-9]+", normalize(text)) if word not in STOP_WORDS]


@lru_cache(maxsize=1)
def search_index():
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"\b\w+\b")
    documents = [" ".join(query_terms(f"{card.titre} {card.mots_cles} {card.mots_cles} {card.contenu}"))
                 for card in FICHES]
    matrix = vectorizer.fit_transform(documents)
    words = sorted(word for word in vectorizer.vocabulary_ if " " not in word)
    return vectorizer, matrix, words


def find_best_card(question):
    """Renvoie la fiche la plus proche et son score, ou aucune fiche sans correspondance."""
    vectorizer, matrix, words = search_index()
    terms = query_terms(question)
    corrected = []
    for term in terms:
        if len(term) >= 5 and term not in vectorizer.vocabulary_:
            matches = get_close_matches(term, words, n=1, cutoff=0.82)
            term = matches[0] if matches else term
        corrected.append(term)
    vector = vectorizer.transform([" ".join(corrected)])
    if not vector.nnz:
        return None, 0.0
    scores = cosine_similarity(vector, matrix)[0]
    best = int(scores.argmax())
    return FICHES[best], float(scores[best])


def extract_relevant_sentences(query, texts, top_k=3):
    """Renvoie jusqu'à top_k phrases pertinentes issues des textes fournis."""
    if isinstance(texts, str):
        texts = (texts,)
    return [sentence for sentence, _ in _rank_sentences(query, texts, top_k)]


def extract_sourced_sentences(query, documents, top_k=4):
    """Classe les phrases de documents contenant un texte, une source et une URL."""
    documents = list(documents)
    return [
        {
            "sentence": sentence,
            "title": document.get("title") or document.get("source") or document["url"],
            "source": document.get("source") or document.get("title") or document["url"],
            "url": document["url"],
            "date": document.get("date"),
        }
        for sentence, index in _rank_sentences(query, (document["text"] for document in documents), top_k)
        for document in (documents[index],)
    ]


def _rank_sentences(query, texts, top_k):
    query = " ".join(query_terms(query))
    if not query or top_k <= 0:
        return []
    candidates = {}
    for source, text in enumerate(texts):
        for paragraph in re.split(r"\n\s*\n", text):
            # Les séparateurs décimaux et les initiales ne terminent pas une phrase.
            sentences = re.split(r"(?<!\b[A-ZÀ-Ü])(?<=[.!?…])\s+", paragraph)
            for sentence in sentences:
                sentence = " ".join(sentence.split())
                terms = " ".join(query_terms(sentence))
                if terms:
                    candidates.setdefault(terms, (sentence, source))
    if not candidates:
        return []
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"\b\w+\b")
    matrix = vectorizer.fit_transform(candidates)
    scores = cosine_similarity(vectorizer.transform([query]), matrix)[0]
    results = []
    selected = []
    rows = list(candidates.values())
    for index in scores.argsort()[::-1]:
        if scores[index] <= 0:
            break
        if selected and cosine_similarity(matrix[index], matrix[selected]).max() >= 0.75:
            continue
        results.append(rows[index])
        selected.append(index)
        if len(results) >= top_k:
            break
    return results
