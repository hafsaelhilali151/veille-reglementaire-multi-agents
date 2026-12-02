"""Configuration centrale du projet : périmètre de la veille.

Thème choisi : protection des données et intelligence artificielle.
Deux juridictions : Union européenne (EUR-Lex) et France (Légifrance).
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"          # textes collectés (JSON, un fichier par version)

# --- Textes surveillés -------------------------------------------------------
# EUR-Lex : identifiés par leur numéro CELEX.
#   3AAAAR#### = texte d'origine ; 0AAAAR####-AAAAMMJJ = version consolidée datée.
EURLEX_TEXTS = {
    "RGPD": "32016R0679",
    "AI_ACT": "32024R1689",
}

# Légifrance : identifiés par leur LEGITEXT. La date permet d'obtenir
# la version en vigueur à ce moment-là (utile pour le Comparateur-Versions).
LEGIFRANCE_TEXTS = {
    "LOI_INFORMATIQUE_LIBERTES": "LEGITEXT000006068624",  # loi n° 78-17 du 6 janvier 1978
}

# --- Veille : quelles versions comparer ? ---------------------------------------
# EUR-Lex : deux numéros CELEX (texte d'origine → version consolidée).
# Légifrance : deux DATES (version en vigueur à chaque date ; "aujourd'hui" = date du jour).
SURVEILLANCE = [
    {"source": "eurlex", "code": "RGPD", "ancienne": "32016R0679", "nouvelle": "02016R0679-20160504"},
    {"source": "legifrance", "code": "LOI_INFORMATIQUE_LIBERTES", "id": "LEGITEXT000006068624",
     "ancienne": os.getenv("VEILLE_DATE_DEBUT", "2024-01-01"), "nouvelle": "aujourd'hui"},
]
# Nombre maximal de modifications envoyées au LLM par exécution (~80 s chacune sur CPU).
MAX_ANALYSES = int(os.getenv("MAX_ANALYSES", "5"))

# --- RAG ----------------------------------------------------------------------
CHROMA_DIR = DATA_DIR / "chroma"
COLLECTION = "textes_juridiques"
# Modèle d'embeddings multilingue (~470 Mo), entraîné pour la recherche documentaire.
# Il attend les préfixes « query: » pour une question et « passage: » pour un document.
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
TAILLE_MAX_CHUNK = 1500   # caractères ; les articles plus longs sont découpés par alinéa

# --- LLM local (Ollama) -------------------------------------------------------
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
# qwen2.5:3b (~2 Go) : adapté à un PC 8 Go sans GPU, bon en français et en JSON.
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

# --- Identifiants API Légifrance (portail PISTE, inscription gratuite) --------
PISTE_CLIENT_ID = os.getenv("PISTE_CLIENT_ID", "")
PISTE_CLIENT_SECRET = os.getenv("PISTE_CLIENT_SECRET", "")
# "sandbox" = environnement de test (données incomplètes) ; "production" = vraies données.
# Les identifiants d'une application Sandbox ne marchent QUE sur la sandbox, et inversement.
PISTE_ENV = os.getenv("PISTE_ENV", "production").lower()
_PREFIXE = "sandbox-" if PISTE_ENV == "sandbox" else ""
PISTE_OAUTH_URL = f"https://{_PREFIXE}oauth.piste.gouv.fr/api/oauth/token"
LEGIFRANCE_API_URL = f"https://{_PREFIXE}api.piste.gouv.fr/dila/legifrance/lf-engine-app"
