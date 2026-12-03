"""Agent 1 : Collecteur-Textes.

Rôle : aller chercher les textes officiels et les découper ARTICLE PAR ARTICLE.
Ce découpage « juridique » (au lieu d'un découpage par nombre de caractères)
sert à la fois au Comparateur (diff article par article) et au RAG (un chunk =
un article citable).

Trois sources :
  - EUR-Lex   : page HTML publique, identifiée par numéro CELEX ;
  - Légifrance: API officielle via le portail PISTE (OAuth2) ;
  - Fichier .txt local : solution de secours (ou 3e juridiction, ex. Maroc).
"""
from __future__ import annotations

import re
import time
from datetime import date, datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup

import config
from schemas import Article, TexteJuridique

HEADERS = {"User-Agent": "Mozilla/5.0 (projet-etudiant veille-reglementaire)"}
RE_TITRE_ARTICLE = re.compile(r"^Article\s+(\d+[a-z]*(?:\s*(?:bis|ter|quater))?)\s*$", re.IGNORECASE)


# Marqueurs de consolidation EUR-Lex (▼B, ▼M1, ►C1, ◄) : purement typographiques.
RE_MARQUEURS = re.compile(r"[▼►]\s?[A-Z]\d*|◄")


def _nettoyer(texte: str) -> str:
    texte = RE_MARQUEURS.sub(" ", texte.replace("\xa0", " "))
    texte = re.sub(r"[ \t]+", " ", texte)
    texte = re.sub(r"\n\s*\n+", "\n", texte)
    return texte.strip()


# --------------------------------------------------------------------------- #
# EUR-Lex
# --------------------------------------------------------------------------- #
def collecter_eurlex(code: str, celex: str, langue: str = "FR") -> TexteJuridique:
    """Télécharge un texte EUR-Lex et le découpe en articles.

    `celex` peut désigner le texte d'origine (ex. 32016R0679) ou une version
    consolidée datée (ex. 02016R0679-20160504).
    """
    url = f"https://eur-lex.europa.eu/legal-content/{langue}/TXT/HTML/?uri=CELEX:{celex}"
    reponse = requests.get(url, headers=HEADERS, timeout=60)
    if reponse.status_code != 200 or len(reponse.content) < 1000:
        # EUR-Lex renvoie « 202 + page vide » quand sa protection anti-robots se déclenche.
        # Secours : le Cellar de l'Office des publications, l'API officielle prévue pour
        # les accès automatisés, qui sert le même document.
        cellar = f"https://publications.europa.eu/resource/celex/{celex}"
        reponse = requests.get(cellar, timeout=90, headers={
            **HEADERS, "Accept": "application/xhtml+xml, text/html", "Accept-Language": "fra"})
        if reponse.status_code != 200 or len(reponse.content) < 1000:
            raise RuntimeError(f"EUR-Lex a bloqué la requête (protection anti-robots) et le Cellar "
                               f"a répondu HTTP {reponse.status_code}. Réessayer plus tard.")
        url = cellar
    soup = BeautifulSoup(reponse.content, "html.parser")

    titre_el = soup.find(class_="oj-doc-ti") or soup.find("title")
    titre = _nettoyer(titre_el.get_text(" ")) if titre_el else celex

    articles = _articles_eurlex_balises(soup) or _articles_par_regex(soup.get_text("\n"))

    if not articles:
        raise RuntimeError(f"EUR-Lex {celex} : aucun article trouvé dans la page.")
    return TexteJuridique("UE", code, celex, titre, date_version_celex(celex), url, articles)


def date_version_celex(celex: str) -> str:
    """Date de la consolidation si présente dans le CELEX (0…-AAAAMMJJ), sinon « origine »."""
    m = re.search(r"-(\d{8})$", celex)
    return datetime.strptime(m.group(1), "%Y%m%d").date().isoformat() if m else "origine"


def _articles_eurlex_balises(soup: BeautifulSoup) -> list[Article]:
    """Balisage EUR-Lex : <div class="eli-subdivision" id="art_N">.

    Classes des titres : « oj-ti-art » (Journal officiel) ou
    « title-article-norm » (versions consolidées).
    """
    articles = []
    for div in soup.find_all("div", class_="eli-subdivision", id=re.compile(r"^art_\d+\w*$")):
        ti = div.find(class_=["oj-ti-art", "title-article-norm"])
        sti = div.find(class_=["oj-sti-art", "stitle-article-norm"])
        numero = re.sub(r"(?i)^article\s+", "", _nettoyer(ti.get_text(" "))) if ti else div["id"][4:]
        numero = "1" if numero.lower() in ("premier", "1er") else numero   # « Article premier »
        intitule = _nettoyer(sti.get_text(" ")) if sti else ""
        for el in (ti, sti):
            if el:
                el.extract()
        articles.append(Article(numero, intitule, _nettoyer(div.get_text("\n"))))
    return articles


def _articles_par_regex(texte: str) -> list[Article]:
    """Solution de repli : repère les lignes « Article N » dans du texte brut.

    Sert pour les versions consolidées EUR-Lex (autre mise en page) et les
    fichiers .txt locaux.
    """
    articles, courant, lignes = [], None, []
    for ligne in (l.strip() for l in texte.splitlines()):
        m = RE_TITRE_ARTICLE.match(ligne)
        if m:
            if courant:
                articles.append(_construire_article(courant, lignes))
            courant, lignes = m.group(1), []
        elif courant and ligne:
            lignes.append(ligne)
    if courant:
        articles.append(_construire_article(courant, lignes))
    return articles


def _construire_article(numero: str, lignes: list[str]) -> Article:
    # Si la 1re ligne est courte et sans point final, c'est l'intitulé.
    titre = ""
    if lignes and len(lignes[0]) < 120 and not lignes[0].endswith((".", ";", ":")):
        titre = lignes.pop(0)
    return Article(numero, titre, _nettoyer("\n".join(lignes)))


# --------------------------------------------------------------------------- #
# Légifrance (API PISTE)
# --------------------------------------------------------------------------- #
_jeton_cache: dict = {}


def _jeton_piste() -> str:
    """Obtient un jeton OAuth2 (client_credentials), mis en cache ~1 h."""
    if _jeton_cache.get("expire", 0) > time.time():
        return _jeton_cache["jeton"]
    if not (config.PISTE_CLIENT_ID and config.PISTE_CLIENT_SECRET):
        raise RuntimeError(
            "Identifiants PISTE manquants : renseignez PISTE_CLIENT_ID et "
            "PISTE_CLIENT_SECRET dans le fichier .env (voir README)."
        )
    r = requests.post(config.PISTE_OAUTH_URL, data={
        "grant_type": "client_credentials",
        "client_id": config.PISTE_CLIENT_ID,
        "client_secret": config.PISTE_CLIENT_SECRET,
        "scope": "openid",
    }, timeout=30)
    r.raise_for_status()
    d = r.json()
    _jeton_cache.update(jeton=d["access_token"], expire=time.time() + d.get("expires_in", 3600) - 60)
    return _jeton_cache["jeton"]


def collecter_legifrance(code: str, legitext: str, date_version: date | None = None) -> TexteJuridique:
    """Récupère la version d'un texte en vigueur à `date_version` (aujourd'hui par défaut)."""
    date_version = date_version or date.today()
    horodatage_ms = int(datetime.combine(date_version, datetime.min.time()).timestamp() * 1000)
    r = requests.post(
        f"{config.LEGIFRANCE_API_URL}/consult/legiPart",
        headers={"Authorization": f"Bearer {_jeton_piste()}", "Content-Type": "application/json"},
        json={"textId": legitext, "date": horodatage_ms},
        timeout=60,
    )
    if r.status_code == 429:
        minutes = int(r.headers.get("Retry-After", "0")) // 60
        raise RuntimeError(
            f"quota PISTE atteint ou pas encore actif (HTTP 429) : réessayer dans ~{minutes} min. "
            "Vérifier aussi que l'API Légifrance est cochée dans l'application et que ses CGU sont acceptées."
        )
    if r.status_code == 403:
        raise RuntimeError("accès refusé (HTTP 403) : l'application n'est pas abonnée à l'API Légifrance.")
    r.raise_for_status()
    d = r.json()

    articles: list[Article] = []
    _parcourir_sections_legifrance(d, articles, horodatage_ms)
    articles.sort(key=lambda a: _cle_tri_numero(a.numero))
    url = f"https://www.legifrance.gouv.fr/loda/id/{legitext}/{date_version.isoformat()}"
    titre = d.get("title") or d.get("titre") or legitext
    return TexteJuridique("FR", code, legitext, titre, date_version.isoformat(), url, articles)


def _cle_tri_numero(numero: str) -> tuple:
    """Tri naturel : 2 < 10 < 10-1 < 10 bis."""
    return tuple(int(p) if p.isdigit() else p for p in re.findall(r"\d+|[a-z]+", numero.lower()))


def _parcourir_sections_legifrance(noeud: dict, sortie: list[Article], date_ms: int) -> None:
    """La réponse Légifrance est un arbre (sections > sous-sections > articles).

    L'API renvoie aussi les articles ABROGÉS : on ne garde que ceux en vigueur à
    la date demandée (dateDebut ≤ date < dateFin), ce qui donne la bonne version
    du texte à n'importe quelle date passée.
    """
    for a in noeud.get("articles") or []:
        debut, fin = int(a.get("dateDebut") or 0), int(a.get("dateFin") or 2**62)
        if not debut <= date_ms < fin:
            continue
        contenu = BeautifulSoup(a.get("content") or "", "html.parser").get_text("\n")
        if contenu.strip():
            sortie.append(Article(str(a.get("num") or a.get("id")), "", _nettoyer(contenu)))
    for s in noeud.get("sections") or []:
        _parcourir_sections_legifrance(s, sortie, date_ms)


# --------------------------------------------------------------------------- #
# Fichier local (secours / juridiction supplémentaire)
# --------------------------------------------------------------------------- #
def collecter_fichier(juridiction: str, code: str, chemin: str | Path,
                      date_version: str, titre: str = "") -> TexteJuridique:
    """Charge un texte copié dans un .txt (titres d'articles sur leur propre ligne)."""
    texte = Path(chemin).read_text(encoding="utf-8")
    return TexteJuridique(juridiction, code, str(chemin), titre or code, date_version,
                          f"file://{Path(chemin).resolve()}", _articles_par_regex(texte))


# --------------------------------------------------------------------------- #
# Point d'entrée de l'agent (utilisé plus tard par l'orchestrateur LangGraph)
# --------------------------------------------------------------------------- #
def agent_collecteur(etat: dict) -> dict:
    """Collecte tous les textes de config.py et les enregistre dans data/raw/."""
    collectes, erreurs = [], []
    for code, celex in config.EURLEX_TEXTS.items():
        try:
            t = collecter_eurlex(code, celex)
            t.sauvegarder(config.RAW_DIR)
            collectes.append(t)
        except Exception as e:  # on continue même si une source échoue
            erreurs.append(f"EUR-Lex {code} : {e}")
    for code, legitext in config.LEGIFRANCE_TEXTS.items():
        try:
            t = collecter_legifrance(code, legitext)
            t.sauvegarder(config.RAW_DIR)
            collectes.append(t)
        except Exception as e:
            erreurs.append(f"Légifrance {code} : {e}")
    return {**etat, "textes": collectes, "erreurs": etat.get("erreurs", []) + erreurs}


if __name__ == "__main__":
    resultat = agent_collecteur({})
    for t in resultat["textes"]:
        print(f"[{t.juridiction}] {t.code:<28} {len(t.articles):>4} articles  (version : {t.date_version})")
    for e in resultat["erreurs"]:
        print("⚠", e)
