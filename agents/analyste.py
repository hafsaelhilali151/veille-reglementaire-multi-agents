"""Agent 3 : Analyste-Impact.

Rôle : pour chaque changement détecté par le Comparateur, dire s'il s'agit de
FORME ou de FOND, évaluer son IMPACT, et le relier aux articles des AUTRES
textes (autre règlement, autre juridiction) grâce au RAG.

Fonctionnement en 4 temps (c'est ce qui en fait un agent, pas un simple appel au LLM) :

  1. TRI par règles (sans LLM)
     - un changement minuscule (≤ 2 mots, sans mot « sensible ») est classé
       « forme » directement : pas besoin de mobiliser le LLM ;
     - un changement qui touche un connecteur logique (et/ou, ne… pas, sauf),
       un verbe d'obligation (doit, peut) ou un chiffre/délai est FORCÉ en « fond ».
       Ce garde-fou corrige l'erreur du petit LLM vue à l'étape 2 (art. 65 : « ou » → « et »).
  2. RECHERCHE (RAG) des articles liés dans les autres textes.
  3. ANALYSE par le LLM, avec une sortie JSON imposée.
  4. VÉRIFICATION : citations réellement fournies par le RAG ? valeurs autorisées ?
     Sinon, on renvoie au LLM la liste de ses erreurs (max 2 essais).
"""
from __future__ import annotations

import re
import sys
import time

import llm
from rag.recherche import rechercher
from schemas import Analyse, Changement

# Le LLM recopie parfois la consigne (« une phrase : … ») : on la retire.
RE_CONSIGNE = re.compile(r"^\s*une phrase\s*:\s*", re.IGNORECASE)
# Explications où le LLM reconnaît lui-même que la source n'a pas de rapport.
RE_NEGATION = re.compile(r"\b(n'est pas lié|ne sont pas liés|pas de lien|aucun lien|ne concerne pas|"
                         r"n'a pas de rapport|sans rapport|ne mentionne pas)", re.IGNORECASE)

NATURES = {"forme", "fond"}
NIVEAUX = {"faible", "moyen", "élevé"}
MAX_TENTATIVES = 2

# Mots dont la modification change presque toujours la portée juridique.
MOTS_SENSIBLES = {
    "et", "ou", "ne", "pas", "sauf", "excepté", "uniquement", "seulement", "notamment",
    "doit", "doivent", "peut", "peuvent", "interdit", "interdite", "interdits", "obligatoire",
    "maximum", "minimum", "moins", "plus", "jours", "heures", "mois", "ans", "euros",
}

SYSTEME = (
    "Tu es juriste expert en conformité (protection des données, intelligence artificielle). "
    "Tu analyses l'impact de modifications de textes de loi. Tu réponds UNIQUEMENT en JSON, "
    "en français, sans rien inventer : tu ne cites que les sources fournies."
)


# --------------------------------------------------------------------------- #
# 1. Tri par règles
# --------------------------------------------------------------------------- #
def _mots_modifies(diff: str) -> tuple[list[str], list[str]]:
    retires = " ".join(re.findall(r"\[-(.*?)-\]", diff)).lower().split()
    ajoutes = " ".join(re.findall(r"\{\+(.*?)\+\}", diff)).lower().split()
    return retires, ajoutes


def indices_de_fond(ch: Changement) -> list[str]:
    """Raisons objectives de penser que le changement porte sur le fond."""
    if ch.type in ("ajouté", "supprimé"):
        return [f"article {ch.type}"]
    retires, ajoutes = _mots_modifies(ch.diff)
    raisons = []
    sensibles = {m.strip(".,;:()«»'") for m in retires + ajoutes} & MOTS_SENSIBLES
    if sensibles:
        raisons.append("mot(s) à portée juridique modifié(s) : " + ", ".join(sorted(sensibles)))
    # Chiffres modifiés, sauf les renvois de notes de bas de page « (19) ».
    chiffres = [m for m in retires + ajoutes if re.search(r"\d", m) and not re.fullmatch(r"\(\d+\)[.,;]?", m)]
    if chiffres:
        raisons.append("chiffre(s) modifié(s) : " + ", ".join(chiffres[:5]))
    return raisons


def tri_par_regles(ch: Changement) -> Analyse | None:
    """Renvoie une analyse directe pour les changements triviaux, sinon None."""
    if indices_de_fond(ch):
        return None
    retires, ajoutes = _mots_modifies(ch.diff)
    if max(len(retires), len(ajoutes)) <= 2:
        return Analyse(ch.juridiction, ch.code, ch.article, ch.type, "forme", "faible",
                       f"Correction mineure ({' '.join(retires) or '∅'} → {' '.join(ajoutes) or '∅'}), "
                       "sans effet sur la portée de l'article.", methode="règle")
    return None


# --------------------------------------------------------------------------- #
# 2 + 3. RAG puis LLM
# --------------------------------------------------------------------------- #
def _requete(ch: Changement) -> str:
    _, ajoutes = _mots_modifies(ch.diff)
    texte = ch.texte_apres or ch.texte_avant
    return f"{' '.join(ajoutes)} {texte[:400]}"


def _prompt(ch: Changement, contexte: str, raisons: list[str], erreurs: list[str]) -> str:
    consignes_erreurs = ""
    if erreurs:
        consignes_erreurs = ("\nTA RÉPONSE PRÉCÉDENTE ÉTAIT INVALIDE, corrige ces points :\n- "
                             + "\n- ".join(erreurs) + "\n")
    indice = ("\nIndices détectés automatiquement (le changement est donc de FOND) : "
              + "; ".join(raisons) + "\n") if raisons else ""
    return f"""CHANGEMENT À ANALYSER
Texte : {ch.code} ({ch.juridiction}), article {ch.article} — {ch.type}
Versions : {ch.version_avant} → {ch.version_apres}
Différences mot à mot ([-supprimé-] {{+ajouté+}}) :
{ch.diff[:1200]}
{indice}
SOURCES NUMÉROTÉES : articles d'AUTRES textes, peut-être liés (les seules sources autorisées) :
{contexte}
{consignes_erreurs}
Réponds avec ce JSON exactement :
{{
  "nature": "forme" ou "fond",
  "niveau_impact": "faible", "moyen" ou "élevé",
  "resume": "ce qui change concrètement, en une seule phrase",
  "acteurs": ["qui est concerné"],
  "obligations": ["ce que ces acteurs doivent faire différemment"],
  "liens": [{{"source": numéro de la source (1, 2, 3…), "explication": "pourquoi elle est liée"}}]
}}
Règles : « forme » = orthographe, traduction, renvoi, sans effet juridique → impact « faible ».
Dans "liens", N'INCLUS PAS une source sans rapport direct avec le changement ; si aucune n'est liée, mets "liens": [].""" 


def _numero_source(lien) -> int | None:
    try:
        return int(lien.get("source")) if isinstance(lien, dict) else int(lien)
    except (TypeError, ValueError):
        return None


def verifier(reponse: dict, nb_sources: int, raisons: list[str]) -> list[str]:
    """Contrôle déterministe de la réponse du LLM. Renvoie la liste des erreurs."""
    erreurs = []
    # Si les règles ont détecté du fond, la nature est imposée après coup : inutile de
    # relancer le LLM pour ça (un appel coûte ~1 min sur CPU).
    if not raisons and reponse.get("nature") not in NATURES:
        erreurs.append(f"'nature' doit valoir forme ou fond (reçu : {reponse.get('nature')!r})")
    if reponse.get("niveau_impact") not in NIVEAUX:
        erreurs.append(f"'niveau_impact' doit valoir faible, moyen ou élevé (reçu : {reponse.get('niveau_impact')!r})")
    if not str(reponse.get("resume", "")).strip():
        erreurs.append("'resume' est vide")
    for lien in reponse.get("liens") or []:
        n = _numero_source(lien)
        if n is None or not 1 <= n <= nb_sources:
            erreurs.append(f"lien {lien!r} invalide : 'source' doit être un numéro entre 1 et {nb_sources}")
    return erreurs


def analyser(ch: Changement, k_sources: int = 4) -> Analyse:
    """Analyse complète d'un changement : tri → RAG → LLM → vérification."""
    directe = tri_par_regles(ch)
    if directe:
        return directe

    raisons = indices_de_fond(ch)
    # On cherche dans les AUTRES textes : c'est l'analyse « multi-juridictions ».
    passages = rechercher(_requete(ch), k=k_sources, filtres={"code": {"$ne": ch.code}})
    citations = [p.citation() for p in passages]
    contexte = "\n\n".join(f"Source {i} {p.citation()}\n{p.texte[:600]}"
                           for i, p in enumerate(passages, 1))

    erreurs: list[str] = []
    reponse: dict = {}
    for tentative in range(1, MAX_TENTATIVES + 1):
        try:
            reponse = llm.generer(_prompt(ch, contexte, raisons, erreurs), SYSTEME, format_json=True)
        except Exception as e:                       # JSON illisible, serveur coupé…
            erreurs = [f"réponse illisible ({e})"]
            continue
        erreurs = verifier(reponse, len(passages), raisons)
        if not erreurs:
            break

    avertissements = [f"non corrigé après {MAX_TENTATIVES} essais : {e}" for e in erreurs]
    if raisons and reponse.get("nature") != "fond":
        avertissements.append(f"nature « {reponse.get('nature')} » proposée par le LLM, "
                              f"remplacée par « fond » (règle : {'; '.join(raisons)})")

    # Après les essais, on corrige ce qui peut l'être et on garde une trace.
    nature = "fond" if raisons else (reponse.get("nature") if reponse.get("nature") in NATURES else "fond")
    niveau = reponse.get("niveau_impact") if reponse.get("niveau_impact") in NIVEAUX else "moyen"
    if raisons and reponse.get("nature") != "fond" and niveau == "faible":
        # Le LLM a jugé l'impact en croyant à une simple correction de forme :
        # ce jugement n'est plus fiable, on le relève au niveau « moyen ».
        niveau = "moyen"
        avertissements.append("impact « faible » relevé à « moyen » (évalué par le LLM sur une nature erronée)")
    liens = []   # le numéro de source est remplacé par la vraie citation : aucune invention possible
    for lien in reponse.get("liens") or []:
        n = _numero_source(lien)
        if n is not None and 1 <= n <= len(passages):
            explication = str(lien.get("explication", "") if isinstance(lien, dict) else "")
            if RE_NEGATION.search(explication):
                # Le LLM a lui-même écrit que la source n'est pas liée : on l'écarte.
                avertissements.append(f"lien {citations[n - 1]} écarté (jugé non lié par le LLM)")
                continue
            liens.append({"citation": citations[n - 1], "explication": explication})
    resume = RE_CONSIGNE.sub("", str(reponse.get("resume", ""))).strip()
    return Analyse(
        ch.juridiction, ch.code, ch.article, ch.type, nature, niveau,
        (resume[:1].upper() + resume[1:]) or "Analyse indisponible.",
        [str(a) for a in reponse.get("acteurs") or []],
        [str(o) for o in reponse.get("obligations") or []],
        liens, citations, "llm", tentative,
        avertissements,
    )


# --------------------------------------------------------------------------- #
# Nœud du graphe
# --------------------------------------------------------------------------- #
def agent_analyste(etat: dict) -> dict:
    erreurs = list(etat.get("erreurs", []))
    if not llm.llm_disponible():
        erreurs.append("LLM indisponible : seuls les changements triviaux sont analysés.")
    analyses = []
    for ch in etat.get("changements", []):
        try:
            analyses.append(analyser(ch) if llm.llm_disponible() else tri_par_regles(ch))
        except Exception as e:
            erreurs.append(f"Analyse {ch.code} art. {ch.article} : {e}")
    return {**etat, "analyses": [a for a in analyses if a], "erreurs": erreurs}


if __name__ == "__main__":
    # Démo : changements entre le RGPD de 2016 et sa version consolidée.
    from agents.collecteur import collecter_eurlex
    from agents.comparateur import comparer

    print("Comparaison des deux versions du RGPD…")
    changements = comparer(collecter_eurlex("RGPD", "32016R0679"),
                           collecter_eurlex("RGPD", "02016R0679-20160504"))
    if len(sys.argv) > 1:                      # ex. : python -m agents.analyste 65 70
        changements = [c for c in changements if c.article in sys.argv[1:]]
    print(f"{len(changements)} changement(s) à analyser\n")

    debut = time.time()
    resultat = agent_analyste({"changements": changements})
    for a in resultat["analyses"]:
        print(f"■ {a.code} art. {a.article} — {a.nature.upper()} / impact {a.niveau_impact} "
              f"[{a.methode}{', ' + str(a.tentatives) + ' essai(s)' if a.methode == 'llm' else ''}]")
        print(f"  {a.resume}")
        if a.acteurs:
            print(f"  Acteurs : {', '.join(a.acteurs)}")
        for o in a.obligations:
            print(f"  Obligation : {o}")
        for l in a.liens:
            print(f"  Lien {l['citation']} : {l.get('explication', '')}")
        for w in a.avertissements:
            print(f"  ⚠ {w}")
        print()
    for e in resultat["erreurs"]:
        print("⚠", e)
    print(f"Durée : {time.time() - debut:.0f} s")
