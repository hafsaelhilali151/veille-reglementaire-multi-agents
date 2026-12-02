"""Orchestration des agents avec LangGraph.

Le graphe :

    collecte ──► indexation ──► comparaison ──┬─► planification ──► analyse ──► redaction ──► FIN
       │                                      │                                  ▲
       └──── (aucun texte collecté) ──────────┴──── (aucune modification) ───────┘

- Un ÉTAT partagé (EtatVeille) circule de nœud en nœud ; chaque agent lit ce
  dont il a besoin et ajoute son résultat.
- Les ARÊTES CONDITIONNELLES rendent le flux adaptatif : s'il n'y a rien à
  analyser, on saute directement à la rédaction.
- Le nœud PLANIFICATION décide quelles modifications méritent le LLM (budget
  de temps limité) : c'est une décision prise par le système, pas codée en dur.

Usage :  python graph.py              (MAX_ANALYSES modifiable dans .env)
         python graph.py --schema     (affiche le graphe au format Mermaid)
"""
from __future__ import annotations

import sys
import time
from datetime import date
from typing import TypedDict

from langgraph.graph import END, StateGraph

import config
from agents.analyste import analyser, indices_de_fond, tri_par_regles
from agents.collecteur import collecter_eurlex, collecter_legifrance, date_version_celex
from agents.comparateur import comparer
from agents.redacteur import agent_redacteur
from rag.indexeur import indexer
from schemas import Analyse, Changement, TexteJuridique


class EtatVeille(TypedDict, total=False):
    paires: list            # [(ancienne_version, nouvelle_version)]
    changements: list[Changement]
    a_analyser: list[Changement]
    non_analyses: list[Changement]
    analyses: list[Analyse]
    note: str
    chemin_note: str
    erreurs: list[str]
    journal: list[str]      # trace de l'exécution (utile pour la démo et le rapport)


def _log(etat: EtatVeille, message: str) -> list[str]:
    print(f"[{time.strftime('%H:%M:%S')}] {message}")
    return etat.get("journal", []) + [message]


# --------------------------------------------------------------------------- #
# Nœuds
# --------------------------------------------------------------------------- #
def _version(cible: dict, quelle: str) -> TexteJuridique:
    """Charge une version depuis data/raw/ si elle existe déjà, sinon la télécharge.

    Le cache évite de retélécharger les mêmes textes (et de déclencher la
    protection anti-robots d'EUR-Lex). Une version datée ne change jamais.
    """
    valeur = cible[quelle]
    if cible["source"] == "eurlex":
        fichier = config.RAW_DIR / f"UE_{cible['code']}_{date_version_celex(valeur)}.json"
        telecharger = lambda: collecter_eurlex(cible["code"], valeur)
    else:
        jour = date.today() if valeur == "aujourd'hui" else date.fromisoformat(valeur)
        fichier = config.RAW_DIR / f"FR_{cible['code']}_{jour.isoformat()}.json"
        telecharger = lambda: collecter_legifrance(cible["code"], cible["id"], jour)
    if fichier.exists():
        texte = TexteJuridique.charger(fichier)
        if texte.articles:
            return texte
    texte = telecharger()
    if not texte.articles:
        raise RuntimeError(f"{cible['code']} ({valeur}) : texte vide, non enregistré.")
    texte.sauvegarder(config.RAW_DIR)
    return texte


def noeud_collecte(etat: EtatVeille) -> EtatVeille:
    paires, erreurs = [], list(etat.get("erreurs", []))
    for cible in config.SURVEILLANCE:
        try:
            paires.append((_version(cible, "ancienne"), _version(cible, "nouvelle")))
        except Exception as e:
            erreurs.append(f"Collecte {cible['code']} : {e}")
    # Textes de contexte pour le RAG (ex. AI Act), même s'ils ne sont pas comparés.
    for code, celex in config.EURLEX_TEXTS.items():
        if not list(config.RAW_DIR.glob(f"UE_{code}_*.json")):
            try:
                collecter_eurlex(code, celex).sauvegarder(config.RAW_DIR)
            except Exception as e:
                erreurs.append(f"Collecte contexte {code} : {e}")
    return {**etat, "paires": paires, "erreurs": erreurs,
            "journal": _log(etat, f"Collecteur : {len(paires)} texte(s) en 2 versions")}


def noeud_indexation(etat: EtatVeille) -> EtatVeille:
    # On indexe les NOUVELLES versions + les textes de contexte : c'est l'état actuel du droit.
    fichiers = {config.RAW_DIR / f"{n.juridiction}_{n.code}_{n.date_version}.json" for _, n in etat["paires"]}
    fichiers |= {f for code in config.EURLEX_TEXTS for f in config.RAW_DIR.glob(f"UE_{code}_*.json")}
    n = indexer(sorted(f for f in fichiers if f.exists()))
    return {**etat, "journal": _log(etat, f"Indexation RAG : {n} nouveau(x) chunk(s)")}


def noeud_comparaison(etat: EtatVeille) -> EtatVeille:
    changements = [c for ancien, nouveau in etat["paires"] for c in comparer(ancien, nouveau)]
    return {**etat, "changements": changements,
            "journal": _log(etat, f"Comparateur : {len(changements)} modification(s)")}


def noeud_planification(etat: EtatVeille) -> EtatVeille:
    """Répartit les modifications : triviales (règles) / prioritaires (LLM) / reportées."""
    triviales, candidates = [], []
    for c in etat["changements"]:
        (triviales if tri_par_regles(c) else candidates).append(c)
    # Priorité : indices de fond d'abord ; puis les MODIFICATIONS d'articles existants
    # (elles changent des obligations déjà appliquées), puis les ajouts, puis les
    # suppressions ; à égalité, les articles les plus réécrits.
    ordre_type = {"modifié": 0, "ajouté": 1, "supprimé": 2}
    candidates.sort(key=lambda c: (not indices_de_fond(c), ordre_type[c.type], c.similarite))
    a_analyser = triviales + candidates[:config.MAX_ANALYSES]
    reportees = candidates[config.MAX_ANALYSES:]
    return {**etat, "a_analyser": a_analyser, "non_analyses": reportees,
            "journal": _log(etat, f"Planification : {len(triviales)} par règles, "
                                  f"{min(len(candidates), config.MAX_ANALYSES)} pour le LLM, "
                                  f"{len(reportees)} reportée(s)")}


def noeud_analyse(etat: EtatVeille) -> EtatVeille:
    analyses, erreurs = [], list(etat.get("erreurs", []))
    for c in etat["a_analyser"]:
        try:
            analyses.append(analyser(c))
        except Exception as e:
            erreurs.append(f"Analyse {c.code} art. {c.article} : {e}")
    return {**etat, "analyses": analyses, "erreurs": erreurs,
            "journal": _log(etat, f"Analyste : {len(analyses)} analyse(s)")}


def noeud_redaction(etat: EtatVeille) -> EtatVeille:
    etat = agent_redacteur(etat)
    return {**etat, "journal": _log(etat, f"Rédacteur : note enregistrée dans {etat['chemin_note']}")}


# --------------------------------------------------------------------------- #
# Graphe
# --------------------------------------------------------------------------- #
def construire_graphe():
    g = StateGraph(EtatVeille)
    g.add_node("collecte", noeud_collecte)
    g.add_node("indexation", noeud_indexation)
    g.add_node("comparaison", noeud_comparaison)
    g.add_node("planification", noeud_planification)
    g.add_node("analyse", noeud_analyse)
    g.add_node("redaction", noeud_redaction)

    g.set_entry_point("collecte")
    g.add_conditional_edges("collecte", lambda e: "indexation" if e["paires"] else "redaction",
                            {"indexation": "indexation", "redaction": "redaction"})
    g.add_edge("indexation", "comparaison")
    g.add_conditional_edges("comparaison", lambda e: "planification" if e["changements"] else "redaction",
                            {"planification": "planification", "redaction": "redaction"})
    g.add_edge("planification", "analyse")
    g.add_edge("analyse", "redaction")
    g.add_edge("redaction", END)
    return g.compile()


if __name__ == "__main__":
    graphe = construire_graphe()
    if "--schema" in sys.argv:
        print(graphe.get_graph().draw_mermaid())
        sys.exit()
    debut = time.time()
    final = graphe.invoke({"erreurs": [], "journal": []})
    print(f"\nTerminé en {time.time() - debut:.0f} s. Note : {final['chemin_note']}")
    for e in final.get("erreurs", []):
        print("⚠", e)
