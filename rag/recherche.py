"""RAG, partie 2 : recherche HYBRIDE (sémantique + mots-clés).

Pourquoi hybride ? (point à défendre en soutenance)
  - La recherche VECTORIELLE comprend le sens : « supprimer mes données » retrouve
    l'article sur le « droit à l'effacement », même sans mot commun.
  - La recherche BM25 (mots-clés) est forte sur les termes juridiques exacts :
    « délégué à la protection des données », « sanction », « article 83 ».
  - On fusionne les deux classements avec la Reciprocal Rank Fusion (RRF) :
        score(d) = Σ 1 / (60 + rang(d))
    méthode simple, sans paramètre à apprendre, très utilisée en pratique.
"""
from __future__ import annotations

import re
import sys
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

from rank_bm25 import BM25Okapi

from rag.indexeur import collection, encoder

MOTS_VIDES = set("""le la les l un une des du de d et ou à au aux en dans par pour sur
avec sans ce cette ces qui que quoi dont est sont être a ont il elle ils elles se sa son
ses leur leurs ne pas plus quel quelle quels quelles comment est-ce y""".split())


@dataclass
class Passage:
    juridiction: str
    code: str
    article: str
    titre: str
    texte: str
    version: str
    source: str
    score: float

    def citation(self) -> str:
        return f"[{self.code}, art. {self.article}]"


def _tokeniser(texte: str) -> list[str]:
    texte = unicodedata.normalize("NFKD", texte.lower())
    texte = "".join(c for c in texte if not unicodedata.combining(c))  # sans accents
    return [m for m in re.findall(r"[a-z0-9]+", texte) if m not in MOTS_VIDES and len(m) > 1]


@lru_cache(maxsize=1)
def _index_bm25():
    """Construit l'index BM25 en mémoire à partir des documents de ChromaDB."""
    tout = collection().get(include=["documents", "metadatas"])
    bm25 = BM25Okapi([_tokeniser(d) for d in tout["documents"]])
    return bm25, tout["ids"], tout["documents"], tout["metadatas"]


def _respecte(meta: dict, filtres: dict | None) -> bool:
    """Filtres simples : {"code": "RGPD"} (égal) ou {"code": {"$ne": "RGPD"}} (différent)."""
    for cle, valeur in (filtres or {}).items():
        if isinstance(valeur, dict) and "$ne" in valeur:
            if meta.get(cle) == valeur["$ne"]:
                return False
        elif meta.get(cle) != valeur:
            return False
    return True


def _where_chroma(filtres: dict | None) -> dict | None:
    """Traduit nos filtres au format ChromaDB (plusieurs conditions → $and)."""
    if not filtres:
        return None
    conditions = [{k: v} for k, v in filtres.items()]
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def recherche_vectorielle(question: str, k: int = 20, filtres: dict | None = None) -> list[str]:
    res = collection().query(query_embeddings=encoder([question], est_question=True),
                             n_results=k, where=_where_chroma(filtres))
    return res["ids"][0]


def recherche_bm25(question: str, k: int = 20, filtres: dict | None = None) -> list[str]:
    bm25, ids, _, metas = _index_bm25()
    scores = bm25.get_scores(_tokeniser(question))
    classement = sorted(range(len(ids)), key=lambda i: scores[i], reverse=True)
    return [ids[i] for i in classement if scores[i] > 0 and _respecte(metas[i], filtres)][:k]


def rechercher(question: str, k: int = 5, filtres: dict | None = None,
               mode: str = "hybride", poids_bm25: float = 0.5) -> list[Passage]:
    """Renvoie les k articles les plus pertinents (un seul passage par article).

    filtres    : ex. {"juridiction": "UE"} ou {"code": "AI_ACT"}
    mode       : "hybride" (défaut), "vecteur" ou "bm25" (utile pour l'évaluation)
    poids_bm25 : poids de BM25 dans la fusion (le vecteur a un poids de 1).
    """
    classements = []   # (poids, liste d'ids classés)
    if mode in ("hybride", "vecteur"):
        classements.append((1.0, recherche_vectorielle(question, 20, filtres)))
    if mode in ("hybride", "bm25"):
        classements.append((poids_bm25 if mode == "hybride" else 1.0,
                            recherche_bm25(question, 20, filtres)))

    scores: dict[str, float] = {}
    for poids, classement in classements:
        for rang, id_ in enumerate(classement):
            scores[id_] = scores.get(id_, 0.0) + poids / (60 + rang + 1)

    _, ids, docs, metas = _index_bm25()
    position = {id_: i for i, id_ in enumerate(ids)}
    resultats, deja_vus = [], set()
    for id_ in sorted(scores, key=scores.get, reverse=True):
        m = metas[position[id_]]
        cle = (m["code"], m["version"], m["article"])
        if cle in deja_vus:           # un article long peut avoir plusieurs chunks
            continue
        deja_vus.add(cle)
        resultats.append(Passage(m["juridiction"], m["code"], m["article"], m["titre"],
                                 docs[position[id_]], m["version"], m["source"], round(scores[id_], 4)))
        if len(resultats) == k:
            break
    return resultats


def formater_contexte(passages: list[Passage], max_car: int = 1200) -> str:
    """Prépare les passages pour le prompt d'un LLM, avec leur citation."""
    return "\n\n".join(f"{p.citation()}\n{p.texte[:max_car]}" for p in passages)


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Quelles pratiques d'intelligence artificielle sont interdites ?"
    print(f"Question : {question}\n")
    for p in rechercher(question):
        print(f"{p.score:.4f}  {p.citation():<22} {p.titre[:70]}")
