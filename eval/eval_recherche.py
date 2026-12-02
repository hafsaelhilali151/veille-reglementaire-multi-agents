"""Évaluation de la recherche du RAG : vecteur seul vs BM25 seul vs hybride.

Jeu de test : 30 questions en langage courant, avec le ou les articles attendus
(eval/questions_recherche.json, rédigé à la main à partir des textes officiels).

Métriques classiques de recherche d'information :
  - Hit@1 : l'article attendu est-il en 1re position ?
  - Hit@5 : est-il dans les 5 premiers ? (c'est ce que le LLM verra)
  - MRR   : Mean Reciprocal Rank = moyenne de 1/rang du 1er bon résultat.

Usage : python -m eval.eval_recherche
"""
import json
from pathlib import Path

from rag.recherche import rechercher

QUESTIONS = json.loads((Path(__file__).parent / "questions_recherche.json").read_text(encoding="utf-8"))


def evaluer(mode: str, k: int = 5) -> tuple[dict, list]:
    hit1 = hit5 = rr = 0.0
    echecs = []
    for q in QUESTIONS:
        attendus = {tuple(a) for a in q["attendu"]}
        trouves = [(p.code, p.article) for p in rechercher(q["question"], k=k, mode=mode)]
        rang = next((i + 1 for i, t in enumerate(trouves) if t in attendus), None)
        if rang:
            hit1 += rang == 1
            hit5 += 1
            rr += 1 / rang
        else:
            echecs.append((q["question"], q["attendu"], trouves[:3]))
    n = len(QUESTIONS)
    return {"Hit@1": hit1 / n, "Hit@5": hit5 / n, "MRR": rr / n}, echecs


if __name__ == "__main__":
    print(f"{len(QUESTIONS)} questions\n")
    print(f"{'Mode':<10}{'Hit@1':>8}{'Hit@5':>8}{'MRR':>8}")
    tous_echecs = {}
    for mode in ("bm25", "vecteur", "hybride"):
        m, echecs = evaluer(mode)
        tous_echecs[mode] = echecs
        print(f"{mode:<10}{m['Hit@1']:>8.0%}{m['Hit@5']:>8.0%}{m['MRR']:>8.2f}")
    print("\nÉchecs du mode hybride (article attendu absent du top 5) :")
    for question, attendu, trouves in tous_echecs["hybride"]:
        print(f"  - {question}\n    attendu {attendu} | obtenu {trouves}")
