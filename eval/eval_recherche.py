"""Évaluation de la recherche du RAG : BM25 seul vs vecteur seul vs hybride.

Deux jeux de questions en langage courant, avec le ou les articles attendus,
rédigés à la main à partir des textes officiels :
  - questions_recherche.json    : 30 questions sur le droit de l'UE (RGPD, AI Act)
  - questions_recherche_fr.json : 12 questions sur la loi Informatique et Libertés

Chaque jeu est évalué SANS filtre (toute la base) puis AVEC le filtre de sa
juridiction, pour mesurer l'effet de la taille du corpus.

Métriques classiques de recherche d'information :
  - Hit@1 : l'article attendu est-il en 1re position ?
  - Hit@5 : est-il dans les 5 premiers ? (c'est ce que le LLM verra)
  - MRR   : Mean Reciprocal Rank = moyenne de 1/rang du 1er bon résultat.

Usage : python -m eval.eval_recherche
"""
import json
from pathlib import Path

from rag.recherche import rechercher

DOSSIER = Path(__file__).parent
JEUX = {
    "UE": json.loads((DOSSIER / "questions_recherche.json").read_text(encoding="utf-8")),
    "FR": json.loads((DOSSIER / "questions_recherche_fr.json").read_text(encoding="utf-8")),
}
QUESTIONS = JEUX["UE"]   # compatibilité avec la version précédente


def evaluer(mode: str, k: int = 5, questions=None, filtres=None) -> tuple[dict, list]:
    questions = questions or QUESTIONS
    hit1 = hit5 = rr = 0.0
    echecs = []
    for q in questions:
        attendus = {tuple(a) for a in q["attendu"]}
        trouves = [(p.code, p.article) for p in rechercher(q["question"], k=k, mode=mode, filtres=filtres)]
        rang = next((i + 1 for i, t in enumerate(trouves) if t in attendus), None)
        if rang:
            hit1 += rang == 1
            hit5 += 1
            rr += 1 / rang
        else:
            echecs.append((q["question"], q["attendu"], trouves[:3]))
    n = len(questions)
    return {"Hit@1": hit1 / n, "Hit@5": hit5 / n, "MRR": rr / n}, echecs


def tableau() -> list[dict]:
    lignes = []
    for jeu, questions in JEUX.items():
        for filtre in (None, {"juridiction": jeu}):
            for mode in ("bm25", "vecteur", "hybride"):
                m, echecs = evaluer(mode, questions=questions, filtres=filtre)
                lignes.append({"jeu": jeu, "n": len(questions), "filtre": "oui" if filtre else "non",
                               "mode": mode, **m, "echecs": echecs})
    return lignes


if __name__ == "__main__":
    lignes = tableau()
    print(f"{'Jeu':<5}{'Filtre':<8}{'Mode':<10}{'Hit@1':>8}{'Hit@5':>8}{'MRR':>8}")
    for l in lignes:
        print(f"{l['jeu']:<5}{l['filtre']:<8}{l['mode']:<10}{l['Hit@1']:>8.0%}{l['Hit@5']:>8.0%}{l['MRR']:>8.2f}")
    print("\nÉchecs du mode hybride sans filtre :")
    for l in lignes:
        if l["mode"] == "hybride" and l["filtre"] == "non":
            for question, attendu, trouves in l["echecs"]:
                print(f"  [{l['jeu']}] {question}\n       attendu {attendu} | obtenu {trouves}")
    (DOSSIER / "resultats_recherche.json").write_text(
        json.dumps(lignes, ensure_ascii=False, indent=1), encoding="utf-8")
