"""Évaluation des réponses sourcées du RAG (rag/reponse.py).

Sur un échantillon de questions des deux jeux (UE et FR), on mesure :
  - taux de réponses qui citent au moins une source valide ;
  - nombre de numéros de source INVENTÉS par le LLM (interceptés par le code) ;
  - taux de réponses qui citent l'article attendu (bonne attribution) ;
  - temps de réponse moyen.

Usage : python -m eval.eval_citations [nombre_de_questions_par_jeu]
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

from rag.reponse import repondre

DOSSIER = Path(__file__).parent


def main(n_par_jeu: int = 4) -> None:
    jeux = {"UE": json.loads((DOSSIER / "questions_recherche.json").read_text(encoding="utf-8")),
            "FR": json.loads((DOSSIER / "questions_recherche_fr.json").read_text(encoding="utf-8"))}
    lignes = []
    for jeu, questions in jeux.items():
        # Échantillon réparti sur tout le jeu (et non les n premières questions).
        pas = max(len(questions) // n_par_jeu, 1)
        for q in questions[::pas][:n_par_jeu]:
            debut = time.time()
            res = repondre(q["question"], k=5, filtres={"juridiction": jeu})
            duree = time.time() - debut
            citees = set(re.findall(r"\*\*\[([A-Z_]+), art\. ([\w-]+)\]\*\*", res["reponse"]))
            inventees = sum("n'existe pas" in w for w in res["avertissements"])
            attendus = {tuple(a) for a in q["attendu"]}
            lignes.append({"jeu": jeu, "question": q["question"], "reponse": res["reponse"],
                           "citations": sorted(citees), "sources_inventees": inventees,
                           "cite_une_source": bool(citees), "cite_l_attendu": bool(citees & attendus),
                           "attendu_dans_contexte": any((p.code, p.article) in attendus for p in res["passages"]),
                           "duree_s": round(duree)})
            l = lignes[-1]
            print(f"[{jeu}] {q['question'][:60]:<60} cite={len(citees)} inventées={inventees} "
                  f"attendu={'oui' if l['cite_l_attendu'] else 'non'} ({l['duree_s']} s)")

    n = len(lignes)
    resume = {
        "n": n,
        "taux_cite_une_source": sum(l["cite_une_source"] for l in lignes) / n,
        "sources_inventees_total": sum(l["sources_inventees"] for l in lignes),
        "taux_cite_l_attendu": sum(l["cite_l_attendu"] for l in lignes) / n,
        "taux_attendu_dans_contexte": sum(l["attendu_dans_contexte"] for l in lignes) / n,
        "duree_moyenne_s": sum(l["duree_s"] for l in lignes) / n,
    }
    print("\n" + json.dumps(resume, ensure_ascii=False, indent=1))
    (DOSSIER / "resultats_citations.json").write_text(
        json.dumps({"resume": resume, "detail": lignes}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
