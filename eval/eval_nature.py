"""Évaluation du tri forme / fond : règles seules vs LLM seul vs hybride (notre système).

Vérité terrain : eval/annotations_nature.json (40 modifications annotées à la main,
dont certaines marquées « ambigu »).

Systèmes comparés :
  - Règles seules : « fond » si indices_de_fond() trouve un indice, sinon « forme ».
  - LLM seul      : le LLM reçoit le diff et répond forme/fond (sans règle).
  - Hybride       : notre Analyste. Tri par règles (trivial → forme ; indice → fond),
                    sinon décision du LLM.

Métriques : exactitude, et précision / rappel / F1 pour la classe « fond »
(la plus importante : rater un changement de fond est l'erreur la plus coûteuse).
Les réponses du LLM sont mises en cache (eval/cache_llm_nature.json).

Usage : python -m eval.eval_nature
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import config
import llm
from agents.analyste import indices_de_fond, tri_par_regles
from agents.comparateur import comparer
from schemas import TexteJuridique

DOSSIER = Path(__file__).parent
CACHE = DOSSIER / "cache_llm_nature.json"
PAIRES = [("UE_RGPD_origine.json", "UE_RGPD_2016-05-04.json"),
          ("FR_LOI_INFORMATIQUE_LIBERTES_2024-01-01.json", "FR_LOI_INFORMATIQUE_LIBERTES_2026-12-03.json")]


def changements() -> dict:
    res = {}
    for a, b in PAIRES:
        for c in comparer(TexteJuridique.charger(config.RAW_DIR / a), TexteJuridique.charger(config.RAW_DIR / b)):
            res[(c.code, c.article)] = c
    return res


def nature_llm(c, cache: dict) -> str:
    cle = f"{c.code}|{c.article}"
    if cle not in cache:
        prompt = (f"Modification de {c.code}, article {c.article} ({c.type}).\n"
                  f"Différences mot à mot ([-supprimé-] {{+ajouté+}}) :\n{c.diff[:1500]}\n\n"
                  "Est-ce un changement de FORME (orthographe, ponctuation, note de bas de page, "
                  "renumérotation de renvois, terminologie sans changement de sens) ou de FOND "
                  "(modifie un droit, une obligation, un pouvoir, une procédure, un champ "
                  'd\'application ou un montant) ? Réponds en JSON : {"nature": "forme" ou "fond"}')
        rep = llm.generer(prompt, "Tu es juriste. Tu réponds uniquement en JSON.", format_json=True)
        cache[cle] = rep.get("nature") if rep.get("nature") in ("forme", "fond") else "fond"
        CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return cache[cle]


def metriques(vrai: list[str], predit: list[str]) -> dict:
    vp = sum(v == p == "fond" for v, p in zip(vrai, predit))
    fp = sum(v == "forme" and p == "fond" for v, p in zip(vrai, predit))
    fn = sum(v == "fond" and p == "forme" for v, p in zip(vrai, predit))
    precision = vp / (vp + fp) if vp + fp else 0.0
    rappel = vp / (vp + fn) if vp + fn else 0.0
    return {"n": len(vrai), "exactitude": sum(v == p for v, p in zip(vrai, predit)) / len(vrai),
            "precision_fond": precision, "rappel_fond": rappel,
            "f1_fond": 2 * precision * rappel / (precision + rappel) if precision + rappel else 0.0,
            "fond_rates": fn, "faux_fond": fp}


if __name__ == "__main__":
    gold = json.loads((DOSSIER / "annotations_nature.json").read_text(encoding="utf-8"))["annotations"]
    chs = changements()
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}

    lignes, debut = [], time.time()
    for g in gold:
        c = chs[(g["code"], g["article"])]
        regles = "fond" if indices_de_fond(c) else "forme"
        seul = nature_llm(c, cache)
        hybride = "forme" if tri_par_regles(c) else ("fond" if indices_de_fond(c) else seul)
        lignes.append({**g, "regles": regles, "llm_seul": seul, "hybride": hybride})
        print(f"{g['code'][:4]:<5}{g['article']:<7} vrai={g['nature']:<6} règles={regles:<6} "
              f"LLM={seul:<6} hybride={hybride:<6} {'(ambigu)' if g['certitude'] == 'ambigu' else ''}")
    print(f"\nDurée : {time.time() - debut:.0f} s\n")

    resultats = {}
    for sous_ensemble, filtre in (("tous", lambda l: True), ("sûrs", lambda l: l["certitude"] == "sûr")):
        ls = [l for l in lignes if filtre(l)]
        for systeme in ("regles", "llm_seul", "hybride"):
            resultats[f"{sous_ensemble}|{systeme}"] = metriques([l["nature"] for l in ls], [l[systeme] for l in ls])

    print(f"{'Cas':<7}{'Système':<10}{'n':>4}{'Exact.':>8}{'Préc.':>8}{'Rappel':>8}{'F1':>7}{'Fond ratés':>12}{'Faux fond':>11}")
    for cle, m in resultats.items():
        cas, sys_ = cle.split("|")
        print(f"{cas:<7}{sys_:<10}{m['n']:>4}{m['exactitude']:>8.0%}{m['precision_fond']:>8.0%}"
              f"{m['rappel_fond']:>8.0%}{m['f1_fond']:>7.2f}{m['fond_rates']:>12}{m['faux_fond']:>11}")
    (DOSSIER / "resultats_nature.json").write_text(
        json.dumps({"detail": lignes, "metriques": resultats}, ensure_ascii=False, indent=1), encoding="utf-8")
