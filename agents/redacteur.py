"""Agent 4 : Rédacteur-Note.

Rôle : transformer les analyses en une NOTE DE VEILLE lisible par un juriste ou
un responsable conformité (Markdown, donc lisible sur GitHub et convertible en PDF).

Choix de conception :
  - La STRUCTURE de la note est fixe (gabarit) : elle est toujours complète,
    même si le LLM échoue.
  - Le LLM ne rédige que la SYNTHÈSE (3 à 4 phrases), à partir des analyses.
  - Garde-fou anti-hallucination : si la synthèse cite un article qui ne figure
    pas dans les analyses, elle est rejetée et remplacée par une synthèse
    construite automatiquement.
"""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import config
import llm
from schemas import Analyse, Changement

ORDRE_IMPACT = {"élevé": 0, "moyen": 1, "faible": 2}
NOTES_DIR = config.DATA_DIR / "notes"


# --------------------------------------------------------------------------- #
# Synthèse
# --------------------------------------------------------------------------- #
def synthese_automatique(analyses: list[Analyse]) -> str:
    fond = [a for a in analyses if a.nature == "fond"]
    if not analyses:
        return "Aucune modification n'a été détectée sur les textes surveillés pendant cette période."
    eleves = [a for a in fond if a.niveau_impact == "élevé"]
    phrase = (f"{len(analyses)} modification(s) analysée(s), dont {len(fond)} de fond "
              f"et {len(analyses) - len(fond)} de forme.")
    if eleves:
        phrase += " Impact élevé : " + ", ".join(f"{a.code} art. {a.article}" for a in eleves) + "."
    return phrase


def synthese_llm(analyses: list[Analyse]) -> tuple[str, str]:
    """Renvoie (synthèse, méthode). Méthode = "llm" ou "automatique"."""
    fond = sorted((a for a in analyses if a.nature == "fond"), key=lambda a: ORDRE_IMPACT[a.niveau_impact])
    if not fond or not llm.llm_disponible():
        return synthese_automatique(analyses), "automatique"

    faits = "\n".join(f"- {a.code} article {a.article} (impact {a.niveau_impact}) : {a.resume}" for a in fond[:10])
    prompt = (f"Voici les modifications de fond détectées par la veille réglementaire :\n{faits}\n\n"
              "Rédige une synthèse de 3 à 4 phrases pour un responsable conformité : "
              "les points les plus importants d'abord, ce qu'il doit vérifier. "
              "Ne cite AUCUN article absent de la liste. Pas de titre, pas de liste à puces.")
    try:
        texte = llm.generer(prompt, "Tu es juriste en conformité. Tu écris en français, de façon sobre et factuelle.")
    except Exception:
        return synthese_automatique(analyses), "automatique"

    # Vérification : tout numéro d'article cité doit exister dans les analyses.
    cites = set(re.findall(r"\bart(?:icle)?s?\.?\s*(\d+)", texte, flags=re.IGNORECASE))
    connus = {a.article for a in analyses}
    if cites - connus:
        return (synthese_automatique(analyses) +
                f" *(Synthèse IA rejetée : elle citait des articles non analysés : {', '.join(sorted(cites - connus))}.)*",
                "automatique")
    return texte.strip(), "llm"


# --------------------------------------------------------------------------- #
# Gabarit Markdown
# --------------------------------------------------------------------------- #
def _cellule(texte: str) -> str:
    return texte.replace("|", "\\|").replace("\n", " ")


def rediger(analyses: list[Analyse], changements: list[Changement], paires: list,
            erreurs: list[str], non_analyses: list[Changement] | None = None) -> str:
    non_analyses = non_analyses or []
    synthese, methode = synthese_llm(analyses)
    fond = sorted((a for a in analyses if a.nature == "fond"), key=lambda a: ORDRE_IMPACT[a.niveau_impact])
    forme = [a for a in analyses if a.nature == "forme"]
    diffs = {(c.code, c.article): c for c in changements}

    l = [
        "# Note de veille réglementaire",
        "",
        f"*Générée le {date.today():%d/%m/%Y}. Thème : protection des données et intelligence artificielle.*",
        "",
        "> ⚠️ **Note produite automatiquement par un système multi-agents d'IA.** "
        "Elle aide la veille mais ne constitue pas un avis juridique : à valider par un juriste.",
        "",
        "## 1. Synthèse",
        "",
        synthese + ("" if methode == "llm" else ""),
        "",
        f"*Synthèse rédigée par : {'le LLM (vérifiée)' if methode == 'llm' else 'gabarit automatique'}.*",
        "",
        "| Indicateur | Valeur |",
        "|---|---|",
        f"| Textes comparés | {len(paires)} |",
        f"| Modifications détectées | {len(changements)} |",
        f"| Modifications de fond | {len(fond)} |",
        f"| Corrections de forme | {len(forme)} |",
        f"| Impact élevé | {sum(a.niveau_impact == 'élevé' for a in fond)} |",
        f"| Non analysées (limite de temps) | {len(non_analyses)} |",
        "",
        "## 2. Textes surveillés",
        "",
        "| Juridiction | Texte | Ancienne version | Nouvelle version | Modifications |",
        "|---|---|---|---|---|",
    ]
    for ancien, nouveau in paires:
        n = sum(c.code == nouveau.code for c in changements)
        l.append(f"| {nouveau.juridiction} | [{_cellule(nouveau.titre[:80])}]({nouveau.source_url}) | "
                 f"{ancien.date_version} | {nouveau.date_version} | {n} |")

    l += ["", "## 3. Modifications de fond", ""]
    if not fond:
        l.append("*Aucune modification de fond.*")
    for a in fond:
        l += [f"### {a.code}, article {a.article} ({a.type}) : impact **{a.niveau_impact}**", "",
              f"**Résumé.** {a.resume}", ""]
        if a.acteurs:
            l += [f"**Acteurs concernés.** {', '.join(a.acteurs)}", ""]
        if a.obligations:
            l += ["**Ce qui change pour eux :**"] + [f"- {o}" for o in a.obligations] + [""]
        if a.liens:
            l += ["**Liens avec d'autres textes :**"] + \
                 [f"- {x['citation']} : {x.get('explication', '')}" for x in a.liens] + [""]
        ch = diffs.get((a.code, a.article))
        if ch:
            l += ["<details><summary>Voir les différences mot à mot</summary>", "",
                  f"`[-supprimé-]` `{{+ajouté+}}` (similarité {ch.similarite:.1%})", "",
                  "> " + ch.diff[:1500].replace("\n", " "), "", "</details>", ""]
        if a.avertissements:
            l += ["*Contrôles automatiques :* " + " ; ".join(a.avertissements), ""]

    l += ["## 4. Corrections de forme", ""]
    if forme:
        l += ["| Texte | Article | Correction | Méthode |", "|---|---|---|---|"]
        l += [f"| {a.code} | {a.article} | {_cellule(a.resume)} | {a.methode} |" for a in forme]
    else:
        l.append("*Aucune.*")

    if non_analyses:
        l += ["", "## 5. Modifications détectées mais non analysées", "",
              "Limite du nombre d'analyses par exécution (temps de calcul du LLM local) :", ""]
        l += [f"- {c.code}, article {c.article} ({c.type}, similarité {c.similarite:.0%})" for c in non_analyses]

    l += ["", "## 6. Incidents et avertissements", ""]
    l += [f"- {e}" for e in erreurs] if erreurs else ["*Aucun incident.*"]

    l += ["", "## 7. Méthode", "",
          "1. **Collecteur-Textes** : textes officiels EUR-Lex et Légifrance (API PISTE), découpés par article.",
          "2. **Comparateur-Versions** : différences détectées par algorithme (difflib), sans IA.",
          "3. **Analyste-Impact** : tri par règles, recherche des articles liés (RAG hybride), "
          "analyse par LLM local, vérification automatique des réponses.",
          "4. **Rédacteur-Note** : gabarit fixe, synthèse rédigée par le LLM et contrôlée.",
          ""]
    return "\n".join(l)


def sauvegarder_note(note: str) -> Path:
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    chemin = NOTES_DIR / f"note_veille_{date.today().isoformat()}.md"
    chemin.write_text(note, encoding="utf-8")
    return chemin


def agent_redacteur(etat: dict) -> dict:
    note = rediger(etat.get("analyses", []), etat.get("changements", []), etat.get("paires", []),
                   etat.get("erreurs", []), etat.get("non_analyses", []))
    return {**etat, "note": note, "chemin_note": str(sauvegarder_note(note))}
