"""Agent 2 : Comparateur-Versions.

Rôle : comparer deux versions d'un même texte, article par article, et dire
ce qui a été ajouté, supprimé ou modifié.

Choix de conception (à expliquer en soutenance) :
  1. La DÉTECTION est déterministe (difflib) : elle est fiable, rapide et
     n'hallucine jamais. On ne demande pas au LLM de « trouver » les changements.
  2. Le LLM sert seulement à RÉSUMER un changement déjà détecté, en une phrase.
  3. On normalise les espaces et la ponctuation avant de comparer, pour ne
     pas signaler de faux changements dus à la mise en page.
"""
from __future__ import annotations

import difflib
import re
import sys

import llm
from schemas import Changement, TexteJuridique

SYSTEME = (
    "Tu es juriste spécialisé en veille réglementaire. Tu résumes des "
    "modifications de textes de loi en français, de façon factuelle, sans rien inventer."
)


def _normaliser(texte: str) -> str:
    texte = re.sub(r"[▼►]\s?[A-Z]\d*|◄", " ", texte)   # marqueurs de consolidation
    texte = texte.replace("\xa0", " ").replace("’", "'")
    texte = re.sub(r"\s+([:;!?»)])", r"\1", texte)   # « être : » == « être: »
    texte = re.sub(r"([«(])\s+", r"\1", texte)
    return re.sub(r"\s+", " ", texte).strip()


def diff_mots(avant: str, apres: str) -> str:
    """Diff mot à mot lisible : [-mots supprimés-] {+mots ajoutés+}."""
    a, b = _normaliser(avant).split(), _normaliser(apres).split()
    morceaux = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            mots = a[i1:i2]
            # On n'affiche que le contexte proche des changements.
            morceaux.append(" ".join(mots) if len(mots) <= 12 else " ".join(mots[:5] + ["…"] + mots[-5:]))
        if op in ("delete", "replace"):
            morceaux.append("[-" + " ".join(a[i1:i2]) + "-]")
        if op in ("insert", "replace"):
            morceaux.append("{+" + " ".join(b[j1:j2]) + "+}")
    return " ".join(morceaux)


def comparer(ancien: TexteJuridique, nouveau: TexteJuridique) -> list[Changement]:
    """Détecte les changements entre deux versions (sans LLM)."""
    avant = {a.numero: a for a in ancien.articles}
    apres = {a.numero: a for a in nouveau.articles}
    changements = []

    def nouveau_changement(num, type_, ta, tb, sim):
        return Changement(nouveau.juridiction, nouveau.code, num, type_,
                          ancien.date_version, nouveau.date_version, round(sim, 4),
                          ta, tb, diff_mots(ta, tb))

    # Ordre des articles de la nouvelle version, puis ceux qui ont disparu.
    for num in list(apres) + [n for n in avant if n not in apres]:
        a, b = avant.get(num), apres.get(num)
        if a and not b:
            changements.append(nouveau_changement(num, "supprimé", a.contenu, "", 0.0))
        elif b and not a:
            changements.append(nouveau_changement(num, "ajouté", "", b.contenu, 0.0))
        else:
            ta, tb = _normaliser(a.titre + " " + a.contenu), _normaliser(b.titre + " " + b.contenu)
            if ta != tb:
                sim = difflib.SequenceMatcher(None, ta, tb, autojunk=False).ratio()
                changements.append(nouveau_changement(num, "modifié", a.contenu, b.contenu, sim))
    return changements


def resumer(ch: Changement) -> str:
    """Demande au LLM un résumé du changement en une phrase."""
    prompt = (
        f"Texte : {ch.code} ({ch.juridiction}), article {ch.article}.\n"
        f"Type de changement : {ch.type} (version {ch.version_avant} -> {ch.version_apres}).\n"
        f"Différences mot à mot ([-supprimé-] {{+ajouté+}}) :\n{ch.diff[:2500]}\n\n"
        "Résume ce changement en UNE phrase. Indique s'il s'agit d'une simple "
        "correction de forme (orthographe, traduction, renvoi) ou d'un changement "
        "de fond (nouvelle obligation, nouveau droit, nouvelle sanction, délai…)."
    )
    return llm.generer(prompt, SYSTEME)


def agent_comparateur(etat: dict) -> dict:
    """Nœud du graphe : etat["paires"] = [(ancienne_version, nouvelle_version), ...]."""
    utiliser_llm = llm.llm_disponible()
    tous, erreurs = [], list(etat.get("erreurs", []))
    if not utiliser_llm:
        erreurs.append("LLM indisponible : changements détectés mais non résumés.")
    for ancien, nouveau in etat.get("paires", []):
        for ch in comparer(ancien, nouveau):
            if utiliser_llm:
                try:
                    ch.resume = resumer(ch)
                except Exception as e:
                    erreurs.append(f"Résumé {ch.code} art. {ch.article} : {e}")
            tous.append(ch)
    return {**etat, "changements": tous, "erreurs": erreurs}


if __name__ == "__main__":
    # Démo : RGPD version d'origine (JO 2016) vs version consolidée sur EUR-Lex.
    # Usage avancé : python -m agents.comparateur ancien.json nouveau.json
    from agents.collecteur import collecter_eurlex

    if len(sys.argv) == 3:
        paire = (TexteJuridique.charger(sys.argv[1]), TexteJuridique.charger(sys.argv[2]))
    else:
        print("Téléchargement des deux versions du RGPD…")
        paire = (collecter_eurlex("RGPD", "32016R0679"),
                 collecter_eurlex("RGPD", "02016R0679-20160504"))

    resultat = agent_comparateur({"paires": [paire]})
    chs = resultat["changements"]
    print(f"\n{len(chs)} changement(s) détecté(s)\n")
    for ch in chs:
        print(f"■ Art. {ch.article} — {ch.type} (similarité {ch.similarite:.1%})")
        print(f"  {ch.diff[:300]}")
        if ch.resume:
            print(f"  → {ch.resume}")
        print()
    for e in resultat["erreurs"]:
        print("⚠", e)
