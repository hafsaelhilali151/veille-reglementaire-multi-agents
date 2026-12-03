"""RAG, partie 3 : répondre à une question en citant les articles retrouvés.

Même principe que l'Analyste : le LLM ne cite que des NUMÉROS de sources [1], [2]…
que le code remplace par les vraies références. Un numéro inexistant est signalé.
"""
from __future__ import annotations

import re

import llm
from rag.recherche import Passage, rechercher

SYSTEME = ("Tu es un assistant juridique. Tu réponds en français, uniquement à partir des "
           "sources fournies, en citant chaque affirmation avec son numéro de source entre crochets.")


def repondre(question: str, k: int = 5, filtres: dict | None = None) -> dict:
    passages: list[Passage] = rechercher(question, k=k, filtres=filtres)
    if not passages:
        return {"reponse": "Aucun article pertinent trouvé.", "passages": [], "avertissements": []}

    sources = "\n\n".join(f"[{i}] {p.citation()}\n{p.texte[:900]}" for i, p in enumerate(passages, 1))
    prompt = (f"SOURCES :\n{sources}\n\nQUESTION : {question}\n\n"
              "Réponds en 3 à 5 phrases. Après chaque information, indique sa source, par exemple [1]. "
              "Si les sources ne permettent pas de répondre, dis-le clairement.")
    texte = llm.generer(prompt, SYSTEME)

    # Vérification des citations : remplace [n] par la référence réelle.
    avertissements = []

    def remplacer(m: re.Match) -> str:
        n = int(m.group(1))
        if 1 <= n <= len(passages):
            return f"**{passages[n - 1].citation()}**"
        avertissements.append(f"Le LLM a cité une source [{n}] qui n'existe pas : citation retirée.")
        return ""

    texte = re.sub(r"\[(\d+)\]", remplacer, texte)
    if not re.search(r"\*\*\[", texte):
        avertissements.append("La réponse ne cite aucune source : à vérifier avec prudence.")
    return {"reponse": texte.strip(), "passages": passages, "avertissements": avertissements}
