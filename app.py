"""Interface de démonstration (Streamlit).

Lancement :  streamlit run app.py

Onglets :
  1. Présentation        : architecture du système et résultats de l'évaluation
  2. Comparer            : différences entre deux versions d'un texte (rapide, sans LLM)
  3. Question au RAG     : recherche hybride, avec réponse sourcée facultative par le LLM
  4. Lancer la veille    : exécute le graphe LangGraph complet, étape par étape
  5. Notes de veille     : lecture et téléchargement des notes produites
"""
from __future__ import annotations

import html
import os
import re
import time

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import pandas as pd
import streamlit as st

import config
import llm
from agents.analyste import indices_de_fond, tri_par_regles
from agents.comparateur import comparer
from schemas import TexteJuridique

st.set_page_config(page_title="Veille réglementaire multi-agents", page_icon="⚖️", layout="wide")

NOMS = {"RGPD": "RGPD (UE 2016/679)", "AI_ACT": "AI Act (UE 2024/1689)",
        "LOI_INFORMATIQUE_LIBERTES": "Loi Informatique et Libertés (FR)"}


# --------------------------------------------------------------------------- #
# Utilitaires
# --------------------------------------------------------------------------- #
def textes_disponibles() -> dict[str, list]:
    """{code: [(version, chemin), ...]} à partir de data/raw/."""
    res: dict[str, list] = {}
    for f in sorted(config.RAW_DIR.glob("*.json")):
        juridiction, reste = f.stem.split("_", 1)
        code, version = reste.rsplit("_", 1)
        res.setdefault(code, []).append((version, f))
    return res


def diff_html(diff: str) -> str:
    """Affiche le diff mot à mot : supprimé en rouge barré, ajouté en vert."""
    t = html.escape(diff)
    t = re.sub(r"\[-(.*?)-\]", r'<del style="background:rgba(239,68,68,.18);padding:0 2px">\1</del>', t)
    t = re.sub(r"\{\+(.*?)\+\}", r'<ins style="background:rgba(34,197,94,.22);text-decoration:none;'
                                 r'padding:0 2px">\1</ins>', t)
    return f'<div style="line-height:1.7;font-size:.95rem">{t}</div>'


@st.cache_data(show_spinner="Comparaison des versions…")
def comparer_fichiers(ancien: str, nouveau: str) -> list:
    return comparer(TexteJuridique.charger(ancien), TexteJuridique.charger(nouveau))


@st.cache_data(ttl=30)
def etat_systeme() -> dict:
    try:
        from rag.indexeur import collection
        nb_chunks = collection().count()
    except Exception:
        nb_chunks = 0
    return {"ollama": llm.llm_disponible(), "piste": bool(config.PISTE_CLIENT_ID and config.PISTE_CLIENT_SECRET),
            "chunks": nb_chunks}


# --------------------------------------------------------------------------- #
# Barre latérale
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.title("⚖️ Veille réglementaire")
    st.caption("Système multi-agents · Master IA · IA agentique")
    e = etat_systeme()
    st.subheader("État du système")
    st.write(("🟢" if e["ollama"] else "🔴") + f" LLM local : `{config.OLLAMA_MODEL}`")
    st.write(("🟢" if e["piste"] else "🔴") + " Identifiants Légifrance (PISTE)")
    st.write(("🟢" if e["chunks"] else "🔴") + f" Base RAG : {e['chunks']} chunks")
    st.subheader("Textes collectés")
    for code, versions in textes_disponibles().items():
        st.write(f"**{NOMS.get(code, code)}**  \n" + ", ".join(v for v, _ in versions))
    st.divider()
    st.caption("⚠️ Outil d'aide à la veille : ne constitue pas un avis juridique.")

onglets = st.tabs(["🏛️ Présentation", "🔀 Comparer", "💬 Question au RAG", "▶️ Lancer la veille", "📄 Notes de veille"])

# --------------------------------------------------------------------------- #
# 1. Présentation
# --------------------------------------------------------------------------- #
with onglets[0]:
    st.header("Veille réglementaire et analyse d'impact multi-juridictions")
    st.write("Quatre agents spécialisés suivent l'évolution des textes européens (EUR-Lex) et français "
             "(Légifrance), détectent les modifications, en analysent l'impact grâce à un RAG, puis "
             "rédigent une note de veille sourcée.")
    col1, col2 = st.columns([3, 2])
    with col1:
        st.subheader("Graphe LangGraph")
        st.graphviz_chart("""
        digraph {
          rankdir=TB; node [shape=box, style="rounded,filled", fillcolor="#eef2ff", fontname="Helvetica"];
          debut [label="Début", shape=oval, fillcolor="#e5e7eb"]; fin [label="Fin", shape=oval, fillcolor="#e5e7eb"];
          collecte [label="Collecteur-Textes\\nEUR-Lex · Légifrance"];
          indexation [label="Indexation RAG\\nChromaDB"];
          comparaison [label="Comparateur-Versions\\ndifflib"];
          planification [label="Planification\\nrègles + priorités"];
          analyse [label="Analyste-Impact\\nRAG + LLM + vérification"];
          redaction [label="Rédacteur-Note\\nsynthèse vérifiée"];
          debut -> collecte -> indexation -> comparaison -> planification -> analyse -> redaction -> fin;
          collecte -> redaction [style=dashed, label="aucun texte"];
          comparaison -> redaction [style=dashed, label="aucune modification"];
        }""", width="stretch")
    with col2:
        st.subheader("Qui fait quoi ?")
        st.table(pd.DataFrame({
            "Tâche": ["Détecter les changements", "Repérer les mots sensibles", "Trouver les articles liés",
                      "Expliquer, résumer", "Contrôler le LLM"],
            "Outil": ["Code (difflib)", "Règles", "RAG hybride", "LLM local", "Code (vérification)"],
        }))
    st.subheader("Évaluation (détails : eval/RESULTATS.md)")
    e1, e2 = st.columns(2)
    with e1:
        st.markdown("**Recherche RAG, hybride avec filtre de juridiction**")
        st.table(pd.DataFrame({"Questions": ["UE (30)", "FR (12)"], "Hit@1": ["70 %", "67 %"],
                               "Hit@5": ["90 %", "83 %"], "MRR": ["0,77", "0,72"]}))
    with e2:
        st.markdown("**Tri forme / fond (40 modifications réelles)**")
        st.table(pd.DataFrame({"Système": ["LLM seul", "Hybride (notre système)"],
                               "Exactitude": ["35 %", "90 %"], "Rappel « fond »": ["0 %", "100 %"],
                               "Fond ratés": ["26", "0"]}))
    st.caption("Réponses sourcées : 0 référence inventée, 100 % des réponses citent une source vérifiée.")

# --------------------------------------------------------------------------- #
# 2. Comparer deux versions
# --------------------------------------------------------------------------- #
with onglets[1]:
    st.header("Comparer deux versions d'un texte")
    st.caption("Détection par algorithme (sans IA) : instantané et 100 % reproductible.")
    dispo = {c: v for c, v in textes_disponibles().items() if len(v) >= 2}
    if not dispo:
        st.info("Il faut au moins deux versions d'un même texte dans data/raw/. Lancez d'abord la veille.")
    else:
        code = st.selectbox("Texte", list(dispo), format_func=lambda c: NOMS.get(c, c))
        versions = dispo[code]
        c1, c2 = st.columns(2)
        # Par défaut : la version précédente la plus récente qui DIFFÈRE de la dernière
        # (deux collectes à des jours proches peuvent donner un texte identique).
        defaut = next((i for i in range(len(versions) - 2, -1, -1)
                       if comparer_fichiers(str(versions[i][1]), str(versions[-1][1]))), 0)
        i_avant = c1.selectbox("Ancienne version", range(len(versions)), index=defaut,
                               format_func=lambda i: versions[i][0])
        i_apres = c2.selectbox("Nouvelle version", range(len(versions)), index=len(versions) - 1,
                               format_func=lambda i: versions[i][0])
        if i_avant == i_apres:
            st.warning("Choisissez deux versions différentes.")
        else:
            chs = comparer_fichiers(str(versions[i_avant][1]), str(versions[i_apres][1]))
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Modifications", len(chs))
            m2.metric("Articles modifiés", sum(c.type == "modifié" for c in chs))
            m3.metric("Articles ajoutés", sum(c.type == "ajouté" for c in chs))
            m4.metric("Articles supprimés", sum(c.type == "supprimé" for c in chs))
            types = st.multiselect("Afficher", ["modifié", "ajouté", "supprimé"], default=["modifié", "ajouté", "supprimé"])
            for c in [c for c in chs if c.type in types]:
                raisons = indices_de_fond(c)
                tri = "forme (règle)" if tri_par_regles(c) else ("fond probable" if raisons else "à analyser par le LLM")
                with st.expander(f"Article {c.article} · {c.type} · similarité {c.similarite:.0%} · {tri}"):
                    if raisons:
                        st.caption("Indices de fond : " + " ; ".join(raisons))
                    st.markdown(diff_html(c.diff), unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# 3. Question au RAG
# --------------------------------------------------------------------------- #
with onglets[2]:
    st.header("Interroger la base juridique")
    question = st.text_input("Votre question", "Quelles pratiques d'intelligence artificielle sont interdites ?")
    c1, c2, c3 = st.columns(3)
    portee = c1.selectbox("Rechercher dans", ["Tous les textes", "UE", "FR"] + list(NOMS),
                          format_func=lambda x: NOMS.get(x, x))
    mode = c2.radio("Méthode", ["hybride", "vecteur", "bm25"], horizontal=True)
    k = c3.slider("Nombre d'articles", 3, 10, 5)
    avec_llm = st.checkbox("Rédiger une réponse sourcée avec le LLM (≈ 1 minute)", value=False,
                           disabled=not etat_systeme()["ollama"])
    filtres = None if portee == "Tous les textes" else (
        {"juridiction": portee} if portee in ("UE", "FR") else {"code": portee})

    if st.button("Rechercher", type="primary") and question.strip():
        from rag.recherche import rechercher
        if avec_llm:
            from rag.reponse import repondre
            with st.spinner("Recherche puis rédaction par le LLM local…"):
                debut = time.time()
                res = repondre(question, k=k, filtres=filtres)
            st.subheader("Réponse")
            st.markdown(res["reponse"])
            for w in res["avertissements"]:
                st.warning(w)
            st.caption(f"Générée en {time.time() - debut:.0f} s. Les références en gras ont été vérifiées par le code.")
            passages = res["passages"]
        else:
            passages = rechercher(question, k=k, filtres=filtres, mode=mode)
        st.subheader("Articles retrouvés")
        for p in passages:
            with st.expander(f"{p.citation()}  {p.titre[:90]}  (score {p.score:.4f})"):
                st.write(p.texte)
                st.caption(f"Version : {p.version} · [Source officielle]({p.source})")

# --------------------------------------------------------------------------- #
# 4. Lancer la veille
# --------------------------------------------------------------------------- #
with onglets[3]:
    st.header("Lancer la veille complète")
    st.dataframe(pd.DataFrame([{"Source": c["source"], "Texte": NOMS.get(c["code"], c["code"]),
                                "Ancienne": c["ancienne"], "Nouvelle": c["nouvelle"]}
                               for c in config.SURVEILLANCE]), hide_index=True, width="stretch")
    max_an = st.slider("Modifications analysées par le LLM (0 = démo rapide sans LLM)", 0, 10, 2,
                       help="Environ 2 à 3 minutes par analyse sur un PC sans carte graphique.")
    if st.button("▶️ Lancer", type="primary"):
        from graph import construire_graphe
        config.MAX_ANALYSES = max_an
        etapes = {"collecte": "Collecteur-Textes", "indexation": "Indexation RAG",
                  "comparaison": "Comparateur-Versions", "planification": "Planification",
                  "analyse": "Analyste-Impact", "redaction": "Rédacteur-Note"}
        final, debut = {}, time.time()
        with st.status("Exécution du graphe…", expanded=True) as statut:
            for maj in construire_graphe().stream({"erreurs": [], "journal": []}, stream_mode="updates"):
                for noeud, etat in maj.items():
                    final = etat
                    st.write(f"✅ **{etapes.get(noeud, noeud)}** : {etat['journal'][-1]}")
            statut.update(label=f"Terminé en {time.time() - debut:.0f} s", state="complete")
        for err in final.get("erreurs", []):
            st.warning(err)
        if final.get("note"):
            st.success(f"Note enregistrée : {final['chemin_note']}")
            st.markdown(final["note"], unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# 5. Notes de veille
# --------------------------------------------------------------------------- #
with onglets[4]:
    st.header("Notes de veille")
    notes = sorted((config.DATA_DIR / "notes").glob("*.md"), reverse=True)
    if not notes:
        st.info("Aucune note pour l'instant : lancez la veille.")
    else:
        choix = st.selectbox("Note", notes, format_func=lambda p: p.stem.replace("note_veille_", "Note du "))
        contenu = choix.read_text(encoding="utf-8")
        st.download_button("⬇️ Télécharger (Markdown)", contenu, file_name=choix.name, mime="text/markdown")
        st.markdown(contenu, unsafe_allow_html=True)
