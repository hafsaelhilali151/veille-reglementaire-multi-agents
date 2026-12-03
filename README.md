# Veille réglementaire multi-juridictions (IA agentique)

Système multi-agents qui collecte des textes juridiques (UE + France), détecte
leurs évolutions, analyse leur impact par RAG et rédige une note de veille.

**Périmètre :** protection des données et IA. RGPD + AI Act (EUR-Lex) ;
loi Informatique et Libertés (Légifrance).

## Lancer la veille complète
```
python graph.py
```
Résultat : une note Markdown dans `data/notes/`. Exemple : [note du 02/12/2026](data/notes/note_veille_2026-12-02.md).

## Interface de démonstration
```
streamlit run app.py
```
Cinq onglets : **Présentation** (graphe et évaluation), **Comparer** (diff coloré entre deux versions,
sans IA), **Question au RAG** (recherche hybride, réponse sourcée facultative par le LLM),
**Lancer la veille** (exécution du graphe étape par étape) et **Notes de veille**.

## Architecture (graphe LangGraph)
```mermaid
flowchart TD
    D([Début]) --> C[Collecteur-Textes<br/>EUR-Lex + Légifrance]
    C -->|textes collectés| I[Indexation RAG<br/>ChromaDB]
    C -.->|aucun texte| R
    I --> K[Comparateur-Versions<br/>difflib]
    K -->|modifications| P[Planification<br/>règles + priorités]
    K -.->|aucune modification| R
    P --> A[Analyste-Impact<br/>RAG + LLM + vérification]
    A --> R[Rédacteur-Note<br/>gabarit + synthèse vérifiée]
    R --> F([Fin])
```
Un état partagé circule entre les nœuds. Les flèches en pointillé sont des arêtes conditionnelles.
La planification envoie au LLM seulement les `MAX_ANALYSES` modifications prioritaires
(indices de fond d'abord, puis articles modifiés, ajoutés, supprimés).

## Installation
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # puis renseigner les identifiants PISTE
```

## Identifiants Légifrance (gratuits)
1. Créer un compte sur https://piste.gouv.fr
2. Créer une application, puis l'abonner à l'API « Légifrance » (CGU à accepter).
3. Copier le *client_id* et le *client_secret* dans `.env`.

## Étape 1 : Agent Collecteur-Textes
```
python -m agents.collecteur
```
Les textes sont enregistrés dans `data/raw/` (un JSON par version, découpé par article).

| Source | Méthode | Statut |
|---|---|---|
| EUR-Lex | page HTML par CELEX (original ou consolidé `0AAAAR####-AAAAMMJJ`) | testé |
| Légifrance | API PISTE `/consult/legiPart` (version à une date donnée) | à tester avec vos identifiants |
| Fichier `.txt` | `collecter_fichier(...)`, repérage des lignes « Article N » | testé |

## LLM local : Ollama
1. Installer Ollama : https://ollama.com/download (Windows).
2. Télécharger le modèle (environ 2 Go, adapté à 8 Go de RAM) : `ollama pull qwen2.5:3b`
3. Le serveur tourne en arrière-plan sur http://localhost:11434. Le modèle se change dans `.env` (`OLLAMA_MODEL`).

## Étape 2 : Agent Comparateur-Versions
```
python -m agents.comparateur                      # démo : RGPD 2016 vs version consolidée
python -m agents.comparateur ancien.json nouveau.json
```
La détection est déterministe (difflib, article par article). Le LLM résume chaque changement
et dit s'il porte sur la forme ou sur le fond. Sans Ollama, les changements sont quand même détectés.

## Étape 3 : RAG (recherche hybride)
```
python -m rag.indexeur                       # indexe data/raw/ dans ChromaDB (data/chroma/)
python -m rag.recherche "ma question"        # teste une recherche
python -m eval.eval_recherche                # évaluation sur 30 questions
```
Embeddings `intfloat/multilingual-e5-small`, et fusion RRF de la recherche vectorielle et de BM25 (poids 0,5).

| Mode | Hit@1 | Hit@5 | MRR |
|---|---|---|---|
| BM25 seul | 43 % | 70 % | 0,56 |
| Vecteur seul | 63 % | 90 % | 0,75 |
| Hybride (BM25 poids 1) | 63 % | 87 % | 0,71 |
| **Hybride (BM25 poids 0,5)** | **67 %** | **90 %** | **0,74** |

Attention : le poids a été réglé sur ces mêmes 30 questions. Les écarts de 3 points correspondent à une seule question.

## Étape 4 : Agent Analyste-Impact
```
python -m agents.analyste            # analyse les 15 changements du RGPD (~10 min sur CPU)
python -m agents.analyste 65 70      # seulement certains articles
```
1. **Tri par règles** : les changements minuscules sont classés « forme » sans LLM (6 sur 15).
   Un connecteur (et/ou, ne… pas), un verbe d'obligation ou un chiffre modifié impose « fond ».
2. **RAG** : recherche des articles liés dans les *autres* textes.
3. **LLM** : sortie JSON (nature, impact, acteurs, obligations, liens vers les sources numérotées).
4. **Vérification** : valeurs autorisées, numéros de sources valides, nouvel essai si besoin.
   Le LLM ne donne qu'un numéro de source, et le code le remplace par la vraie citation : aucune référence inventée n'est possible.

## Avancement
- [x] Collecteur-Textes
- [x] Comparateur-Versions
- [x] RAG (ChromaDB + embeddings multilingues + BM25)
- [x] Analyste-Impact
- [x] Rédacteur-Note (gabarit Markdown + synthèse LLM vérifiée)
- [x] Orchestration LangGraph (graph.py)
- [x] Interface Streamlit (app.py)
- [x] Évaluation (voir [eval/RESULTATS.md](eval/RESULTATS.md))
