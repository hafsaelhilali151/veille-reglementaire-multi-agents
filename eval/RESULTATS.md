# Évaluation du système de veille réglementaire

Toutes les expériences sont reproductibles avec les scripts du dossier `eval/`.
Matériel : PC portable, 8 Go de RAM, sans GPU. LLM : `qwen2.5:3b` via Ollama. Embeddings : `multilingual-e5-small`.

## Résumé

| Composant | Question évaluée | Résultat principal |
|---|---|---|
| RAG (recherche) | Retrouve-t-on le bon article ? | **90 %** dans le top 5 (UE), **83 %** (FR), avec recherche hybride et filtre de juridiction |
| Tri forme / fond | Détecte-t-on les changements de fond ? | Rappel **100 %** (aucun changement de fond raté), exactitude 90 % (100 % hors cas ambigus) |
| LLM seul (comparaison) | Le LLM suffit-il pour ce tri ? | **Non** : rappel 0 %, toujours « forme », et sensible à l'ordre des options |
| Réponses sourcées | Les citations sont-elles fiables ? | **0** source inventée, 100 % des réponses sourcées, 87,5 % citent l'article attendu |

---

## 1. Recherche documentaire (RAG)

**Protocole.** 42 questions en langage courant, avec l'article attendu, rédigées à la main :
30 sur le droit de l'UE (RGPD, AI Act) et 12 sur la loi Informatique et Libertés.
Base : 896 chunks (RGPD, AI Act, loi Informatique et Libertés). Script : `python -m eval.eval_recherche`.

**Métriques.** Hit@1 (bon article en 1re position), Hit@5 (dans les 5 premiers, c'est-à-dire ce que voit le LLM), MRR (rang moyen réciproque).

| Questions | Filtre juridiction | BM25 | Vecteur | **Hybride** |
|---|---|---|---|---|
| UE (30) | non | 43 % / 73 % / 0,55 | 50 % / 90 % / 0,66 | 50 % / 87 % / 0,64 |
| UE (30) | **oui** | 47 % / 73 % / 0,58 | 63 % / 90 % / 0,75 | **70 % / 90 % / 0,77** |
| FR (12) | non | 50 % / 67 % / 0,57 | 58 % / 83 % / 0,67 | 50 % / 83 % / 0,63 |
| FR (12) | **oui** | 58 % / 75 % / 0,63 | 58 % / 83 % / 0,67 | **67 % / 83 % / 0,72** |

*(Format : Hit@1 / Hit@5 / MRR.)*

**Observations.**
1. **La taille du corpus dégrade la précision.** Sur les mêmes 30 questions UE, Hit@1 passe de 67 % (base UE seule) à 50 % après l'ajout de la loi française. Des articles français traitent des mêmes notions (effacement, consentement) et entrent en concurrence.
2. **Le filtre de juridiction corrige l'effet** et rend l'hybride meilleur que chaque méthode seule. C'est la configuration utilisée par l'Analyste-Impact, qui filtre par texte.
3. **Les échecs restants viennent du vocabulaire.** Les citoyens disent « fuite », « récupérer mes données », là où les textes disent « violation », « portabilité ». Piste : reformuler la question avec le LLM avant la recherche (*query rewriting*).

**Limite.** Le poids de BM25 (0,5) a été réglé sur le jeu UE. Le jeu FR, écrit après, sert de contrôle et confirme le gain de l'hybride avec filtre.

---

## 2. Tri forme / fond des modifications

**Protocole.** 40 modifications réelles : 15 du corrigendum du RGPD (2016 vers version consolidée) et 25 de la loi Informatique et Libertés (2024 vers 2026). Vérité terrain annotée à la main avec justification (`annotations_nature.json`). 8 cas sont marqués **ambigus** (deux lectures juridiques défendables). Script : `python -m eval.eval_nature`.

| Cas | Système | Exactitude | Précision « fond » | Rappel « fond » | F1 | Fond ratés | Faux « fond » |
|---|---|---|---|---|---|---|---|
| Tous (40) | Règles seules | 90 % | 87 % | 100 % | 0,93 | 0 | 4 |
| Tous (40) | LLM seul | 35 % | 0 % | 0 % | 0,00 | **26** | 0 |
| Tous (40) | **Hybride (notre système)** | **90 %** | **87 %** | **100 %** | **0,93** | **0** | 4 |
| Sûrs (32) | Règles seules | 100 % | 100 % | 100 % | 1,00 | 0 | 0 |
| Sûrs (32) | LLM seul | 22 % | 0 % | 0 % | 0,00 | 25 | 0 |
| Sûrs (32) | **Hybride** | **100 %** | **100 %** | **100 %** | **1,00** | 0 | 0 |

**Observations.**
1. **Le LLM seul est inutilisable pour ce tri** : il répond « forme » dans 40 cas sur 40, et rate donc tous les changements de fond.
2. **Test de sensibilité à l'ordre.** En inversant l'ordre des options dans le prompt (« fond ou forme » au lieu de « forme ou fond »), le LLM change d'avis sur **2 cas sur 4**. Il classe alors « fond » une simple apostrophe (RGPD art. 9). Ses réponses dépendent de la formulation, pas du contenu juridique.
3. **Les règles portent la décision.** Sur ces 40 cas, chaque modification est soit triviale, soit porteuse d'un indice (connecteur, verbe d'obligation, chiffre, article ajouté ou supprimé). Le LLM n'a donc jamais eu à trancher seul.
4. **Les 4 erreurs sont des cas ambigus, et toutes dans le sens prudent** (faux « fond ») : RGPD art. 43, loi art. 125, 127 et 128. Un faux « fond » coûte une relecture humaine. Un « fond » raté peut coûter une non-conformité.

**Limites (biais possibles).**
- Les règles et les annotations ont été écrites par la même personne. Les règles ont été conçues après l'observation des cas du RGPD (étape 2). En revanche, les **25 cas français n'ont été vus qu'après**, et les règles y obtiennent 100 % sur les cas sûrs : c'est un test de **généralisation**.
- 40 cas restent un petit échantillon, et un second annotateur juriste serait nécessaire pour mesurer l'accord inter-annotateurs.
- Les règles classent « fond » dès qu'un mot sensible bouge. Sur des textes très réécrits, elles risquent de signaler trop de « fond ». Le rappel est privilégié par choix.

---

## 3. Fiabilité des réponses sourcées

**Protocole.** 8 questions (4 UE et 4 FR, réparties sur les jeux), réponse rédigée par le LLM à partir des 5 articles retrouvés, avec filtre de juridiction. Script : `python -m eval.eval_citations 4`.

| Indicateur | Résultat |
|---|---|
| Réponses citant au moins une source vérifiée | **8 / 8 (100 %)** |
| Numéros de source inventés par le LLM | **0** (et ils seraient retirés par le code) |
| Réponses citant l'article attendu | 7 / 8 (87,5 %) |
| Article attendu présent dans le contexte fourni | 8 / 8 (100 %) |
| Temps moyen de réponse | 95 s (CPU) |

**Observations.**
- L'échec (montant maximal des amendes du RGPD) n'est pas un échec de recherche : l'art. 83 était dans le contexte, mais le LLM ne l'a pas cité.
- **Limite importante :** la vérification porte sur les références **entre crochets**. Le LLM écrit parfois aussi des références dans le texte libre (« article 21, point b) »), qui ne sont **pas vérifiées** et peuvent être imprécises. Amélioration possible : appliquer la même vérification à toute mention « article N » du texte.

---

## 4. Performance (temps d'exécution)

| Étape du graphe | Durée typique |
|---|---|
| Collecte (versions déjà en cache) | ~10 s |
| Indexation RAG (nouveau texte de 133 articles) | ~90 s (puis ~3 s quand déjà indexé) |
| Comparaison (2 textes) | ~1 à 15 s |
| Analyse d'impact par le LLM | ~2 à 3 min par modification |
| Rédaction (synthèse par le LLM) | ~70 s |
| **Veille complète avec 5 analyses** | **~15 min** |

Le coût est dominé par le LLM sur CPU. Le tri par règles et la planification évitent d'appeler le LLM sur les cas triviaux et limitent le nombre d'analyses par exécution.

---

## 5. Conclusions

1. **L'architecture hybride est justifiée par les mesures** : le code détecte, les règles classent, le RAG retrouve, le LLM rédige, le code vérifie. Le LLM seul échoue là où les règles réussissent.
2. **Le RAG est fiable pour retrouver les articles** (90 % dans le top 5) à condition de filtrer par juridiction.
3. **Aucune référence inventée** dans les sorties, grâce aux sources numérotées.
4. **Le maillon faible est le petit LLM** (3B paramètres, CPU) : jugement d'impact peu fiable et sensibilité au prompt. Un modèle plus grand (7B ou plus, ou une API) est la principale piste d'amélioration, l'architecture restant inchangée.
5. **Validation humaine indispensable** : le système est un outil d'aide à la veille, pas un avis juridique.
