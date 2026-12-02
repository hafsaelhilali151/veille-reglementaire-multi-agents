"""RAG, partie 1 : indexation des textes dans la base vectorielle ChromaDB.

Pipeline :  data/raw/*.json  →  chunks (1 article, ou ses alinéas s'il est long)
            →  embeddings (multilingual-e5-small)  →  ChromaDB (sur disque)

Chaque chunk garde ses métadonnées (juridiction, texte, article, version), ce qui
permet ensuite de CITER la source exacte et de FILTRER par juridiction.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import config
from schemas import TexteJuridique


@lru_cache(maxsize=1)
def modele_embeddings():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def collection():
    import chromadb
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    # Distance cosinus : adaptée aux embeddings normalisés.
    return client.get_or_create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})


def encoder(textes: list[str], est_question: bool = False) -> list[list[float]]:
    prefixe = "query: " if est_question else "passage: "
    vecteurs = modele_embeddings().encode([prefixe + t for t in textes],
                                          normalize_embeddings=True, batch_size=16)
    return vecteurs.tolist()


def decouper_article(contenu: str, taille_max: int = config.TAILLE_MAX_CHUNK) -> list[str]:
    """Un article court = 1 chunk. Un article long est découpé par alinéas regroupés.

    Le modèle d'embeddings tronque au-delà de ~512 tokens : sans ce découpage,
    la fin des longs articles (ex. les définitions de l'art. 3 de l'AI Act) serait perdue.
    """
    if len(contenu) <= taille_max:
        return [contenu]
    morceaux, courant = [], ""
    for alinea in contenu.split("\n"):
        if courant and len(courant) + len(alinea) > taille_max:
            morceaux.append(courant.strip())
            courant = ""
        courant += alinea + "\n"
    if courant.strip():
        morceaux.append(courant.strip())
    return morceaux


def chunks_du_texte(texte: TexteJuridique) -> tuple[list[str], list[str], list[dict]]:
    ids, documents, metadonnees = [], [], []
    for art in texte.articles:
        for i, morceau in enumerate(decouper_article(art.contenu)):
            ids.append(f"{texte.juridiction}|{texte.code}|{texte.date_version}|{art.numero}|{i}")
            # L'en-tête aide la recherche : « RGPD – Article 17 – Droit à l'effacement ».
            documents.append(f"{texte.code} – Article {art.numero} – {art.titre}\n{morceau}")
            metadonnees.append({
                "juridiction": texte.juridiction, "code": texte.code,
                "version": texte.date_version, "article": art.numero,
                "titre": art.titre, "partie": i, "source": texte.source_url,
            })
    return ids, documents, metadonnees


def indexer(fichiers: list[Path] | None = None) -> int:
    """Indexe (ou ré-indexe) les textes. Renvoie le nombre de chunks ajoutés."""
    fichiers = fichiers or sorted(config.RAW_DIR.glob("*.json"))
    col, total = collection(), 0
    for f in fichiers:
        texte = TexteJuridique.charger(f)
        ids, docs, metas = chunks_du_texte(texte)
        if ids and col.get(ids=[ids[0], ids[-1]])["ids"].__len__() == 2:
            print(f"  {f.name:<45} déjà indexé")       # évite de recalculer les embeddings
            continue
        # upsert : relancer l'indexation ne crée pas de doublons.
        for debut in range(0, len(ids), 64):
            fin = debut + 64
            col.upsert(ids=ids[debut:fin], documents=docs[debut:fin],
                       metadatas=metas[debut:fin], embeddings=encoder(docs[debut:fin]))
        print(f"  {f.name:<45} {len(texte.articles):>4} articles → {len(ids):>4} chunks")
        total += len(ids)
    return total


if __name__ == "__main__":
    print("Indexation des textes de data/raw/ …")
    n = indexer()
    print(f"Terminé : {n} chunks indexés ({collection().count()} au total dans ChromaDB).")
