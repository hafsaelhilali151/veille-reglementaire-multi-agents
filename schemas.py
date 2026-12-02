"""Structures de données partagées par tous les agents."""
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path


@dataclass
class Article:
    """Un article de loi : c'est l'unité de base (chunk) du RAG et du diff."""
    numero: str          # ex. "5", "L. 34-5"
    titre: str           # intitulé de l'article (peut être vide)
    contenu: str         # texte brut de l'article


@dataclass
class Changement:
    """Une différence entre deux versions d'un même article (sortie du Comparateur)."""
    juridiction: str
    code: str
    article: str
    type: str                    # "ajouté" | "supprimé" | "modifié"
    version_avant: str
    version_apres: str
    similarite: float            # 0 = totalement réécrit, 1 = identique
    texte_avant: str
    texte_apres: str
    diff: str                    # diff mot à mot : [-supprimé-] {+ajouté+}
    resume: str = ""             # résumé en une phrase produit par le LLM


@dataclass
class Analyse:
    """Analyse d'impact d'un changement (sortie de l'Analyste-Impact)."""
    juridiction: str
    code: str
    article: str
    type: str                     # ajouté / supprimé / modifié
    nature: str                   # "forme" | "fond"
    niveau_impact: str            # "faible" | "moyen" | "élevé"
    resume: str
    acteurs: list[str] = field(default_factory=list)       # qui est concerné
    obligations: list[str] = field(default_factory=list)   # ce qui change pour eux
    liens: list[dict] = field(default_factory=list)        # [{"citation", "explication"}]
    sources_consultees: list[str] = field(default_factory=list)  # citations trouvées par le RAG
    methode: str = "llm"          # "règle" (tri automatique) ou "llm"
    tentatives: int = 0           # nombre d'appels au LLM (boucle de vérification)
    avertissements: list[str] = field(default_factory=list)


@dataclass
class TexteJuridique:
    """Une version d'un texte, dans une juridiction, à une date donnée."""
    juridiction: str     # "UE" ou "FR"
    code: str            # nom court, ex. "RGPD"
    identifiant: str     # CELEX ou LEGITEXT
    titre: str
    date_version: str    # AAAA-MM-JJ
    source_url: str
    articles: list[Article] = field(default_factory=list)

    def sauvegarder(self, dossier: Path) -> Path:
        dossier.mkdir(parents=True, exist_ok=True)
        chemin = dossier / f"{self.juridiction}_{self.code}_{self.date_version}.json"
        chemin.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
        return chemin

    @classmethod
    def charger(cls, chemin: Path) -> "TexteJuridique":
        d = json.loads(Path(chemin).read_text(encoding="utf-8"))
        d["articles"] = [Article(**a) for a in d["articles"]]
        return cls(**d)
