"""Accès au LLM local via Ollama (API REST sur http://localhost:11434).

Un seul point d'entrée pour tous les agents : changer de modèle se fait
dans le fichier .env (OLLAMA_MODEL), sans toucher au code des agents.
"""
from __future__ import annotations

import json

import requests

import config


def llm_disponible() -> bool:
    """Vrai si le serveur Ollama répond ET si le modèle configuré est téléchargé."""
    try:
        r = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=3)
        modeles = {m["name"] for m in r.json().get("models", [])}
        return config.OLLAMA_MODEL in modeles or f"{config.OLLAMA_MODEL}:latest" in modeles
    except requests.RequestException:
        return False


def generer(prompt: str, systeme: str = "", format_json: bool = False) -> str | dict:
    """Envoie un prompt au LLM. Température 0 : réponses stables et reproductibles.

    Avec `format_json=True`, Ollama force une sortie JSON valide, renvoyée en dict.
    """
    messages = ([{"role": "system", "content": systeme}] if systeme else []) + [
        {"role": "user", "content": prompt}
    ]
    corps = {
        "model": config.OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0, "num_ctx": 4096},
    }
    if format_json:
        corps["format"] = "json"
    r = requests.post(f"{config.OLLAMA_URL}/api/chat", json=corps, timeout=300)
    r.raise_for_status()
    texte = r.json()["message"]["content"].strip()
    return json.loads(texte) if format_json else texte
