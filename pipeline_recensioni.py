"""Pipeline: pulizia PII con Regex -> classificazione JSON via LLM -> SQLite."""

import html
import json
import os
import re

from dotenv import load_dotenv
from openai import OpenAI

from storage_db import RecensioniDB

RECENSIONI_GREZZE = [
    "<div>Spedizione velocissima e prodotto <b>eccellente</b>! Scrivetemi a luca.bianchi@mail.it</div>\n--\nLuca B.",
    "<p>Pacco arrivato danneggiato e assistenza assente. Chiamate il 347-5544332 per il rimborso.</p>",
    "Buon rapporto qualità-prezzo, ma il manuale non è in italiano. Contatto: sara.neri@azienda.org",
    "<p>Ordine #812 pagato 120,00 &euro; ma mai ricevuto! Tel: +39 3209988771.</p>",
]

RE_TAG_HTML = re.compile(r"<[^>]+>")
RE_FIRMA = re.compile(r"\n--\s*\n.*", re.DOTALL)
RE_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
RE_TELEFONO = re.compile(r"(?:\+\d{1,3}[\s.-]?)?\b\d{3}[\s.-]?\d{3}[\s.-]?\d{3,4}\b")
RE_SPAZI = re.compile(r"\s+")

SENTIMENT_AMMESSI = {"POSITIVO", "NEUTRO", "NEGATIVO"}

SYSTEM_PROMPT_CLASSIFICA = (
    "Sei un analista di customer care. Classifica la recensione e rispondi SOLO con un "
    "oggetto JSON valido con esattamente queste chiavi:\n"
    '- "sentiment": una tra "POSITIVO", "NEUTRO", "NEGATIVO"\n'
    '- "critica": booleano true se la recensione segnala un problema da gestire, altrimenti false\n'
    '- "sintesi": stringa in italiano di massimo 10 parole'
)


def anonimizza_recensione(testo_grezzo: str) -> str:
    testo = RE_FIRMA.sub("", testo_grezzo)          # firma dopo "\n--\n"
    testo = RE_TAG_HTML.sub(" ", testo)              # tag HTML
    testo = html.unescape(testo)                     # entità (&euro; -> €)
    testo = RE_EMAIL.sub("[EMAIL]", testo)
    testo = RE_TELEFONO.sub("[TELEFONO]", testo)
    testo = RE_SPAZI.sub(" ", testo).strip()
    return re.sub(r"\s+([!?.,;:])", r"\1", testo)    # niente spazio prima della punteggiatura


def crea_client() -> tuple[OpenAI, str]:
    """Client OpenAI-compatibile: Gemini (default) oppure Ollama locale."""
    load_dotenv()
    if os.getenv("LLM_PROVIDER", "gemini").lower() == "ollama":
        client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
        return client, os.getenv("OLLAMA_MODEL", "llama3.2")
    chiave = os.getenv("GEMINI_API_KEY")
    if not chiave:
        raise SystemExit("GEMINI_API_KEY mancante: copia .env.example in .env e inserisci la chiave.")
    client = OpenAI(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key=chiave,
    )
    return client, os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def classifica_recensione_ai(client: OpenAI, model: str, testo_pulito: str) -> dict:
    risposta = client.chat.completions.create(
        model=model,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_CLASSIFICA},
            {"role": "user", "content": testo_pulito},
        ],
    )
    contenuto = risposta.choices[0].message.content or ""
    try:
        dati = json.loads(contenuto)
    except json.JSONDecodeError:
        print(f"  ! JSON non valido dall'LLM: {contenuto!r}")
        return {"sentiment": "NEUTRO", "critica": False, "sintesi": "Classificazione non disponibile"}

    sentiment = str(dati.get("sentiment", "NEUTRO")).upper()
    return {
        "sentiment": sentiment if sentiment in SENTIMENT_AMMESSI else "NEUTRO",
        "critica": bool(dati.get("critica", False)),
        "sintesi": " ".join(str(dati.get("sintesi", "")).split()[:10]),
    }


def main() -> None:
    client, model = crea_client()
    db = RecensioniDB("feedback.db")
    db.crea_tabella()
    db.svuota()

    for i, grezza in enumerate(RECENSIONI_GREZZE, start=1):
        pulita = anonimizza_recensione(grezza)
        esito = classifica_recensione_ai(client, model, pulita)
        db.salva_recensione(esito["sentiment"], esito["critica"], esito["sintesi"])
        print(f"[{i}] {pulita}\n    -> {esito}")

    db.chiudi()


if __name__ == "__main__":
    main()
