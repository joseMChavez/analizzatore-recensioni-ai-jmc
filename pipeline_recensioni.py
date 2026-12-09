"""Pipeline: pulizia PII con Regex -> classificazione JSON via LLM -> SQLite."""

import html
import json
import os
import re
from datetime import date
from pathlib import Path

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


# LM Studio non accetta {"type": "json_object"}: richiede uno schema JSON esplicito.
SCHEMA_CLASSIFICA = {
    "type": "json_schema",
    "json_schema": {
        "name": "classificazione_recensione",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "sentiment": {"type": "string", "enum": sorted(SENTIMENT_AMMESSI)},
                "critica": {"type": "boolean"},
                "sintesi": {"type": "string"},
            },
            "required": ["sentiment", "critica", "sintesi"],
            "additionalProperties": False,
        },
    },
}
JSON_OBJECT = {"type": "json_object"}


def crea_client() -> tuple[OpenAI, str, dict]:
    """Client OpenAI-compatibile scelto con LLM_PROVIDER: gemini (default), lmstudio, ollama.

    Restituisce client, modello e il response_format supportato dal provider.
    """
    load_dotenv()
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()

    if provider == "lmstudio":
        client = OpenAI(
            base_url=os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"),
            api_key="lm-studio",
        )
        return client, os.getenv("LMSTUDIO_MODEL", "nvidia/nemotron-3-nano-4b"), SCHEMA_CLASSIFICA

    if provider == "ollama":
        client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
        return client, os.getenv("OLLAMA_MODEL", "llama3.2"), JSON_OBJECT

    chiave = os.getenv("GEMINI_API_KEY")
    if not chiave:
        raise SystemExit("GEMINI_API_KEY mancante: copia .env.example in .env e inserisci la chiave.")
    client = OpenAI(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key=chiave,
        max_retries=6,  # backoff automatico sui 429 del piano gratuito
    )
    return client, os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"), JSON_OBJECT


def classifica_recensione_ai(
    client: OpenAI, model: str, testo_pulito: str, response_format: dict = JSON_OBJECT
) -> dict:
    risposta = client.chat.completions.create(
        model=model,
        temperature=0.0,
        response_format=response_format,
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


SYSTEM_PROMPT_REPORT = (
    "Sei un consulente che scrive per la direzione aziendale. In base ai KPI forniti, "
    "redigi in italiano un riepilogo direzionale di 10-15 righe brevi in Markdown (senza titolo "
    "principale): usa i sottotitoli ### Quadro generale, ### Criticità, ### Azioni consigliate "
    "con elenchi puntati di una riga ciascuno. "
    "Non inventare numeri diversi da quelli forniti."
)


def kpi_in_tabella_markdown(kpi: list[dict]) -> str:
    righe = ["| Sentiment | Totale | Critiche |", "|---|---:|---:|"]
    righe += [f"| {k['sentiment']} | {k['totale']} | {k['critiche']} |" for k in kpi]
    totale = sum(k["totale"] for k in kpi)
    critiche = sum(k["critiche"] for k in kpi)
    righe.append(f"| **TOTALE** | **{totale}** | **{critiche}** |")
    return "\n".join(righe)


def genera_report(client: OpenAI, model: str, kpi: list[dict], sintesi: list[str]) -> str:
    tabella = kpi_in_tabella_markdown(kpi)
    elenco = "\n".join(f"- {s}" for s in sintesi)
    risposta = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_REPORT},
            {"role": "user", "content": f"KPI:\n{tabella}\n\nSintesi recensioni:\n{elenco}"},
        ],
    )
    riepilogo = (risposta.choices[0].message.content or "").strip()
    return (
        f"# Report Feedback Clienti\n\n_Generato il {date.today():%d/%m/%Y} - modello `{model}`_\n\n"
        f"## KPI per sentiment\n\n{tabella}\n\n"
        f"## Sintesi delle recensioni\n\n{elenco}\n\n"
        f"## Riepilogo direzionale\n\n{riepilogo}\n"
    )


def main() -> None:
    client, model, formato = crea_client()
    db = RecensioniDB("feedback.db")
    db.crea_tabella()
    db.svuota()
    sintesi = []

    for i, grezza in enumerate(RECENSIONI_GREZZE, start=1):
        pulita = anonimizza_recensione(grezza)
        esito = classifica_recensione_ai(client, model, pulita, formato)
        db.salva_recensione(esito["sentiment"], esito["critica"], esito["sintesi"])
        sintesi.append(f"**{esito['sentiment']}** - {esito['sintesi']}")
        print(f"[{i}] {pulita}\n    -> {esito}")

    kpi = db.estrai_statistiche()
    db.chiudi()

    report = genera_report(client, model, kpi, sintesi)
    Path("report_feedback.md").write_text(report, encoding="utf-8")
    print("\nReport salvato in report_feedback.md")


if __name__ == "__main__":
    main()
