# Analizzatore Recensioni AI

Pipeline Python che prende recensioni clienti grezze, le **anonimizza** (rimozione PII con Regex),
le **classifica** con un LLM in formato JSON, salva i risultati su **SQLite** e genera un
**report direzionale in Markdown**.

## Flusso

```
RECENSIONI_GREZZE ──► anonimizza_recensione()     HTML, entità, firma, [EMAIL], [TELEFONO]
                  ──► classifica_recensione_ai()  LLM, temperature 0.0, JSON: sentiment/critica/sintesi
                  ──► RecensioniDB (feedback.db)  INSERT parametrizzate con ?
                  ──► estrai_statistiche()        KPI aggregati per sentiment
                  ──► report_feedback.md          tabella KPI + riepilogo LLM (temperature 0.2)
```

Al modello arrivano solo i testi già anonimizzati: email e numeri di telefono non escono dal PC.

## Stack

| Componente | Tecnologia |
|---|---|
| Linguaggio | Python 3.10+ |
| Database | SQLite (`sqlite3` della libreria standard) |
| LLM | Google Gemini, LM Studio o Ollama, tutti tramite il client `openai` (API compatibile) |
| Librerie | `openai`, `python-dotenv` |

## Struttura

| File | Ruolo |
|---|---|
| `pipeline_recensioni.py` | Dataset, pulizia Regex, classificazione JSON, generazione report |
| `storage_db.py` | Classe `RecensioniDB`: tabella `recensioni`, inserimento, query KPI |
| `report_feedback.md` | Ultimo report generato |
| `.env.example` | Template delle variabili d'ambiente |
| `.gitignore` | Esclude `.env`, `*.db`, cache e ambienti virtuali |

## Installazione

```bash
git clone https://github.com/<tuo-username>/analizzatore-recensioni-ai.git
cd analizzatore-recensioni-ai
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install openai python-dotenv
```

## Configurazione `.env`

```bash
cp .env.example .env
```

Poi inserisci la tua chiave (si ottiene gratis da Google AI Studio):

```dotenv
GEMINI_API_KEY=la_tua_chiave
GEMINI_MODEL=gemini-3.5-flash-lite
```

Per usare **LM Studio** (in locale o su un altro PC della rete):

```dotenv
LLM_PROVIDER=lmstudio
LMSTUDIO_BASE_URL=http://192.168.1.19:1234/v1
LMSTUDIO_MODEL=nvidia/nemotron-3-nano-4b
```

LM Studio non supporta `response_format={"type": "json_object"}`: con questo provider la
pipeline invia uno schema `json_schema` che vincola le chiavi `sentiment`, `critica`, `sintesi`.

Per usare **Ollama** in locale:

```dotenv
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.2
```

> Il file `.env` è escluso da Git: non va mai committato.

## Esecuzione

```bash
python pipeline_recensioni.py
```

Ogni esecuzione svuota e ripopola `feedback.db`, stampa la classificazione di ogni recensione
e riscrive `report_feedback.md`.

Test rapido del modulo database (in memoria, senza LLM):

```bash
python storage_db.py
```
