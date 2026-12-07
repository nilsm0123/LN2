"""Baut AP02_Code_Sammlung.ipynb: alle Code-Muster aus W11 und W12 (ZHAW-Übungen, mit API-Keys).

Nachschlagewerk, nicht zum Ausführen von oben nach unten: Die API-Zellen brauchen Keys (.env)
und die Daten der jeweiligen Originalübung. Der Build prüft nur die Syntax jeder Zelle.

Aufruf: python tools/build_ap02_code_sammlung.py
"""
import ast
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ZIEL = Path(__file__).resolve().parents[1] / "PRUEFUNG_Nachschlagen" / "AP02_3_Code_Sammlung.ipynb"
K = []   # (gruppe, titel, stichwoerter, aufgabe, code, falle)


def k(gruppe, titel, stichw, aufgabe, code, falle):
    K.append((gruppe, titel, stichw, aufgabe, code.strip(), falle.strip()))


# =============================================================== A Setup und Keys
k("A Setup und API-Keys", "API-Keys aus .env laden und prüfen",
  "load_dotenv, os.getenv, .env, .env.example, API-Key, bool(key), Key nie im Code, None, 401",
  "«Lesen Sie die Keys ein, ohne sie im Code zu speichern.»", '''
import os
from dotenv import load_dotenv

load_dotenv()            # liest die Datei .env im aktuellen Ordner (oder load_dotenv(".env"))

openai_api_key = os.getenv("OPENAI_API_KEY")
google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")   # zweiter Name als Ersatz
deepinfra_api_key = os.getenv("DEEPINFRA_API_KEY")
anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")

# Modellname aus .env, sonst Standardwert (zweites Argument)
openai_model = os.getenv("OPENAI_MODEL", "gpt-6-luna")

# Nur prüfen, OB ein Key da ist, nie den Key selbst ausgeben
for provider, key in [("OpenAI", openai_api_key), ("Google", google_api_key),
                      ("DeepInfra", deepinfra_api_key), ("Anthropic", anthropic_api_key)]:
    print(provider, "key configured:", bool(key))

# Inhalt der Datei .env (liegt nur lokal, steht in .gitignore):
#   OPENAI_API_KEY=sk-...
#   OPENAI_MODEL=gpt-6-luna
''', """
| Symptom | Ursache |
|---|---|
| `key configured: False` / Key ist `None` | `.env` fehlt, liegt im falschen Ordner, Name falsch geschrieben oder `load_dotenv()` nicht aufgerufen |
| Fehler **401 Unauthorized** | Key gefunden, aber **ungültig** oder abgelaufen |
| Key im Code (`api_key="sk-..."`) | landet beim Push auf **GitHub** → Sicherheitsproblem; `.env` gehört in `.gitignore`, ins Repo nur `.env.example` ohne Key |
""")

k("A Setup und API-Keys", "Clients für die vier Anbieter erstellen",
  "OpenAI, Client, base_url, DeepInfra, OpenAI-kompatibel, genai.Client, anthropic.Anthropic",
  "«Erstellen Sie den Client für Anbieter X.»", '''
from openai import OpenAI
from google import genai
import anthropic

openai_client = OpenAI(api_key=openai_api_key)

# DeepInfra: derselbe OpenAI-Client, nur andere Adresse und anderer Key
deepinfra_client = OpenAI(
    api_key=deepinfra_api_key,
    base_url="https://api.deepinfra.com/v1/openai",
)

gemini_client = genai.Client(api_key=google_api_key)
anthropic_client = anthropic.Anthropic(api_key=anthropic_api_key)

# Lokales Modell (W10): ebenfalls OpenAI-kompatibel
# local_client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
''', """
**OpenAI-kompatibel** heisst: gleicher Client, gleiche Methoden, nur `base_url` und Key ändern (DeepInfra, Ollama,
vLLM). Falle: DeepInfra-Key mit OpenAI-Adresse (ohne `base_url`) → 401.
""")

# =============================================================== B Modelle aufrufen
k("B Modelle aufrufen (LLM-Intro)", "OpenAI Responses API",
  "responses.create, input, instructions, output_text, ask_openai",
  "«Ergänzen Sie ask_openai.»", '''
def ask_openai(prompt):
    client = OpenAI(api_key=openai_api_key)
    response = client.responses.create(
        model=openai_model,
        input=prompt,                 # Responses API: Parameter heisst input
    )
    return response.output_text       # Text der Antwort


# Mit Systemregeln (Graph-Übung): instructions = Regeln, input = Frage und Quellen
def ask_openai_mit_regeln(regeln, text):
    response = openai_client.responses.create(model=openai_model, instructions=regeln, input=text)
    return response.output_text
''', """
Falle: `response.text` (das ist Google) oder `choices[0]...` (das ist Chat Completions). OpenAI Responses →
`output_text`.
""")

k("B Modelle aufrufen (LLM-Intro)", "Google Gemini",
  "generate_content, contents, response.text, ask_google, genai",
  "«Ergänzen Sie ask_google.»", '''
def ask_google(prompt):
    client = genai.Client(api_key=google_api_key)
    response = client.models.generate_content(
        model=google_model,
        contents=prompt,              # Google: Parameter heisst contents
    )
    return response.text
''', "Falle: `input=` statt `contents=` → Fehler. Rückgabe: `response.text`.")

k("B Modelle aufrufen (LLM-Intro)", "DeepInfra / Chat Completions",
  "chat.completions.create, messages, role, content, choices[0].message.content, max_tokens, ask_deepinfra",
  "«Ergänzen Sie ask_deepinfra.» / «Der Aufruf enthält drei Fehler.» (W12 TODO 6a)", '''
def ask_deepinfra(prompt):
    client = OpenAI(api_key=deepinfra_api_key, base_url="https://api.deepinfra.com/v1/openai")
    response = client.chat.completions.create(
        model=deepinfra_model,
        messages=[{"role": "user", "content": prompt}],   # Liste von Nachrichten
        max_tokens=400,                                   # optional: Länge der Antwort begrenzen
    )
    return response.choices[0].message.content           # choices ist eine LISTE
''', """
Die drei Fehler aus TODO 6a: `message=` → `messages=`, `max_token=` → `max_tokens=` (beide `TypeError`),
`choices.message` → `choices[0].message`.
""")

k("B Modelle aufrufen (LLM-Intro)", "Anthropic",
  "messages.create, max_tokens Pflicht, content blocks, block.type == text, ask_anthropic",
  "«Ergänzen Sie ask_anthropic.»", '''
def ask_anthropic(prompt):
    client = anthropic.Anthropic(api_key=anthropic_api_key)
    response = client.messages.create(
        model=anthropic_model,
        max_tokens=4096,                                  # bei Anthropic PFLICHT
        messages=[{"role": "user", "content": prompt}],
    )
    texte = []
    for block in response.content:                        # Antwort besteht aus Blöcken
        if block.type == "text":
            texte.append(block.text)
    return "\\n".join(texte)
''', "Falle: `max_tokens` vergessen → Fehler. `response.content` ist eine **Liste von Blöcken**, nicht der Text.")

k("B Modelle aufrufen (LLM-Intro)", "Übersicht: Parameter und Rückgabe je Anbieter",
  "Vergleich, input, contents, messages, output_text, text, choices, content",
  "«Welcher Parameter / welche Rückgabe gehört zu welchem Anbieter?»", '''
# | Anbieter / API              | Aufruf                                  | Prompt-Parameter | Text der Antwort                      |
# |-----------------------------|-----------------------------------------|------------------|---------------------------------------|
# | OpenAI Responses            | client.responses.create                 | input=           | response.output_text                  |
# | Google Gemini               | client.models.generate_content          | contents=        | response.text                         |
# | DeepInfra / Chat Completions| client.chat.completions.create          | messages=[...]   | response.choices[0].message.content   |
# | Anthropic                   | client.messages.create (+ max_tokens)   | messages=[...]   | Blöcke mit type == "text"             |
# | Decisions API               | requests.post(".../v1/decisions")       | json={...}       | response.json()["answers"]            |
''', "Merkhilfe: Wer `messages` nimmt, liefert eine Liste zurück (`choices[0]` bzw. Blöcke).")

k("B Modelle aufrufen (LLM-Intro)", "Modelle vergleichen: ohne Quelle, mit Quelle, fehlende Info",
  "compare_models, Dictionary, mit Quelltext, ohne Quelltext, Grounding, fehlende Angabe, Halluzination",
  "«Vergleichen Sie die Anbieter mit und ohne Quelltext.»", '''
def compare_models(prompt):
    answers = {}
    answers["Google Gemini"] = ask_google(prompt)
    answers["OpenAI"] = ask_openai(prompt)
    answers["DeepInfra"] = ask_deepinfra(prompt)
    answers["Anthropic"] = ask_anthropic(prompt)
    return answers                         # Dictionary: Anbieter -> Antwort


prompt_with_text = (
    f"{prompt_en}\\n\\n"
    "Use only the source text below. If a detail is missing, say it is not in the text.\\n\\n"
    f"Source text:\\n{source_text_en}"
)
missing_prompt = (
    "What percentage voted yes on the initiative on 28 February 2016? "
    "Answer using only the source text. If the answer is missing, say it is not in the text.\\n\\n"
    f"Source text:\\n{source_text_en}"
)

# Auswertung als Tabelle (offline, Rezept W14): Anteil korrekt je Variante
import pandas as pd
df_vergleich = pd.DataFrame([
    {"anbieter": "OpenAI", "variante": "ohne_quelle", "korrekt": False},
    {"anbieter": "OpenAI", "variante": "mit_quelle", "korrekt": True},
])
print(df_vergleich.groupby("variante")["korrekt"].mean())
''', """
Kernaussage der Übung: **Ohne Quelle** erfinden Modelle Details (Halluzination, z.B. Ja-Anteil), **mit Quelle**
und Grounding-Satz antworten sie korrekt oder sagen «steht nicht im Text». Entscheidend ist die Information im
Prompt, nicht das grössere Modell.
""")

k("B Modelle aufrufen (LLM-Intro)", "Decisions API: predicate (Ja/Nein)",
  "Decisions API, predicate, probability, questions, requests.post, raise_for_status, Bearer, answers",
  "«Ergänzen Sie ask_openai_decisions.» (W11)", '''
import requests

decision_questions = [
    {"type": "predicate", "name": "tax_unit",
     "instructions": "Does the text say the initiative proposed treating spouses as one economic unit for tax purposes?"},
    {"type": "predicate", "name": "vote_percentage",
     "instructions": "Does the text give the percentage who voted yes? Use only the supplied text."},
]


def ask_openai_decisions(source_text):
    response = requests.post(
        "https://api.openai.com/v1/decisions",
        headers={"Authorization": f"Bearer {openai_api_key}"},   # Bearer + Leerzeichen + Key
        timeout=60,
        json={"model": "gpt-6-luna", "input": source_text, "questions": decision_questions},
    )
    response.raise_for_status()                 # Fehler (z.B. 401) sofort sichtbar machen
    return response.json()["answers"]           # Liste: eine Antwort pro Frage


for answer in ask_openai_decisions(source_text_en):
    if answer["type"] == "refusal":            # zuerst abfangen: keine probability
        print(answer["name"], "-> refusal")
    else:
        print(answer["name"], "->", round(answer["probability"], 2))   # Wahrscheinlichkeit für «Ja»
''', """
Fallen: `refusal` nicht abgefangen → `KeyError`/`NaN`; `.json` ohne Klammern; `questions` keine Liste; Schwelle mit
`>=` vs. `>`; `probability` ist die Wahrscheinlichkeit für **Ja**, nicht für die gewählte Antwort.
""")

k("B Modelle aufrufen (LLM-Intro)", "Decisions API: choice (eine aus mehreren) – Grounding prüfen",
  "choice, confidence, probabilities, grounding_question, SUPPORTED, CONTRADICTED, INSUFFICIENT_EVIDENCE, answers[0]",
  "«Prüfen Sie mit dem Decision Model, ob die Antworten vom Kontext gestützt sind.» (W12 TODO 5)", '''
grounding_question = {
    "type": "choice",
    "name": "grounding",
    "instructions": "Is the answer supported by the context? Use only the context, no outside knowledge.",
    "choices": [
        {"value": "SUPPORTED", "description": "The context states this."},
        {"value": "CONTRADICTED", "description": "The context says something different."},
        {"value": "INSUFFICIENT_EVIDENCE", "description": "The context does not say whether this is true."},
    ],
}


def ask_openai_decisions(text):
    response = requests.post(
        "https://api.openai.com/v1/decisions",
        headers={"Authorization": f"Bearer {openai_api_key}"},
        timeout=60,
        json={"model": "gpt-6-luna", "input": text, "questions": [grounding_question]},   # Liste!
    )
    response.raise_for_status()
    return response.json()["answers"][0]       # nur eine Frage -> erste Antwort


my_labels = ["SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"]   # nur nach dem KONTEXT vergeben
for answer, my_label in zip(answers_to_check, my_labels):
    result = ask_openai_decisions(f"Context:\\n{context}\\n\\nAnswer:\\n{answer}")
    if result.get("type") == "refusal":
        print(answer, "| refusal")
        continue
    print(answer)
    print("  my label:", my_label, "| model:", result["choice"], "| confidence:", round(result["confidence"], 2))
    print("  probabilities:", result["probabilities"])
''', """
`confidence` = Wahrscheinlichkeit der **gewählten** Antwort; `probabilities` summieren sich zu 1. Falle:
`["answers"]` ohne `[0]` → `result["choice"]` gibt `TypeError` (Liste). Historisch richtig, aber nicht im Kontext
→ **INSUFFICIENT_EVIDENCE**.
""")

# =============================================================== C Dokumente und Chunks
k("C Dokumente und Chunks", "PDFs einlesen",
  "PdfReader, pypdf, PyPDF2, extract_text, Path, glob, documents, source",
  "«Lesen Sie alle PDFs ein.»", '''
from pathlib import Path
from pypdf import PdfReader            # W12-Originale: from PyPDF2 import PdfReader (gleiche Nutzung)

DATA_DIR = Path("data")
PDF_FILES = sorted(DATA_DIR.glob("*.pdf"))
if not PDF_FILES:
    raise FileNotFoundError("No PDFs found in data.")


def read_pdf_text(pdf_path):
    reader = PdfReader(str(pdf_path))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")    # leere Seite -> "" statt None
    return "\\n".join(pages).strip()


documents = [{"source": p.name, "text": read_pdf_text(p)} for p in PDF_FILES]
print("Documents:", len(documents))
''', "Falle: `extract_text()` kann `None` liefern → `or \"\"`. Notebook im falschen Ordner gestartet → keine PDFs.")

k("C Dokumente und Chunks", "Chunking mit Quelle (Esports, W11/W12)",
  "RecursiveCharacterTextSplitter, chunk_size, chunk_overlap, split_text, enumerate, chunk_records, chunk_id, Counter",
  "«Wählen und begründen Sie CHUNK_SIZE und CHUNK_OVERLAP.» (TODO 1)", '''
from collections import Counter
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 800        # W11 (OpenAI-Embeddings, Limit 8191 Tokens); W12 mit multilingual MiniLM eher 500
CHUNK_OVERLAP = 150     # 10-20 % von CHUNK_SIZE, immer < CHUNK_SIZE

splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

chunk_records = []
for doc in documents:
    for i, chunk in enumerate(splitter.split_text(doc["text"])):      # i zählt ab 0
        chunk_records.append({
            "source": doc["source"],                                  # Quelle für Filter und Zitat
            "chunk_id": f"{doc['source']}_chunk_{i}",
            "chunk_text": chunk,
        })

print("Total chunks:", len(chunk_records))
print(Counter(item["source"] for item in chunk_records))             # 0/1 Chunk -> PDF nicht gelesen?
''', """
Fallen: `chunk_overlap >= chunk_size` → `ValueError`; Quelle nicht mitgeführt → kein Filter, kein Zitat (still);
Chunk länger als Token-Limit des Modells → **Truncation** (still).
""")

k("C Dokumente und Chunks", "Chunking nach Seiten mit Metadaten (Abstimmungsbüchlein, W12)",
  "initiatives.json, json.load, pages, reader.pages[page - 1], chunk_id Initiative-pSeite-Nummer, chunks",
  "«Zerlegen Sie nur die Seiten der jeweiligen Initiative.»", '''
import json

with open("data/initiatives.json", encoding="utf-8") as f:
    initiatives = json.load(f)        # Liste von Dicts: id, title, date, topics, booklet, pages

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
chunks = []
for initiative in initiatives:
    reader = PdfReader("data/" + initiative["booklet"])
    for page in initiative["pages"]:
        page_text = reader.pages[page - 1].extract_text() or ""      # Seite 1 = Index 0!
        for i, text in enumerate(splitter.split_text(page_text)):
            chunks.append({
                "chunk_id": f"{initiative['id']}-p{page}-{i}",        # z.B. H2016-p4-0
                "initiative": initiative["id"],
                "text": text,
            })
print("Chunks:", len(chunks))
''', "Falle: `reader.pages[page]` statt `[page - 1]` → falsche Seite (still) bzw. `IndexError` auf der letzten Seite.")

# =============================================================== D Embeddings und Index
k("D Embeddings und Index", "OpenAI-Embeddings in Batches + L2-Normierung (W11)",
  "embeddings.create, text-embedding-3-small, batch_size, range, extend, float32, normalize_L2, shape",
  "«Betten Sie alle Chunks ein.»", '''
import numpy as np
import faiss

embedding_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")    # 1536 Dimensionen


def embed_texts(texts, batch_size=64):
    vectors = []
    for i in range(0, len(texts), batch_size):          # 0, 64, 128, ... -> Pakete
        batch = texts[i : i + batch_size]
        response = embedding_client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        vectors.extend(item.embedding for item in response.data)   # extend, nicht append
    return np.array(vectors, dtype="float32")           # FAISS verlangt float32


chunk_texts = [item["chunk_text"] for item in chunk_records]
chunk_embeddings = embed_texts(chunk_texts)
faiss.normalize_L2(chunk_embeddings)                     # verändert IN PLACE, gibt None zurück
print("Chunk embeddings shape:", chunk_embeddings.shape)  # (Anzahl Chunks, 1536)
''', """
Fallen: `append` statt `extend` (Liste von Listen); `x = faiss.normalize_L2(x)` → `x` ist `None`; Normierung
vergessen (still); anderes Modell für Chunks und Frage.
""")

k("D Embeddings und Index", "Gemini-Embeddings mit task_type + Normierung von Hand (W12 Graph)",
  "embed_content, EmbedContentConfig, task_type, RETRIEVAL_DOCUMENT, RETRIEVAL_QUERY, linalg.norm, keepdims",
  "«Betten Sie Chunks und Fragen mit Gemini ein.»", '''
from google.genai import types

embedding_model = "gemini-embedding-001"


def embed_texts(texts, task_type):
    vectors = []
    for start in range(0, len(texts), 50):
        result = gemini_client.models.embed_content(
            model=embedding_model,
            contents=texts[start:start + 50],
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.extend(embedding.values for embedding in result.embeddings)
    vectors = np.array(vectors, dtype="float32")
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)    # jede Zeile auf Länge 1


chunk_vectors = embed_texts([chunk["text"] for chunk in chunks], "RETRIEVAL_DOCUMENT")   # Dokumente
question_vector = embed_texts(["Wie stimmte der Nationalrat ab?"], "RETRIEVAL_QUERY")[0]  # Frage
''', """
`task_type` sagt dem Modell, ob es einen **Dokument-** oder **Frage**-Text einbettet. `axis=1, keepdims=True`:
Länge **je Zeile** berechnen und so formen, dass die Division zeilenweise klappt.
""")

k("D Embeddings und Index", "SentenceTransformer: Modelle laden, Dimension, Token-Limit, Tokenizer (W12)",
  "SentenceTransformer, get_embedding_dimension, max_seq_length, tokenizer, input_ids, convert_ids_to_tokens, WordPiece, SentencePiece",
  "«Vergleichen Sie die Tokenizer und wählen Sie ein Modell.» (TODO 2)", '''
from sentence_transformers import SentenceTransformer

MODEL_OPTIONS = [
    "sentence-transformers/all-MiniLM-L6-v2",                         # englisch, 256 Tokens
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",    # mehrsprachig, 128 Tokens
]
models = {}
for model_name in MODEL_OPTIONS:
    models[model_name] = SentenceTransformer(model_name)               # lädt lokal, kein Key
    print(model_name, models[model_name].get_embedding_dimension(), models[model_name].max_seq_length)

text = "Wie hat das Team dem neuen Spieler Vertrauen gegeben?"
for model_name, model in models.items():
    token_ids = model.tokenizer(text)["input_ids"]
    tokens = model.tokenizer.convert_ids_to_tokens(token_ids)
    print(model_name.split("/")[-1], len(tokens), tokens[:25])

EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
embedding_model = models[EMBEDDING_MODEL_NAME]
''', """
`##` = Fortsetzungsstück (WordPiece), `▁` = Wortanfang (SentencePiece). Viele Stücke bei deutschen Wörtern → englisches
Modell schlecht für deutsche Fragen. Chunks > `max_seq_length` werden **abgeschnitten**.
""")

k("D Embeddings und Index", "Einbetten + FAISS-Index bauen (W12)",
  "encode, normalize_embeddings=True, convert_to_numpy, astype float32, IndexFlatIP, shape[1], add, ntotal",
  "«Betten Sie die Chunks ein und bauen Sie den Index.»", '''
chunk_texts = [item["chunk_text"] for item in chunk_records]
chunk_embeddings = embedding_model.encode(
    chunk_texts,
    convert_to_numpy=True,
    normalize_embeddings=True,        # gleich behandeln wie später die Frage
).astype("float32")
print("Chunk embeddings shape:", chunk_embeddings.shape)            # (Chunks, 384)
print("Norm of the first vector:", np.linalg.norm(chunk_embeddings[0]))   # 1.0

faiss_index = faiss.IndexFlatIP(chunk_embeddings.shape[1])         # [1] = Dimensionen
faiss_index.add(chunk_embeddings)
print("Vectors in FAISS:", faiss_index.ntotal)                     # = Anzahl Chunks
''', "Fallen: `shape[0]` statt `shape[1]`; `add` zweimal ausgeführt → `ntotal` doppelt, Duplikate in den Treffern.")

k("D Embeddings und Index", "Index und Chunks speichern und laden (W12)",
  "faiss.write_index, faiss.read_index, pickle.dump, pickle.load, wb, rb, os.makedirs",
  "«Speichern Sie Index und Chunks und laden Sie beides wieder.»", '''
import os
import pickle

os.makedirs("faiss", exist_ok=True)
faiss.write_index(faiss_index, "faiss/esports.index")
with open("faiss/chunk_records.pkl", "wb") as f:     # wb = binär schreiben
    pickle.dump(chunk_records, f)

loaded_index = faiss.read_index("faiss/esports.index")
with open("faiss/chunk_records.pkl", "rb") as f:     # rb = binär lesen
    loaded_chunk_records = pickle.load(f)
print("Index and chunks match:", loaded_index.ntotal == len(loaded_chunk_records))
''', "FAISS speichert **nur Vektoren**; ohne `chunk_records` in **gleicher Reihenfolge** kein Text zu einem Treffer.")

# =============================================================== E Retrieval
k("E Retrieval", "retrieve_chunks mit OpenAI-Embeddings (W11)",
  "retrieve_chunks, embeddings.create, data[0].embedding, np.array([...]), normalize_L2, search, scores[0], indices[0], -1",
  "«Ergänzen Sie die Suche.»", '''
def retrieve_chunks(query, top_k=3):
    query_response = embedding_client.embeddings.create(model=EMBEDDING_MODEL, input=query)  # SELBES Modell
    query_vector = np.array([query_response.data[0].embedding], dtype="float32")  # [ ] -> Shape (1, 1536)
    faiss.normalize_L2(query_vector)

    k = min(top_k, len(chunk_texts))
    scores, indices = faiss_index.search(query_vector, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        item = chunk_records[int(idx)]
        results.append({"source": item["source"], "chunk_id": item["chunk_id"],
                        "similarity": float(score), "chunk_text": item["chunk_text"]})
    return results
''', "Fallen: `[ ]` um `.embedding` vergessen → Shape `(1536,)`; Frage nicht normiert (still); `scores` statt `scores[0]`.")

k("E Retrieval", "retrieve_texts mit SentenceTransformer, korrigiert (W12 TODO 3)",
  "retrieve_texts, encode([query]), normalize_embeddings, min(k, index.ntotal), idx == -1, int(idx), float(score)",
  "«Die Funktion enthält Fehler. Korrigieren Sie sie.»", '''
def retrieve_texts(query, k, index, chunks, embedder):
    query_vector = embedder.encode(
        [query],                          # FEHLER 1: Liste -> Shape (1, d)
        convert_to_numpy=True,
        normalize_embeddings=True,        # FEHLER 2: gleich wie die Chunks
    ).astype("float32")
    k = min(k, index.ntotal)              # FEHLER 4: nie mehr als im Index
    scores, indices = index.search(query_vector, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):   # FEHLER 3: eine Zeile pro Frage -> [0]
        if idx == -1:
            continue
        item = chunks[int(idx)]
        results.append({"index": int(idx), "source": item["source"], "chunk_id": item["chunk_id"],
                        "similarity": float(score), "chunk_text": item["chunk_text"]})
    return results


# Kontrolle aus dem Original
test_query = "How did Iron Tide recover after bad starts?"
requested = faiss_index.ntotal + 5
all_results = retrieve_texts(test_query, requested, faiss_index, chunk_records, embedding_model)
print("Edge case handled:", len(all_results) == faiss_index.ntotal)
''', "Similarity > 1 → Frage nicht normiert. `Edge case handled: False` → `-1` nicht abgefangen.")

k("E Retrieval", "vector_search mit NumPy und erlaubten Chunks (W12 Graph)",
  "vector_search, chunk_vectors @ question_vector, np.argsort(-scores), allowed_chunk_ids, show_hits",
  "«Suchen Sie nur innerhalb bestimmter Chunks.»", '''
def vector_search(question, allowed_chunk_ids=None, k=5):
    question_vector = embed_texts([question], "RETRIEVAL_QUERY")[0]
    scores = chunk_vectors @ question_vector              # Skalarprodukt mit JEDER Zeile
    hits = []
    for i in np.argsort(-scores):                         # -scores: absteigend
        chunk = chunks[i]
        if allowed_chunk_ids is None or chunk["chunk_id"] in allowed_chunk_ids:
            hits.append({"chunk_id": chunk["chunk_id"], "initiative": chunk["initiative"],
                         "score": round(float(scores[i]), 3), "text": chunk["text"]})
        if len(hits) == k:
            break
    return hits


def show_hits(hits):
    for hit in hits:
        print(hit["chunk_id"], "|", hit["initiative"], "| score", hit["score"])
''', "Fallen: `np.argsort(scores)` ohne Minus → unähnlichste zuerst (still); `allowed_chunk_ids=[]` → keine Treffer.")

k("E Retrieval", "Schwelle: vor dem LLM verweigern + Schwelle kalibrieren",
  "Schwelle, Threshold, Distance Thresholding, max, min, positiv, negativ, verweigern, REFUSAL",
  "«Wie verhindern Sie Antworten bei dünner Grundlage?»", '''
SCHWELLE = 0.75
REFUSAL = "I don't know based on the provided context."

retrieved = retrieve_chunks("How can I optimize my home Wi-Fi router placement?", top_k=3)
if not retrieved or retrieved[0]["similarity"] < SCHWELLE:   # BESTER Treffer, nicht der Mittelwert
    answer = REFUSAL                                         # deterministisch, ohne LLM-Aufruf

# Kalibrieren: beste Similarity bekannter positiver und negativer Fragen
positiv = ["How did Phantom Signal reset after early losses?"]
negativ = ["What is a good recipe for Swiss cheese fondue?"]
best = lambda q: retrieve_chunks(q, top_k=1)[0]["similarity"]
min_pos = min(best(q) for q in positiv)
max_neg = max(best(q) for q in negativ)
SCHWELLE = (min_pos + max_neg) / 2
print("trennbar:", max_neg < min_pos)
''', "Fallen: `mean()` statt `max()`; Schwelle von anderem Modell übernommen; zu wenige Kalibrierfragen → Fehlalarme.")

k("E Retrieval", "Proben-Fragen (W12 TODO 4)",
  "probe_queries, direct, paraphrase, german, out_of_scope, TOP_K",
  "«Schreiben Sie je eine Probe-Query.»", '''
probe_queries = {
    "direct": "How did Neon Assembly use communication protocols?",
    "paraphrase": "How did one squad stop players from talking over each other in tense rounds?",
    "german": "Wie hat Midnight Orbit die Kommunikation nach dem Trainerwechsel stabilisiert?",
    "out_of_scope": "How much prize money did Phantom Signal win in 2026?",
}
TOP_K = 3
for probe_type, query in probe_queries.items():
    print("=" * 80)
    print(f"{probe_type}: {query}")
    for item in retrieve_texts(query, TOP_K, faiss_index, chunk_records, embedding_model):
        print(f"- {item['chunk_id']} | similarity={item['similarity']:.3f}")
''', "Erkenntnis: Die Suche liefert **immer** Treffer; tiefe Similarity ≠ sicher irrelevant (**Similarity ≠ Relevanz**).")

k("E Retrieval", "UMAP-Plot der Treffer (W12 TODO 5)",
  "umap.UMAP, fit_transform, transform, metric cosine, plot_retrieval, scatter",
  "«Plotten Sie eine erfolgreiche und eine gescheiterte Probe.»", '''
import umap

reducer = umap.UMAP(n_neighbors=min(10, len(chunk_embeddings) - 1), metric="cosine")
projected_chunks = reducer.fit_transform(chunk_embeddings)       # 384 -> 2 Dimensionen
# plot_retrieval(query) ist im Original vorgegeben:
plot_retrieval(probe_queries["direct"], TOP_K)
plot_retrieval(probe_queries["out_of_scope"], TOP_K)
''', "Deutung: nahe im Bild ≠ relevant; Abstände in 2D sind verzerrt.")

# =============================================================== F Prompt und Antwort
k("F Prompt und Antwort", "Grounding-Prompt-Template (W11 TODO 3)",
  "PROMPT_TEMPLATE, Rolle, Aufgabe, Grounding, Verweigerungssatz, {context}, {question}, format",
  "«Schreiben Sie die Anweisung oberhalb von Context.»", '''
PROMPT_TEMPLATE = """
You are a tournament prep assistant for an esports coaching staff.
Give concise, practical advice for coaches. Focus on strategy: communication,
leadership and preparation.

Use only the context below. Do not use outside knowledge and do not invent details.
If the context is insufficient, answer exactly: I don't know based on the provided context.

Context:
{context}

Question:
{question}
"""
prompt = PROMPT_TEMPLATE.format(context="...", question="...")
''', "Fallen: Grounding-Satz fehlt (still); Verweigerungssatz nicht wörtlich (nicht zählbar); `{contex}` → `KeyError`.")

k("F Prompt und Antwort", "generate_answer: Retrieval + Prompt + Antwort mit Beleg (W11)",
  "generate_answer, join, chunk_text, format, responses.create, MODEL_NAME, return answer, retrieved, Tupel",
  "«Ergänzen Sie generate_answer.»", '''
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-6-luna")      # generatives Modell, NICHT EMBEDDING_MODEL


def generate_answer(question, top_k=3):
    retrieved = retrieve_chunks(question, top_k=top_k)                     # 1. Retrieval
    context = "\\n\\n".join(item["chunk_text"] for item in retrieved)       # 2. TEXTE, keine Vektoren
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)    # 3. Grounding
    response = client.responses.create(model=MODEL_NAME, input=prompt)    # 4. Generation
    return response.output_text, retrieved                                # 5. Antwort + Beleg


answer, used_chunks = generate_answer("What strategic changes helped Iron Tide recover from bad starts?")
''', "Fallen: `return answer` ohne `retrieved` (nicht nachprüfbar); `answer = generate_answer(...)` ohne Auspacken.")

k("F Prompt und Antwort", "Kontext mit Quellenangabe",
  "Quellenangabe, Kopfzeile, [chunk_id], titles, dates, Provenance, zitieren",
  "«Setzen Sie den Kontext so zusammen, dass das Modell zitieren kann.»", '''
# W11-Verbesserung / W12-Embeddings:
context = "\\n\\n".join(f"[{item['chunk_id']}]\\n{item['chunk_text']}" for item in retrieved)

# W12-Graph: Titel und Abstimmungsdatum je Quelle (hält Initiativen auseinander)
titles = {i["id"]: i["title"] for i in initiatives}
dates = {i["id"]: i["date"] for i in initiatives}
context = "\\n\\n".join(
    f"[{hit['chunk_id']}] {titles[hit['initiative']]} | Abstimmung {dates[hit['initiative']]}\\n{hit['text']}"
    for hit in hits
)
''', "Ohne Kopfzeile geht die **Quelle** beim `join` verloren → keine Zitate, Verwechslungen fallen nicht auf.")

k("F Prompt und Antwort", "answer_question mit Quellen-Regeln (W12 Graph)",
  "answer_question, instructions, input, No evidence found, Chunk-IDs, Quellen reichen nicht",
  "«Beantworten Sie die Frage nur aus den Treffern.»", '''
def answer_question(question, hits):
    if not hits:                                                     # kein Treffer -> gar nicht fragen
        return "No evidence found, so the question cannot be answered."
    context = "\\n\\n".join(
        f"[{hit['chunk_id']}] {titles[hit['initiative']]} | Abstimmung {dates[hit['initiative']]}\\n{hit['text']}"
        for hit in hits
    )
    response = openai_client.responses.create(
        model=openai_model,
        instructions=("Beantworte die Frage kurz auf Deutsch, nur mit den gelieferten Quellen. "
                      "Nenne die Chunk-IDs in eckigen Klammern. Halte die Initiativen anhand von Titel "
                      "und Abstimmungsdatum auseinander. Wenn die Quellen nicht reichen, sag das."),
        input=f"Frage: {question}\\n\\nQuellen:\\n{context}",
    )
    return response.output_text
''', "`instructions` = Regeln (wie System-Message), `input` = Frage + Quellen.")

k("F Prompt und Antwort", "System- und User-Message (W12 TODO 6b)",
  "messages, system, user, SYSTEM_PROMPT, answer_question, return answer, messages, retrieved",
  "«Bauen Sie messages und rufen Sie das Modell auf.»", '''
SYSTEM_PROMPT = """You are a careful esports analyst.
Answer only from the context in the user message.
If the context is insufficient, say: "I don't know based on the provided context."
Keep the answer concise and name the team reports you used."""


def answer_question(question, k=3):
    retrieved = retrieve_texts(question, k, faiss_index, chunk_records, embedding_model)
    context = "\\n\\n".join(f"[{item['chunk_id']}]\\n{item['chunk_text']}" for item in retrieved)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},                                  # Regeln
        {"role": "user", "content": f"Context:\\n{context}\\n\\nQuestion: {question}"},   # Kontext + Frage
    ]
    response = deepinfra_client.chat.completions.create(model=DEEPINFRA_MODEL, messages=messages, max_tokens=400)
    answer = response.choices[0].message.content
    return answer, messages, retrieved        # messages für die Folgefrage


answer, messages, used_chunks = answer_question("How did Midnight Orbit integrate their new initiator Finch?")
''', "Fallen: Rolle falsch geschrieben (`System`, `assistent`); Kontext in die System-Message statt in die User-Message.")

k("F Prompt und Antwort", "Folgefrage mit Verlauf + Kürzen (W12 TODO 6c, W10 Chat-Loop)",
  "append, assistant, user, Verlauf, zustandslos, stateless, Folgefrage, [:400], ..., Input-Tokens",
  "«Stellen Sie eine Folgefrage im selben Gespräch.»", '''
follow_up_question = "What exactly did the team agree to do when he called utility?"

messages.append({"role": "assistant", "content": answer})            # 1. eigene Antwort
messages.append({"role": "user", "content": follow_up_question})     # 2. Folgefrage
follow_up_response = deepinfra_client.chat.completions.create(
    model=DEEPINFRA_MODEL, messages=messages, max_tokens=400)         # 3. GANZER Verlauf
follow_up_answer = follow_up_response.choices[0].message.content

if len(follow_up_answer) > 400:                                       # 4. "..." nur wenn gekürzt
    final_answer = follow_up_answer[:400] + "..."
else:
    final_answer = follow_up_answer

print(len(messages), [m["role"] for m in messages])                   # 4 ['system','user','assistant','user']
''', "Fallen: Antwort als `user` angehängt; `messages = [...]` neu statt `append` (Verlauf weg); `\"...\"` immer angehängt.")

k("F Prompt und Antwort", "Vage Fragen umschreiben (W11 TODO 5)",
  "rewrite_query_if_vague, vague_patterns, lower, strip, rstrip, last_user_query, Query Rewriting",
  "«Verbessern Sie vage Nachfragen.»", '''
def rewrite_query_if_vague(query, last_user_query):
    vague_patterns = ["tell me more", "more", "what about that", "and this"]
    normalisiert = query.lower().strip().rstrip(".?!")      # nur zum Vergleichen
    if normalisiert in vague_patterns:
        return f"Provide more details about: {last_user_query}"
    return query                                            # Original unverändert
''', "Grenze: nur **exakte** Muster; unterstellt, dass sich die Nachfrage auf die letzte Frage bezieht.")

# =============================================================== G Knowledge Graph
k("G Knowledge Graph", "Graph aus Metadaten bauen",
  "networkx, nx.DiGraph, add_node, add_edge, kind, relation, voted_on, addresses, has_chunk",
  "«Bauen Sie den Graphen.»", '''
import networkx as nx

graph = nx.DiGraph()
for initiative in initiatives:
    initiative_node = "initiative:" + initiative["id"]
    date_node = "date:" + initiative["date"]
    graph.add_node(initiative_node, kind="initiative", date=initiative["date"])
    graph.add_node(date_node, kind="date")
    graph.add_edge(initiative_node, date_node, relation="voted_on")
    for topic in initiative["topics"]:
        topic_node = "topic:" + topic
        graph.add_node(topic_node, kind="topic")
        graph.add_edge(initiative_node, topic_node, relation="addresses")
for chunk in chunks:
    chunk_node = "chunk:" + chunk["chunk_id"]
    graph.add_node(chunk_node, kind="chunk")
    graph.add_edge("initiative:" + chunk["initiative"], chunk_node, relation="has_chunk")
print("Nodes:", graph.number_of_nodes(), "| Edges:", graph.number_of_edges())
''', "Alle Kanten zeigen **von der Initiative weg**.")

k("G Knowledge Graph", "Kanten folgen und graph_candidates",
  "predecessors, successors, graph.nodes[...]['date'], graph_candidates, date_from, date_to, JJJJ-MM-TT",
  "«Wählen Sie die Chunks zum Thema X im Zeitraum Y.» (TODO 1a/1b)", '''
print(list(graph.predecessors("date:2024-06-09")))      # Datum -> Initiativen (rückwärts)
print(list(graph.predecessors("topic:steuern")))        # Thema -> Initiativen (rückwärts)


def graph_candidates(topic, date_from="1900-01-01", date_to="2100-12-31"):
    chunk_ids = []
    for initiative_node in graph.predecessors("topic:" + topic):
        vote_date = graph.nodes[initiative_node]["date"]
        if date_from <= vote_date <= date_to:             # nur mit JJJJ-MM-TT korrekt
            for node in graph.successors(initiative_node):
                if node.startswith("chunk:"):
                    chunk_ids.append(node.replace("chunk:", ""))   # Präfix entfernen!
    return chunk_ids


allowed_ids = graph_candidates("gesundheit")                                   # TODO 1a
graph_hits = vector_search(question, allowed_chunk_ids=allowed_ids, k=6)
allowed_ids_2016 = graph_candidates("steuern", "2016-01-01", "2016-12-31")     # TODO 1b
graph_hits_2016 = vector_search(question_2016, allowed_chunk_ids=allowed_ids_2016, k=6)
''', "Fallen: `successors` beim Thema → leer; Präfix nicht entfernt → keine Treffer; Datum `TT.MM.JJJJ` → falsch (alles still).")

k("G Knowledge Graph", "Derselbe Filter ohne networkx (pandas)",
  "explode, isin, between, DataFrame(initiatives), Filter ohne Graph",
  "«Filtern Sie nach Thema und Jahr.» (falls networkx fehlt)", '''
df_ini = pd.DataFrame(initiatives).explode("topics")          # eine Zeile pro Thema
auswahl = df_ini[(df_ini["topics"] == "steuern") & df_ini["date"].between("2016-01-01", "2016-12-31")]
allowed_ids_2016 = [c["chunk_id"] for c in chunks if c["initiative"] in set(auswahl["id"])]
''', "Für **einen** Schritt ist der Graph nur ein Metadatenfilter; stark wird er bei Mehrschritt-Fragen.")

# =============================================================== H Evaluation
k("H Evaluation", "Eval-Fragen aus Chunks generieren (W12 TODO 2)",
  "QUESTION_PROMPT, random.seed, random.sample, eval_rows, Gold-Chunk, Referenzdatensatz",
  "«Schreiben Sie den Prompt, der aus einem Chunk eine Frage erzeugt.»", '''
import random

QUESTION_PROMPT = """Schreibe genau EINE kurze Frage auf Deutsch, die der folgende Text beantwortet.
Die Person, die die Frage liest, sieht den Text nicht. Nenne darum in der Frage den Namen
oder das Thema der Initiative (und das Jahr, wenn es im Text steht).
Gib nur die Frage zurück, ohne Einleitung, ohne Antwort und ohne Anführungszeichen.

Text:
{text}
"""

random.seed(7)                                   # reproduzierbare Stichprobe
sample_chunks = random.sample(chunks, 8)
eval_rows = []
for chunk in sample_chunks:
    generated_question = ask_openai(QUESTION_PROMPT.format(text=chunk["text"]))
    eval_rows.append({"question": generated_question, "chunk_id": chunk["chunk_id"],   # chunk_id = Gold
                      "initiative": chunk["initiative"]})
''', "Grenzen: nur **ein** Gold-Chunk pro Frage; Fragen übernehmen die Wörter des Chunks (zu leicht).")

k("H Evaluation", "hit@k und precision@k (W12 TODO 3)",
  "hit, precision, K, retrieved_chunk_ids, retrieved_initiatives, count, mean, results_table",
  "«Berechnen Sie hit@5 und precision@5.»", '''
K = 5
results = []
for row in eval_rows:
    hits = vector_search(row["question"], k=K)
    retrieved_chunk_ids = [hit["chunk_id"] for hit in hits]
    retrieved_initiatives = [hit["initiative"] for hit in hits]

    hit = row["chunk_id"] in retrieved_chunk_ids                            # Gold-CHUNK dabei?
    precision = retrieved_initiatives.count(row["initiative"]) / K          # durch K teilen

    results.append({"question": row["question"], "hit": hit, "precision": precision})

results_table = pd.DataFrame(results)
print("hit@5:", results_table["hit"].mean())            # True=1, False=0 -> Anteil
print("precision@5:", results_table["precision"].mean())
''', "Fallen: Initiative statt Chunk prüfen (hit zu gut); durch Anzahl relevanter teilen (= Recall).")

k("H Evaluation", "Query Rewrite und Vergleich (W12 TODO 4)",
  "REWRITE_PROMPT, rewritten, Vergleich, rewrite_table, vorher nachher",
  "«Schreiben Sie den Rewrite-Prompt und vergleichen Sie.»", '''
REWRITE_PROMPT = """Formuliere die folgende Frage in eine kurze deutsche Suchanfrage für ein
Archiv mit Abstimmungsbüchlein um. Nenne den Titel oder das Thema der Initiative, das
Abstimmungsjahr, wenn es bekannt ist, und die wichtigsten Fachbegriffe.
Gib nur die Suchanfrage zurück, ohne Erklärung.

Frage: {question}
"""

rewrite_results = []
for row in eval_rows:
    rewritten = ask_openai(REWRITE_PROMPT.format(question=row["question"]))
    hits = vector_search(rewritten, k=K)
    hit = row["chunk_id"] in [h["chunk_id"] for h in hits]
    precision = [h["initiative"] for h in hits].count(row["initiative"]) / K
    rewrite_results.append({"rewritten": rewritten, "hit": hit, "precision": precision})
rewrite_table = pd.DataFrame(rewrite_results)
print("Original:", results_table["hit"].mean(), "| Rewrite:", rewrite_table["hit"].mean())
''', "Fair vergleichen: gleiche Fragen, gleicher Gold-Chunk, gleiches K. Rewrite kann auch schaden.")

k("H Evaluation", "Precision@k und Recall@k mit einer Menge relevanter Chunks",
  "Recall, Precision, relevant, set, top-3, top-6, len(relevant)",
  "«Berechnen Sie Precision und Recall für k = 3 und 6.»", '''
relevant = {"P2024-p5-1", "K2024-p7-1", "U2024-p9-1", "F2026-p7-1"}   # bekannte relevante Chunks
hits = vector_search("Wie stimmten Nationalrat und Ständerat über die Initiativen zur Gesundheit ab?", k=6)
for k_ in (3, 6):
    gefunden = sum(h["chunk_id"] in relevant for h in hits[:k_])
    print(f"k={k_}: precision = {gefunden / k_:.2f} | recall = {gefunden / len(relevant):.2f}")
''', "Precision ÷ **k**, Recall ÷ **alle relevanten**. Recall kann mit grösserem k nie sinken.")

k("H Evaluation", "Antwort prüfen: Belegzitat, erfundene Zahlen, Verweigerungsquote (W11)",
  "Belegzitat, in, erfundene Zahlen, re.findall, Verweigerungsquote, strip, ==, REFUSAL",
  "«Steht das Zitat im Kontext?» / «Welche Zahlen sind erfunden?» / «Wie oft verweigert das System?»", '''
import re

zitat, kontext = "25 Ferientage", "Mitarbeitende haben Anspruch auf 25 Ferientage pro Jahr."
print(zitat.lower() in kontext.lower())                # kurz IN lang

antwort = "Die Firma zahlt 80 % und höchstens CHF 15'000."
zahlen_antwort = set(re.findall(r"\\d+", antwort.replace("'", "")))
zahlen_kontext = set(re.findall(r"\\d+", "80 % der Kosten, höchstens CHF 12'000".replace("'", "")))
print("erfunden:", zahlen_antwort - zahlen_kontext)    # {'15000'}

antworten = pd.Series(["I don't know based on the provided context.", "Iron Tide changed ..."])
print("Verweigerungsquote:", (antworten.str.strip() == REFUSAL).mean())
''', "Fallen: `in` vertauscht; Hochkommas nicht entfernt (12'000 → 12 und 000); `str.contains(\"know\")` statt `==`.")

k("H Evaluation", "Decision Model gegen menschliche Labels",
  "human_label, choice, Übereinstimmung, crosstab, confidence, Schwelle, Human-in-the-Loop, refusal",
  "«Wie gut stimmt das Modell mit den menschlichen Labels überein?»", '''
dec = pd.DataFrame({
    "human_label": ["SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"],
    "type": ["choice", "choice", "choice"],
    "choice": ["SUPPORTED", "CONTRADICTED", "SUPPORTED"],
    "confidence": [0.95, 0.96, 0.52],
})
dec = dec[dec["type"] == "choice"]                       # refusals zuerst weglassen
dec["gleich"] = dec["choice"] == dec["human_label"]
print("Übereinstimmung:", dec["gleich"].mean())
print(pd.crosstab(dec["human_label"], dec["choice"]))     # Zeilen = Mensch, Spalten = Modell
print("Mensch prüft:", dec.index[dec["confidence"] < 0.8].tolist())
''', "Strukturiertes Urteil, **keine Wahrheit**. Eine Schwelle fängt unsichere, aber nicht «sicher falsche» Urteile.")

k("H Evaluation", "Hybrid Search und Reranking",
  "Hybrid Search, keyword_score, ALPHA, kombiniert, Reranking, Cross-Encoder, ce_score, Kandidaten",
  "«Kombinieren Sie Vektor- und Stichwortsuche.» / «Sortieren Sie mit dem Cross-Encoder neu.»", '''
def keyword_score(frage, text):
    woerter = [w for w in re.findall(r"\\w+", frage.lower()) if len(w) >= 4]
    return sum(w in text.lower() for w in woerter) / len(woerter) if woerter else 0.0


frage = "Mit welchem Slogan wirbt das Komitee für AHVx13?"
scores = chunk_vectors @ embed_texts([frage], "RETRIEVAL_QUERY")[0]
ALPHA = 0.5
kombiniert = [ALPHA * s + (1 - ALPHA) * keyword_score(frage, c["text"]) for s, c in zip(scores, chunks)]

# Reranking: 10 Kandidaten holen, mit Cross-Encoder bewerten, Top 3 behalten
# from sentence_transformers import CrossEncoder
# reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
kandidaten = vector_search(frage, k=10)
# ce = reranker.predict([(frage, h["text"]) for h in kandidaten])
# top3 = [h for _, h in sorted(zip(ce, kandidaten), key=lambda x: -x[0])][:3]
''', "Reranking holt nichts zurück, was nicht unter den Kandidaten ist. Hybrid hilft bei exakten Namen/Nummern.")

# ------------------------------------------------------------- Notebook bauen
fehler = 0
for g, t, s, a, code, f in K:
    try:
        ast.parse(code)
    except SyntaxError as e:
        fehler += 1
        print("SYNTAX", t, e)
if fehler:
    raise SystemExit(f"{fehler} Syntaxfehler")

zellen = [new_markdown_cell("""# AP02 · Code-Sammlung W11 + W12 (ZHAW-Übungen, mit API-Keys)

**Alle Code-Muster, die in AP02 vorkommen können**, aus den vier ZHAW-Übungen `LLM-Intro`, `RAG-with-vector`,
`RAG-and-embeddings` und `RAG-graphs-and-eval`, mit den echten API-Aufrufen. Jede Zelle: Stichwörter für Ctrl+F,
typische Aufgabe, Code, typische Falle.

**Nachschlagewerk, nicht von oben nach unten ausführen.** Die API-Zellen brauchen Keys in einer `.env` und die
Variablen der jeweiligen Originalübung. Zum **Ausführen ohne Keys**: `03_W11_LLM_RAG/W11_Rezepte.ipynb` (W01–W17)
und `04_W12_RAG_Eval/W12_Rezepte.ipynb` (R01–R25). Fehler: `AP02_2_Fehler_TypB.md`, Theorie: `AP02_1_Theorie.md` (gleicher Ordner).

**In der Prüfung wird kein Modell aufgerufen.** API-Code kommt dort vor allem in Teil B (Fehler finden) und als
vorgegebener Code, den du lesen und ergänzen musst.
""")]
tabelle = "| Nr. | Gruppe | Code-Muster | Stichwörter |\n|---|---|---|---|\n"
for i, (g, t, s, *_r) in enumerate(K, 1):
    tabelle += f"| K{i:02d} | {g[0]} | {t} | {s} |\n"
zellen.append(new_markdown_cell("## Übersicht\n\n" + tabelle))

gruppe_vorher = None
for i, (g, t, s, a, code, f) in enumerate(K, 1):
    if g != gruppe_vorher:
        zellen.append(new_markdown_cell(f"---\n# {g}"))
        gruppe_vorher = g
    zellen.append(new_markdown_cell(f"## K{i:02d} · {t}\n\n**Stichwörter:** {s}\n\n**Typische Aufgabe:** {a}"))
    zellen.append(new_code_cell(code))
    zellen.append(new_markdown_cell("**Falle / Hinweis:** " + f if not f.startswith("|") else "**Fallen:**\n\n" + f))

nb = new_notebook(cells=zellen)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbformat.write(nb, ZIEL)
print(len(K), "Code-Muster ->", ZIEL.name)
