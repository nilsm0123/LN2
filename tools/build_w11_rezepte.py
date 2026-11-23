"""Baut 03_W11_LLM_RAG/W11_Rezepte.ipynb: Code-Rezepte zu Woche 11 (LLM-Vergleich und RAG).

Jedes Rezept ist für sich lauffähig (nur das Setup ausführen) und hat Stichwörter für die
Suche mit Ctrl+F. Aufruf: python tools/build_w11_rezepte.py
"""
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ORDNER = Path(__file__).resolve().parents[1] / "03_W11_LLM_RAG"
KERNEL = os.environ.get("LN2_KERNEL", "python3")

SETUP = '''
# Benötigte Bibliotheken importieren.
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Datenordner der Offline-Übungen.
DATA = Path.cwd() / "Uebungen_offline" / "data"
if not (DATA / "chunks.csv").exists():
    DATA = Path.cwd() / "data"
DOKUMENTE = DATA / "dokumente"

df_chunks = pd.read_csv(DATA / "chunks.csv")
df_fragen = pd.read_csv(DATA / "fragen.csv")
df_retrieval = pd.read_csv(DATA / "retrieval.csv")
df_antworten = pd.read_csv(DATA / "antworten.csv")
df_modelle = pd.read_csv(DATA / "modellvergleich_w11.csv")
df_decisions = pd.read_csv(DATA / "decisions.csv")
df_emb_chunks = pd.read_csv(DATA / "embeddings_chunks.csv")
df_emb_fragen = pd.read_csv(DATA / "embeddings_fragen.csv")
DIMS = [c for c in df_emb_chunks.columns if c.startswith("d")]
VERWEIGERUNG = json.loads((DATA / "themen.json").read_text(encoding="utf-8"))["verweigerungssatz"]

pd.set_option("display.width", 120)
pd.set_option("display.max_colwidth", 60)
print(df_chunks.shape, df_fragen.shape, df_retrieval.shape, df_emb_chunks.shape)
'''.strip()

R = []


def rezept(titel, stichw, aufgabe, code, hinweis="", lesen=False):
    R.append((titel, stichw, aufgabe, code.strip(), hinweis.strip(), lesen))


# ------------------------------------------------------------- A Chunking
rezept("Dokumente einlesen (Text, PDF)", "Dokument lesen, read_text, pypdf, PdfReader, extract_text, Seiten, encoding",
"«Lesen Sie die Dokumente in `data` ein.»", '''
# Textdateien (md, txt): encoding angeben, sonst gehen Umlaute kaputt.
dokumente = [{"quelle": p.name, "text": p.read_text(encoding="utf-8")}
             for p in sorted(DOKUMENTE.glob("*.md"))]
print([(d["quelle"], len(d["text"])) for d in dokumente])

# PDF: alle Seiten lesen und verbinden (so in der Original-Übung).
#   from pypdf import PdfReader
#   def pdf_text(pfad):
#       reader = PdfReader(str(pfad))
#       return "\\n".join(seite.extract_text() or "" for seite in reader.pages).strip()
# «or ""» ist nötig, weil extract_text() bei einer leeren Seite None liefert.
''')

rezept("In Chunks zerlegen", "Chunking, chunk_size, chunk_overlap, RecursiveCharacterTextSplitter, split_text, Überlappung, chunk_id",
"«Wählen Sie CHUNK_SIZE und CHUNK_OVERLAP und begründen Sie.» (TODO 1)", '''
from langchain_text_splitters import RecursiveCharacterTextSplitter

dokumente = [{"quelle": p.name, "text": p.read_text(encoding="utf-8")}
             for p in sorted(DOKUMENTE.glob("*.md"))]

CHUNK_SIZE = 800        # etwa ein Artikel: eine abgeschlossene Regel
CHUNK_OVERLAP = 150     # rund 19 %: ein Satz an der Schnittstelle bleibt ganz

splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

zeilen = []
for doc in dokumente:
    for i, chunk in enumerate(splitter.split_text(doc["text"])):
        zeilen.append({"quelle": doc["quelle"], "chunk_id": f"{doc['quelle']}_chunk_{i}",
                       "chunk_text": chunk})
df_c = pd.DataFrame(zeilen)
print("Chunks:", len(df_c))
print(df_c["quelle"].value_counts().sort_index())

# Varianten vergleichen, um die Wahl zu begründen.
for cs, co in [(400, 50), (800, 150), (1200, 200)]:
    sp = RecursiveCharacterTextSplitter(chunk_size=cs, chunk_overlap=co)
    laengen = [len(c) for d in dokumente for c in sp.split_text(d["text"])]
    print(f"cs={cs:5d} co={co:4d}  Chunks={len(laengen):3d}  median={int(np.median(laengen)):5d}")
''', "**Begründung im Prüfungsstil:** Zu klein = ein Chunk enthält nur den halben Gedanken, dem Modell fehlt Kontext. Zu gross = viel unpassender Text im Prompt, mehr Tokens, Information in der Mitte wird weniger zuverlässig genutzt. Überlappung 10–20 %, immer kleiner als die Chunk-Grösse.")

# ------------------------------------------------------------ B Embeddings
rezept("Cosine-Similarity: Formel und Abkürzung", "Cosine, Similarity, Ähnlichkeit, Skalarprodukt, np.dot, norm, normieren, normalize_L2, IndexFlatIP",
"«Berechnen Sie die Ähnlichkeit zwischen Frage und Chunk.»", '''
f1 = df_emb_fragen.loc[df_emb_fragen["frage_id"] == "F1", DIMS].to_numpy()[0]
c02 = df_emb_chunks.loc[df_emb_chunks["chunk_id"] == "C02", DIMS].to_numpy()[0]

# Formel: Skalarprodukt geteilt durch das Produkt der Längen.
def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

print("Cosine:", round(cosine(f1, c02), 4))

# Abkürzung: Sind beide Vektoren auf Länge 1, genügt das Skalarprodukt.
print("Länge 1?", np.allclose(np.linalg.norm(df_emb_chunks[DIMS].to_numpy(), axis=1), 1))
print("Skalarprodukt:", round(float(np.dot(f1, c02)), 4))

# Selbst normieren, falls die Vektoren nicht Länge 1 haben:
E = df_emb_chunks[DIMS].to_numpy()
E_norm = E / np.linalg.norm(E, axis=1, keepdims=True)   # keepdims: Spaltenvektor zum Teilen
''', "**Falle (Teil B):** Skalarprodukt ohne Normieren verwenden. **Erkennbar an:** ein Wert über 1. In der Original-Übung erledigt `faiss.normalize_L2(vektoren)` das Normieren, und der Index heisst darum `IndexFlatIP` («inner product»).")

rezept("Ähnlichkeit zu allen Chunks und Top-k", "Top-k, top_k, argsort, Retrieval, suche, Matrixmultiplikation, ähnlichste Chunks, Rang",
"«Geben Sie die drei ähnlichsten Abschnitte aus.» (TODO 2)", '''
E = df_emb_chunks[DIMS].to_numpy()
CHUNK_IDS = df_emb_chunks["chunk_id"].tolist()


def suche(frage_id, top_k=3):
    q = df_emb_fragen.loc[df_emb_fragen["frage_id"] == frage_id, DIMS].to_numpy()[0]
    sim = E @ q                                  # alle Ähnlichkeiten in einem Schritt
    treffer = pd.DataFrame({"chunk_id": CHUNK_IDS, "similarity": sim.round(4)})
    treffer = treffer.sort_values("similarity", ascending=False).head(top_k).reset_index(drop=True)
    treffer.insert(0, "rang", range(1, len(treffer) + 1))
    return treffer.merge(df_chunks[["chunk_id", "quelle", "abschnitt"]], on="chunk_id")


print(suche("F5").to_string(index=False))

# Variante mit numpy statt pandas (wie in der Original-Übung):
q = df_emb_fragen.loc[df_emb_fragen["frage_id"] == "F5", DIMS].to_numpy()[0]
sim = E @ q
for i in np.argsort(-sim)[:3]:                   # Minus = absteigend
    print(CHUNK_IDS[i], round(float(sim[i]), 4))
''', "**Fallen (Teil B):** `np.argsort(sim)` ohne Minus liefert die **unähnlichsten** Chunks; `sort_values()` ohne `ascending=False` ebenso. **Merksatz:** Hohe Ähnlichkeit heisst «gleiches Thema», nicht «enthält die Antwort».")

rezept("Ähnlichkeitsmatrix für alle Fragen", "alle Fragen, Matrix, Q @ E.T, Ähnlichkeitsmatrix, Heatmap-Tabelle",
"«Welche Frage trifft welchen Abschnitt?»", '''
E = df_emb_chunks[DIMS].to_numpy()
Q = df_emb_fragen[DIMS].to_numpy()

# Eine Zeile je Frage, eine Spalte je Chunk.
S = Q @ E.T
matrix = pd.DataFrame(S.round(2), index=df_emb_fragen["frage_id"], columns=df_emb_chunks["chunk_id"])
print(matrix.iloc[:5, :8])

# Lang statt breit: eine Zeile je Paar (gut zum Filtern und Sortieren).
lang = matrix.stack().rename("similarity").reset_index()
lang.columns = ["frage_id", "chunk_id", "similarity"]
print(lang.sort_values("similarity", ascending=False).head(3).to_string(index=False))
''')

# --------------------------------------------------- C Retrieval bewerten
rezept("Hit Rate / Recall@k gegen Gold-Chunks", "Hit Rate, Recall@k, Gold-Chunk, gold_chunk_ids, Treffer, Retrieval bewerten, Rang des Gold-Chunks",
"«Steht der richtige Abschnitt unter den ersten k Treffern?»", '''
beantwortbar = df_fragen[df_fragen["typ"] == "beantwortbar"]

zeilen = []
for _, z in beantwortbar.iterrows():
    top = df_retrieval[(df_retrieval["frage_id"] == z["frage_id"])
                       & (df_retrieval["rang"] <= 3)]["chunk_id"].tolist()
    zeilen.append({"frage_id": z["frage_id"], "gold": z["gold_chunk_ids"],
                   "getroffen": z["gold_chunk_ids"] in top})
df_hit = pd.DataFrame(zeilen)
print("Hit Rate bei k=3:", round(df_hit["getroffen"].mean(), 3))

# Auf welchem Rang steht der Gold-Chunk?
d = df_retrieval.merge(df_fragen, on="frage_id")
gold = d[(d["typ"] == "beantwortbar") & (d["chunk_id"] == d["gold_chunk_ids"])]
print(gold[["frage_id", "chunk_id", "rang", "similarity"]].to_string(index=False))
''', "**Was die Kennzahl misst:** nur die **Suche**, nicht die Antwort. Tiefe Hit Rate → an Chunking, Embedding-Modell oder `top_k` arbeiten; ein besserer Prompt hilft nicht. Hohe Hit Rate heisst nicht, dass die Antworten stimmen.")

rezept("Schwelle für «Ich weiss es nicht»", "Schwelle, Threshold, verweigern, refusal, I don't know, max similarity, keine Antwort",
"«Wie verhindern Sie, dass das System bei dünner Grundlage antwortet?» (TODO 4)", '''
SCHWELLE = 0.75

# Höchste Ähnlichkeit je Frage: entscheidend ist der BESTE Treffer, nicht der Mittelwert.
best = df_retrieval.groupby("frage_id", as_index=False)["similarity"].max()
d = df_fragen.merge(best, on="frage_id")
d["antwortet"] = d["similarity"] >= SCHWELLE
print(d[["frage_id", "typ", "similarity", "antwortet"]].to_string(index=False))

# So steht die Verweigerung im Code (vor dem Modellaufruf):
treffer = df_retrieval[(df_retrieval["frage_id"] == "F6") & (df_retrieval["rang"] <= 3)]
if treffer.empty or treffer["similarity"].max() < SCHWELLE:
    antwort = VERWEIGERUNG
else:
    antwort = "<Modellaufruf>"
print("\\nF6 ->", antwort)
''', "**Zwei Gründe, warum die Schwelle allein nicht genügt:** Sie ist ein Erfahrungswert und gilt nur für diese Daten und dieses Embedding-Modell. Und eine Frage, deren Antwort **fast** in den Unterlagen steht, erhält eine hohe Ähnlichkeit. Darum zusätzlich die Anweisung im Prompt. **Falle (Teil B):** `mean()` statt `max()`.")

# ------------------------------------------------------------ D Grounding
rezept("Kontext mit Quellenangabe zusammensetzen", "Kontext, context, Grounding, Quellenangabe, provenance, Kopfzeile, join, abgerufene Chunks",
"«Setzen Sie den Kontext für den Prompt zusammen.»", '''
def kontext_bauen(frage_id, top_k=3):
    treffer = (df_retrieval[(df_retrieval["frage_id"] == frage_id) & (df_retrieval["rang"] <= top_k)]
               .merge(df_chunks, on="chunk_id"))
    teile = [f"[{z['chunk_id']} | {z['quelle']} | {z['abschnitt']}]\\n{z['text']}"
             for _, z in treffer.iterrows()]
    return "\\n\\n".join(teile)


print(kontext_bauen("F4")[:400])

# Ohne Quellenangabe (wie in der Original-Übung), wenn die Aufgabe nur den Text verlangt:
# context = "\\n\\n".join(treffer["text"])
''', "**Falle (Teil B):** Kontext aus **allen** Chunks statt aus den abgerufenen (`df_chunks[\"text\"]` statt der Treffer) — dann ist das Retrieval wirkungslos. **Erkennbar an:** Die Ausgabe nennt mehr Abschnitte als `top_k`. Zweite Falle: Filter `rang <= top_k` vergessen, wenn die Datei mehr Ränge enthält.")

rezept("Grounding-Prompt bauen und füllen", "Prompt, PROMPT_TEMPLATE, format, Platzhalter, nur Kontext, Verweigerungssatz, Rolle, kein eigenes Wissen",
"«Schreiben Sie die Anweisung oberhalb von Context.» (TODO 3)", '''
PROMPT_TEMPLATE = """
Du bist der HR-Assistent der AlpenTech AG und beantwortest Fragen von Mitarbeitenden zu den
internen Reglementen. Antworte auf Deutsch, kurz und sachlich.

Verwende ausschliesslich den Kontext unten. Verwende kein eigenes Wissen und erfinde keine
Angaben. Gib zu jeder Aussage die chunk_id des Abschnitts an, auf den sie sich stützt.
Reicht der Kontext für die Frage nicht aus, antworte genau mit diesem Satz:
Das steht nicht in den bereitgestellten Unterlagen.

Kontext:
{kontext}

Frage:
{frage}
"""

treffer = df_retrieval[(df_retrieval["frage_id"] == "F4") & (df_retrieval["rang"] <= 3)]
kontext = "\\n\\n".join(treffer.merge(df_chunks, on="chunk_id")["text"])
frage = df_fragen.loc[df_fragen["frage_id"] == "F4", "frage"].iloc[0]

prompt = PROMPT_TEMPLATE.format(kontext=kontext, frage=frage)
print(prompt[:260])
''', """**Vier Teile, die in die Anweisung gehören:** Rolle und Zielgruppe · Aufgabe, Sprache, Länge · nur den Kontext verwenden, kein eigenes Wissen · bei dünner Grundlage **wörtlich** den vorgegebenen Satz.

**Checkliste Prompt-Fehler (Teil B):** (1) «ergänze aus deinem Wissen» hebt das Grounding auf; (2) Verweigerungssatz fehlt oder ist nicht wörtlich vorgegeben (dann nicht zählbar); (3) Platzhalter fehlt oder heisst anders → `KeyError`; (4) geschweifte Klammern im übrigen Text nicht verdoppelt (`{{`); (5) Sprache oder Länge widerspricht der Aufgabe.""")

# ---------------------------------------------------- E Antworten pruefen
rezept("Verweigerungsquote zählen", "Verweigerung, refusal rate, Quote, == VERWEIGERUNG, verweigert, I don't know zählen",
"«Wie oft verweigert das System?»", '''
d = df_antworten.merge(df_fragen[["frage_id", "typ"]], on="frage_id")

# Genauer Vergleich, weil der Satz im Prompt wörtlich vorgegeben ist.
d["verweigert"] = d["antwort"] == VERWEIGERUNG
print(d.groupby("variante")["verweigert"].agg(["sum", "mean"]).round(3))

# Verhält sich das System richtig? Soll-Ist-Vergleich.
d["soll_verweigern"] = d["typ"].isin(["luecke", "vage", "ausserhalb"])
d["richtig"] = d["verweigert"] == d["soll_verweigern"]
print("\\n", d.groupby("variante")["richtig"].mean().round(3).to_string())
''', "**Falle (Teil B):** `str.contains(\"nicht\")` statt `==`: zählt auch «nicht möglich» und «nicht übernommen» als Verweigerung. **Achtung:** Diese Kennzahl misst nur das **Verhalten**, nicht den Inhalt der Antwort.")

rezept("Belegzitat im Kontext prüfen", "Beleg, evidence, Zitat, wörtlich, in, apply, axis=1, Halluzination prüfen, gefunden",
"«Prüfen Sie, ob das Zitat wörtlich im Kontext steht.»", '''
# Kontext je Frage aus den ersten drei Treffern.
kontexte = {}
for frage_id in df_fragen["frage_id"]:
    ids = df_retrieval[(df_retrieval["frage_id"] == frage_id) & (df_retrieval["rang"] <= 3)]["chunk_id"]
    kontexte[frage_id] = " ".join(df_chunks.set_index("chunk_id").loc[ids, "text"])

d = df_antworten[df_antworten["beleg"].notna()].copy()

# Gesucht (Zitat) in Durchsucht (Kontext).
d["gefunden"] = d.apply(lambda z: z["beleg"] in kontexte[z["frage_id"]], axis=1)
print(d.groupby("variante")["gefunden"].agg(["count", "sum", "mean"]).round(3))
print(d.loc[~d["gefunden"], ["frage_id", "variante", "beleg"]].head(3).to_string(index=False))

# Aus welchem Chunk stammt das Zitat? (Verwechslungen aufdecken)
def quelle_des_belegs(beleg):
    passend = df_chunks[df_chunks["text"].str.contains(re.escape(str(beleg)), regex=True)]
    return passend["chunk_id"].tolist()

print("\\nBeleg stammt aus:", quelle_des_belegs(d["beleg"].iloc[0]))
''', "**Falle (Teil B):** `kontext in beleg` (Richtung vertauscht) → alles `False`. **Grenze (Teil A):** Ein gefundenes Zitat belegt nur den Wortlaut, nicht dass es die Antwort stützt oder aus dem richtigen Abschnitt stammt. `re.escape()` ist nötig, weil der Beleg Sonderzeichen enthalten kann.")

rezept("Erfundene Zahlen finden", "Zahlen, Halluzination, erfunden, re.findall, Mengen, difference, Zahlencheck, Hochkomma",
"«Finden Sie Angaben, die nicht im Kontext stehen.»", '''
kontexte, fragen = {}, {}
for _, z in df_fragen.iterrows():
    ids = df_retrieval[(df_retrieval["frage_id"] == z["frage_id"]) & (df_retrieval["rang"] <= 3)]["chunk_id"]
    kontexte[z["frage_id"]] = " ".join(df_chunks.set_index("chunk_id").loc[ids, "text"])
    fragen[z["frage_id"]] = z["frage"]


def zahlen(text):
    # Hochkommas entfernen (12'000 -> 12000), dann ganze Zahlen suchen.
    return set(re.findall(r"\\b\\d+\\b", str(text).replace("'", "")))


d = df_antworten.copy()
# Zahlen der Frage abziehen, sonst Fehlalarm (die Frage nennt «52 Jahren»).
d["erfunden"] = d.apply(
    lambda z: sorted(zahlen(z["antwort"]) - zahlen(kontexte[z["frage_id"]]) - zahlen(fragen[z["frage_id"]]),
                     key=int), axis=1)
print(d[d["erfunden"].str.len() > 0][["frage_id", "variante", "erfunden"]].to_string(index=False))
''', "**Grenze (Teil A):** Die Prüfung findet nur Zahlen, die **gar nicht** im Kontext stehen. Eine Zahl aus dem **falschen Teil** des Kontexts (z.B. 100 Prozent von den Fachkursen statt 80 Prozent beim CAS) bleibt unentdeckt; die findet nur die Belegprüfung oder ein Mensch.")

rezept("Vage Fragen umformulieren", "vage, Tell me more, Erzähl mir mehr, umformulieren, rewrite, letzte Frage, Verlauf, Follow-up",
"«Verbessern Sie vage Nachfragen.» (TODO 5)", '''
def umformulieren(frage, letzte_frage):
    vage_muster = ["erzähl mir mehr", "mehr", "und das", "wie meinst du das",
                   "tell me more", "more", "and this"]
    normalisiert = frage.lower().strip().rstrip(".?!")
    if normalisiert in vage_muster:
        return f"Mehr Details zu: {letzte_frage}"
    return frage


letzte = "Wie viel zahlt die Firma an ein CAS?"
for f in ["Erzähl mir mehr.", "Und das?", "Wie viele Ferientage habe ich?"]:
    print(repr(f), "->", repr(umformulieren(f, letzte)))

# Wirkung messen: F7 ist die vage Frage, F9 die umformulierte.
best = df_retrieval.groupby("frage_id")["similarity"].max()
print("\\nF7 (vage):", best["F7"], "| F9 (umformuliert):", best["F9"])
''', "**Grenze (gehört in die Antwort):** Der Vergleich prüft auf **genaue** Übereinstimmung mit einer kurzen Liste; «Erzähl mir ein bisschen mehr» fällt durch. `any(m in normalisiert for m in muster)` ist robuster, erzeugt aber Fehlalarme. Und «mehr zum letzten Thema» ist eine Vermutung: bei einem Themenwechsel falsch.")

# ------------------------------------------------- F Modelle und Decisions
rezept("Modelle vergleichen (mit und ohne Quelle)", "Modellvergleich, Anbieter, mit Quelle, ohne Quelle, pivot, korrekt, Grounding wirkt, Benchmark",
"«Vergleichen Sie die Antworten der Anbieter.» (LLM-Intro, Abschnitte A und B)", '''
print(df_modelle.groupby("variante")["korrekt"].agg(["sum", "count", "mean"]).round(3))
print()
print(df_modelle.pivot(index="anbieter", columns="variante", values="korrekt"))
print()
print(df_modelle.groupby("anbieter")["sekunden"].mean().round(2).sort_values().to_string())
''', """**Kernaussage:** Interne Reglemente kamen in keinem Training vor, also kann **kein** Modell die Frage aus seinen Gewichten beantworten, auch kein grösseres. Was hilft, ist die richtige Information zur Antwortzeit (Grounding), nicht ein besseres Modell.

**Darum sagt ein Benchmark-Rang nichts** darüber, ob ein Modell **unsere** Quellen kennt oder ob es zugibt, etwas nicht zu wissen. **Weitere Kriterien für die Modellwahl:** wo die Daten bearbeitet werden (bei HR-Daten entscheidend), Kosten, Zugang (nur API / offene Gewichte / vollständig offen), Lizenz, Stabilität der Version, offengelegte Werte.""")

rezept("Decisions: Wahrscheinlichkeiten und Schwellen", "Decisions, predicate, probability, refusal, Schwelle, kalibriert, Decision Model, unsicher, 0.5",
"«Lesen und beurteilen Sie die Wahrscheinlichkeiten.» (LLM-Intro, Decisions)", '''
d = df_decisions.copy()

# refusal zuerst abfangen: dort gibt es keine Wahrscheinlichkeit.
d["entscheid"] = np.where(d["type"] == "refusal", "keine Antwort",
                          np.where(d["probability"] >= 0.5, "ja", "nein"))

# Dreistufig: automatisch ja / automatisch nein / durch eine Person prüfen.
d["vorgehen"] = np.where(d["type"] == "refusal", "manuell",
                 np.where(d["probability"] >= 0.9, "automatisch ja",
                  np.where(d["probability"] <= 0.1, "automatisch nein", "manuell")))
print(d[["name", "type", "probability", "entscheid", "vorgehen"]].to_string(index=False))
''', """**Unterschied zum generativen Modell:** Es schreibt seine Unsicherheit als Text («ich bin ziemlich sicher»), und diese Angabe ist **nicht kalibriert**. Das Decision Model vergibt eine Wahrscheinlichkeit über eine **feste Menge erlaubter Antworten**: damit lassen sich Schwellen setzen, es ist schnell und braucht für neue Fragen kein Nachtrainieren.

**Fallen (Teil B):** `probability` beim Typ `refusal` lesen (ist leer); nur mit 0.5 arbeiten, statt einen unsicheren Bereich an Personen zu geben. Eine Wahrscheinlichkeit bleibt eine Schätzung und ist am Text zu prüfen.""")

rezept("Vier API-Aufrufe im Vergleich (nur lesen)", "API, Gemini, OpenAI, DeepInfra, Anthropic, base_url, Ollama, generate_content, responses.create, chat.completions, messages.create, blocks, Decisions API, requests.post",
"In der Prüfung wird **kein** Modell aufgerufen. Das Muster musst du lesen und Fehler darin erkennen können.", '''
# Google Gemini: Prompt als contents, Text in response.text
client = genai.Client(api_key=google_api_key)
response = client.models.generate_content(model=google_model, contents=prompt)
antwort = response.text

# OpenAI (Responses API): Prompt als input, Text in response.output_text
client = OpenAI(api_key=openai_api_key)
response = client.responses.create(model=openai_model, input=prompt)
antwort = response.output_text

# DeepInfra und Ollama: gleiche Bibliothek, andere base_url
client = OpenAI(api_key=deepinfra_api_key, base_url="https://api.deepinfra.com/v1/openai")
# lokal:  OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
response = client.chat.completions.create(
    model=deepinfra_model, messages=[{"role": "user", "content": prompt}])
antwort = response.choices[0].message.content

# Anthropic: Antwort besteht aus Blöcken; nur die Textblöcke behalten
client = anthropic.Anthropic(api_key=anthropic_api_key)
response = client.messages.create(model=anthropic_model, max_tokens=4096,
                                  messages=[{"role": "user", "content": prompt}])
antwort = "\\n".join(b.text for b in response.content if b.type == "text")

# OpenAI Decisions: Wahrscheinlichkeit je Predicate, ohne SDK
response = requests.post(
    "https://api.openai.com/v1/decisions",
    headers={"Authorization": f"Bearer {openai_api_key}"},
    timeout=60,
    json={"model": "gpt-6-luna", "input": source_text, "questions": decision_questions},
)
response.raise_for_status()
antworten = response.json()["answers"]        # je Frage: name, type, probability

# Embeddings (RAG-Übung): ein Vektor je Chunk, in Stapeln
response = embedding_client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
vektoren = np.array([item.embedding for item in response.data], dtype="float32")
faiss.normalize_L2(vektoren)
index = faiss.IndexFlatIP(vektoren.shape[1])
index.add(vektoren)
scores, indices = index.search(query_vector, k)
''', "**Was in jedem Aufruf gleich ist:** Client erstellen, Prompt senden, Text zurückgeben. **Worauf Teil B zielt:** vertauschte Parameter (`contents` / `input` / `messages`), falsches Ausgabefeld (`output_text` / `choices[0].message.content` / Blöcke), Key im Code statt aus `.env`, `base_url` vergessen, `max_tokens` zu klein (Antwort bricht ab, JSON wird ungültig), `normalize_L2` vergessen.", lesen=True)

rezept("Plain LLM, RAG oder Fine-tuning?", "Entscheidung, RAG, Fine-tuning, Plain LLM, wann RAG, Grounding nötig, Auswahl",
"«Welche Option passt zu diesem Vorhaben?» (Konzeptfrage)", '''
tabelle = pd.DataFrame([
    {"Option": "Plain LLM", "passt für": "Entwürfe, Umformulieren, Zusammenfassen eines mitgegebenen Texts",
     "Stärke": "schnell, flexibel, kein Aufbau",
     "Grenze": "veraltet, erfindet, kennt interne Daten nicht"},
    {"Option": "RAG", "passt für": "Antworten müssen auf aktuellen oder freigegebenen Quellen beruhen",
     "Stärke": "aktuell, interne Daten, Quellenangabe möglich",
     "Grenze": "hängt an Quellen-, Retrieval- und Prompt-Qualität"},
    {"Option": "Fine-tuning", "passt für": "immer gleiches Format oder gleicher Stil, grosse Menge",
     "Stärke": "stabiles Verhalten",
     "Grenze": "teuer, löst Aktualität und Zugriffsrechte NICHT"},
])
print(tabelle.to_string(index=False))
''', "**Merksatz:** RAG ändert das **Wissen zur Antwortzeit**, Fine-tuning das **Verhalten**. Eine Frage nach dem internen Reglement ist immer RAG, nie Fine-tuning. Vor dem Fine-tuning zuerst einen Prompt mit JSON Schema (Woche 10) messen.")

# ------------------------------------------------------------- Notebook bauen
zellen = [new_markdown_cell("""# Woche 11 · Code-Rezepte: LLM-Vergleich und RAG

**Zum Nachschlagen in der Prüfung.** Jedes Rezept ist für sich lauffähig (nur das Setup ausführen) und zeigt die
typische Aufgabenstellung, den Code, Varianten und die typische Falle.

**So findest du das richtige Rezept:** Ctrl+F mit einem Wort aus der Aufgabe (z.B. `Chunk`, `Cosine`, `Top-k`,
`Schwelle`, `Kontext`, `Beleg`, `Verweigerung`, `Decisions`). Danach: Zelle kopieren, **Namen anpassen**, ausführen,
Ergebnis auf Plausibilität prüfen.

Die Rezepte verwenden die HR-Daten aus `Uebungen_offline/data`. Entsprechungen zu den Original-Übungen:

| Hier | In der Original-Übung (`Original_ZHAW/`) |
|---|---|
| `df_chunks`, `chunk_id`, `text` | `chunk_records`, `chunk_id`, `chunk_text` |
| `df_emb_chunks` (10 Spalten) | `chunk_embeddings` (1536 Spalten, über die API) |
| `suche(frage_id, top_k)` | `retrieve_chunks(query, top_k)` mit FAISS |
| `kontext_bauen()` + `PROMPT_TEMPLATE` | `generate_answer()` mit `PROMPT_TEMPLATE` |
| `VERWEIGERUNG` | `I don't know based on the provided context.` |
| `umformulieren()` | `rewrite_query_if_vague()` |
""")]

inhalt = "| Nr. | Rezept | Stichwörter |\n|---|---|---|\n"
for i, (t, s, *_rest) in enumerate(R, 1):
    inhalt += f"| W{i:02d} | {t} | {s} |\n"
zellen.append(new_markdown_cell("## Übersicht\n\n" + inhalt))
zellen.append(new_markdown_cell("## Setup"))
zellen.append(new_code_cell(SETUP))

for i, (t, s, aufg, code, hinweis, lesen) in enumerate(R, 1):
    kopf = f"---\n## W{i:02d} · {t}\n\n**Stichwörter:** {s}\n\n**Typische Aufgabe:** {aufg}"
    if lesen:
        kopf += f"\n\n```python\n{code}\n```"
    zellen.append(new_markdown_cell(kopf))
    if not lesen:
        zellen.append(new_code_cell(code))
    if hinweis:
        zellen.append(new_markdown_cell(hinweis))

nb = new_notebook(cells=zellen)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": KERNEL}
NotebookClient(nb, timeout=300, kernel_name=KERNEL,
               resources={"metadata": {"path": str(ORDNER)}}).execute()
nb.metadata["kernelspec"]["name"] = "python3"
nbformat.write(nb, ORDNER / "W11_Rezepte.ipynb")
print(len(R), "Rezepte geschrieben")
