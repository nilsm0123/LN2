# AP02 · Alles in einem Dokument (Woche 11 + 12)

**Suchen:** Ctrl+F. Die Teile sind nach Wichtigkeit geordnet, der **erste Treffer ist meist der beste**.
`AP02_Alles.ipynb` und `AP02_Alles.md` haben **denselben Inhalt**: Notebook zum Ausführen, md zum schnellen Suchen.

| Teil | Inhalt | Hilft bei |
|---|---|---|
| **TEIL 1** | Musterlösungen: eigene Probeprüfungen P1 «Esports» und P3 «Graph & Eval» (keine offizielle vorhanden) | zuerst hier schauen |
| **TEIL 2** | Theorie mit Musterantworten | Teil A (Konzeptfragen) |
| **TEIL 3** | Fehlerkatalog: Symptom → Fehler | Teil B (Fehler finden) |
| **TEIL 4** | Code: W01–W17 und V01–V25 (ausführen), K01–K41 (API-Code, nur lesen) | Teil C (Code ergänzen) |
| **TEIL 5** | ZHAW-Übungen mit Lösungen: alle TODOs der 4 Übungen | wenn oben nichts passt |

**Vorgehen (60 Minuten pro AP):** Stichwort suchen → ähnlichste Aufgabe ansehen → **Werte, Spaltennamen und Begründung
anpassen** → Ergebnis auf Plausibilität prüfen. Antwort: beurteilen → **Fachbegriff** → mit den Zahlen der Aufgabe
begründen. Nach 20 Minuten auf einer Teilaufgabe weitergehen.

**Code ausführen:** zuerst das **Setup des jeweiligen Abschnitts** ausführen, denn jeder Abschnitt hat eigene Daten.
`KeyError` oder `NameError`? Dann ist das falsche Setup aktiv. «Run All» läuft ohne API-Key durch.

**Einrichten (einmal, vor der Prüfung):** Ordner `PRUEFUNG_Nachschlagen` in VS Code öffnen, im Terminal:
`pip install pandas scikit-learn faiss-cpu networkx langchain-text-splitters pypdf ipykernel`

**Erlaubt:** eigene Unterlagen. **Verboten:** generative KI (auch Copilot).

---
# TEIL 1 · Musterlösungen AP02

---
# Probeprüfung P1 «Esports», Musterlösung

## Arbeitspaket (AP) 2: Retrieval Augmented Generation — Probeprüfung «Esports» (Lösungen)

**40 Punkte, Richtzeit 60 Minuten.** Format wie die offizielle Übungsprüfung zum AP1.

Erlaubte Hilfsmittel wie an der Prüfung: eigene Unterlagen (Rezept-Notebooks, Theoriedokumente). **Nicht erlaubt:
generative KI.**

| Teil | Aufgaben | Punkte |
|---|---|---:|
| A: Konzeptfragen mit Datenbezug | A1–A3 | 12 |
| B: Fehleranalyse und Korrektur | B1–B2 | 16 |
| C: Python-Code ergänzen und Ergebnisse einordnen | C1–C3 | 12 |
| **Total** | **8 Aufgaben** | **40** |

Antworte knapp: pro Teilfrage ein bis zwei Sätze oder Stichpunkte; bei Codefehlern genügt je ein Satz Begründung.
Bewertung wie in der offiziellen Übungsprüfung (100 % / 75 % / 50 % / 25 % / 0 %; nicht lauffähiger Code ohne
korrekten schriftlichen Teil gibt 0 Punkte).

## Hinweise zu den Daten

Dies ist die Aufgabe aus der ZHAW-Übung **«Simple RAG From PDFs»**, aber als Auswertung: Ein
Turniervorbereitungs-Assistent soll Strategiefragen anhand von fünf Teamberichten beantworten
(`03_W11_LLM_RAG/Original_ZHAW/RAG_with_vector/data`). Die Berichte sind echt, alles andere ist simuliert.

**Im Notebook wird kein Modell und keine API aufgerufen.** Chunks, Embeddings, Treffer und Antworten liegen als
Dateien vor.

| Datei | DataFrame | Inhalt |
|---|---|---|
| `chunks.csv` | `df_chunks` | 36 Chunks mit `chunk_id`, `source`, `chunk_index`, `chunk_text`, `n_chars`. Erzeugt mit `RecursiveCharacterTextSplitter`, `chunk_size=800`, `chunk_overlap=150` |
| `queries.csv` | `df_queries` | 9 Fragen mit `typ` (`answerable`, `gap`, `vague`, `out_of_scope`, `rewritten`) und `gold_chunk_id` (der Chunk, in dem die Antwort steht) |
| `embeddings_chunks.csv` | `df_emb_chunks` | je Chunk ein Vektor, 14 Spalten |
| `embeddings_queries.csv` | `df_emb_queries` | je Frage ein Vektor, gleiche Spalten |
| `retrieval.csv` | `df_retrieval` | Top 5 je Frage mit `rank`, `chunk_id`, `source`, `similarity` |
| `answers.csv` | `df_answers` | je Frage zwei Varianten: `A_no_grounding` (Prompt ohne Quellenbindung) und `B_grounded` (mit Quellenbindung und Verweigerungssatz), je mit `answer` und `evidence` |
| `model_comparison.csv` | `df_models` | Frage `Q4` an vier Anbieter, je `no_source` und `with_source`, mit `correct` (0/1) und `seconds` |
| `decisions.csv` | `df_decisions` | Predicate-Prüfungen eines Decision Models auf dem Gold-Chunk von `Q4` |

**Zu den Embeddings:** Echte Embeddings haben 1536 Dimensionen. Hier sind es 14, gebildet aus Stichwortzählungen
(fünf Teamnamen, neun Themen wie `kommunikation`, `struktur`, `recovery`) plus einem kleinen, aus dem Text
abgeleiteten Zufallsanteil. Alle Vektoren haben die Länge 1, und einzelne Werte können negativ sein; die
Cosine-Similarity liegt darum zwischen -1 und 1. Die Rechnung ist dieselbe wie bei echten Embeddings.

**Verweigerungssatz des Systems:** `I don't know based on the provided context.`

## Setup (vorgegeben, nicht bewertet)

```python
# Benötigte Bibliotheken importieren.
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Datenordner bestimmen.
DATA = Path.cwd() / "data_AP02/p1/data"
if not (DATA / "chunks.csv").exists():
    DATA = Path.cwd() / "PRUEFUNG_Nachschlagen" / "data_AP02/p1/data"
PDF_DIR = DATA.parents[2] / "03_W11_LLM_RAG" / "Original_ZHAW" / "RAG_with_vector" / "data"

# Alle Tabellen laden.
df_chunks = pd.read_csv(DATA / "chunks.csv")              # 36 Chunks aus den 5 Berichten
df_queries = pd.read_csv(DATA / "queries.csv")            # 9 Fragen mit Typ und Gold-Chunk
df_retrieval = pd.read_csv(DATA / "retrieval.csv")        # Top 5 je Frage
df_answers = pd.read_csv(DATA / "answers.csv")            # Antworten zweier Systemvarianten
df_models = pd.read_csv(DATA / "model_comparison.csv")    # vier Anbieter, eine Frage
df_decisions = pd.read_csv(DATA / "decisions.csv")        # Predicate-Prüfungen

# Simulierte Embeddings: 14 Dimensionen statt 1536.
df_emb_chunks = pd.read_csv(DATA / "embeddings_chunks.csv")
df_emb_queries = pd.read_csv(DATA / "embeddings_queries.csv")
META = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
DIMS = META["dims"]
REFUSAL = META["refusal_sentence"]

pd.set_option("display.width", 130)
pd.set_option("display.max_colwidth", 60)

print("chunks:", df_chunks.shape, "| queries:", df_queries.shape, "| retrieval:", df_retrieval.shape)
print("answers:", df_answers.shape, "| embeddings:", df_emb_chunks.shape, df_emb_queries.shape)
print("Verweigerungssatz:", repr(REFUSAL))
```

---
**Ab hier beginnt die bewertete Prüfung — 40 Punkte.** Alle Aufgaben und Teilaufgaben sind unabhängig voneinander
lösbar. Verändere die geladenen DataFrames nicht; arbeite mit Kopien (`.copy()`). In Teil B schreibst du die
korrigierte Fassung in die Codezelle, in Teil C ergänzt du die Stellen mit `# TODO`.

---
## Teil A – Konzeptfragen (12 Punkte)

### PROBE P1 A1 (4 Punkte)

Auf die Frage `Q6` «How much prize money did Iron Tide win in 2026?» antwortet Variante `A_no_grounding`:

> Iron Tide won about 250'000 US dollars in prize money in 2026.

In keinem der fünf Berichte steht ein Preisgeld. Die Antwort klingt trotzdem präzise und sicher.

a) Erkläre, warum das Modell eine Zahl nennt, statt zu sagen, dass es die Angabe nicht kennt. Nenne zwei Gründe.
(2 Punkte)

b) Nenne zwei Massnahmen, mit denen das System bei dieser Frage richtig reagiert, und sage je, an welcher Stelle sie
greifen. (2 Punkte)

**Musterantwort / Begründung:**

a) Zwei Gründe (zwei genügen): Das Wissen des Modells steckt in den **Gewichten**, nicht in einer Datenbank; die
fiktiven Teams aus den Berichten kamen im Training gar nicht vor, es gibt also nichts Gelerntes dazu. Das Training
belohnt **plausiblen** Text, nicht wahren: «250'000 US dollars» ist für ein Esports-Team eine plausible Grösse.
Dazu kommt, dass Training und Benchmarks Raten stärker belohnen als «Ich weiss es nicht», und dass beim Sampling
auch eine unwahrscheinliche Fortsetzung gewählt werden kann.

b) Zwei Massnahmen (zwei genügen):
- **Im Prompt:** «Use only the context below» plus der wörtlich vorgegebene Verweigerungssatz. Greift bei der
  Erzeugung der Antwort.
- **Im Code vor dem Prompt:** Prüfen, ob die Treffer überhaupt tragen, und sonst gar nicht generieren.
- **Im Code nach der Antwort:** Belegzitat verlangen und mit `in` prüfen, ob es wörtlich im Kontext steht; Zahlen
  der Antwort gegen die Zahlen im Kontext prüfen. Greift als Kontrolle, bevor die Antwort ausgeliefert wird.

### PROBE P1 A2 (4 Punkte)

Für `Q1` «How did Phantom Signal improve after early losses?» liefert die Suche:

| Rang | chunk_id | source | similarity |
|---|---|---|---|
| 1 | `05_midnight_orbit_valorant_c4` | `esports_overview_05_midnight_orbit_valorant.pdf` | 0.4866 |
| 2 | `01_phantom_signal_valorant_c2` | `esports_overview_01_phantom_signal_valorant.pdf` | 0.4807 |

Der Gold-Chunk ist `01_phantom_signal_valorant_c2`, also der Treffer auf Rang 2.

a) Wie kommt es, dass ein Chunk aus dem Bericht eines **anderen Teams** auf Rang 1 landet? Hat die Suche versagt?
(2 Punkte)

b) Nenne zwei Massnahmen, die verhindern, dass daraus eine falsche Antwort wird. (2 Punkte)

**Musterantwort / Begründung:**

a) Ein Embedding stellt **Bedeutung** dar, nicht Identität. Alle fünf Berichte behandeln dieselben Themen
(Kommunikation, Niederlagen, Prozessumbau) in derselben Sprache, darum sind ihre Chunks einander sehr ähnlich. Der
Teamname ist nur ein kleiner Teil des Vektors und kommt in vielen Chunks gar nicht vor. Der Abstand zwischen Rang 1
und Rang 2 beträgt hier nur
0.0059.

Die Suche hat nicht versagt: Der richtige Chunk **ist** unter den Treffern (Rang 2), bei `top_k = 3` also im
Prompt. Sie ordnet nur nach Ähnlichkeit, und das ist nicht dasselbe wie «beantwortet die Frage».

b) Zwei Massnahmen (zwei genügen): die `source` bzw. `chunk_id` je Chunk in den Kontext schreiben und im Prompt
verlangen, die Quelle zur Aussage zu nennen; die Treffer vor dem Prompt nach Dateiname filtern, wenn die Frage ein
Team nennt (Metadatenfilter); `top_k` erhöhen, damit der richtige Chunk sicher dabei ist; ein wörtliches
Belegzitat verlangen und prüfen, aus welchem Chunk es stammt.

### PROBE P1 A3 (4 Punkte)

Ein Kollege schlägt vor: *«Wir verweigern einfach immer dann, wenn die höchste Ähnlichkeit unter einer Schwelle
liegt. Das spart uns den ganzen Prompt-Aufwand.»* In den Daten sieht es so aus:

| Frage | typ | höchste similarity |
|---|---|---|
| `Q1` | answerable | 0.4866 |
| `Q6` | gap (Preisgeld steht nirgends) | 0.7666 |
| `Q7` | vague («Tell me more.») | 0.5598 |
| `Q8` | out_of_scope (WLAN-Router) | 0.4752 |

a) Funktioniert der Vorschlag mit diesen Daten? Begründe mit den Zahlen. (2 Punkte)

b) Was folgt daraus für den Aufbau des Systems? (2 Punkte)

**Musterantwort / Begründung:**

a) Nein. Die Lücken-Frage `Q6` hat mit 0.7666 eine **höhere** Ähnlichkeit als die beantwortbare Frage `Q1`
mit 0.4866. Jede Schwelle, die `Q6` abweist, weist auch `Q1` ab; jede Schwelle, die `Q1` durchlässt, lässt
auch `Q6` durch. Der Grund: `Q6` fragt nach einem Team, über das es Berichte gibt («Iron Tide»), nur steht die
**gesuchte Angabe** nicht darin. Die Ähnlichkeit misst das Thema, nicht das Vorhandensein der Antwort.

b) Die Verweigerung muss im **Prompt** stehen (nur den Kontext verwenden, sonst wörtlich der vorgegebene Satz) und
nach der Antwort **geprüft** werden (Belegzitat mit `in` prüfen, Zahlen der Antwort gegen den Kontext prüfen). Eine
Schwelle ist höchstens eine zusätzliche Absicherung für offensichtlich themenfremde Fragen wie `Q8`
(0.4752); sie ersetzt das Grounding nicht und muss an eigenen Fragen bestimmt werden.

---
## Teil B – Fehleranalyse (16 Punkte)

### PROBE P1 B1 (8 Punkte)

Die Suche soll ausgewertet werden. Jeder der beiden Codeausschnitte enthält **genau einen Fehler**. Schreibe die
korrigierte Fassung in die Codezelle und begründe in einem Satz.

**a) Chunks je Bericht (3 Punkte):** Der Code soll ausgeben, wie viele Chunks aus jedem der fünf Berichte stammen.

```python
# B1 a) Chunks je Bericht zählen.
from collections import Counter

anzahl_B1 = Counter(zeile["chunk_id"] for _, zeile in df_chunks.iterrows())

print("Berichte:", df_chunks["source"].nunique())
print("Chunks total:", len(df_chunks))
for name, n in sorted(anzahl_B1.items())[:5]:
    print(f"  {name}: {n}")
```

Ausgabe des fehlerhaften Codes (nicht das gesuchte Ergebnis):

```text
Berichte: 5
Chunks total: 36
  01_phantom_signal_valorant_c0: 1
  01_phantom_signal_valorant_c1: 1
  01_phantom_signal_valorant_c2: 1
  01_phantom_signal_valorant_c3: 1
  01_phantom_signal_valorant_c4: 1
```

**b) Die drei ähnlichsten Chunks (3 Punkte):** Der Code soll die drei **ähnlichsten** Chunks zur Frage `Q3` ausgeben.

```python
# B1 b) Ähnlichkeit zu allen Chunks berechnen.
E_B1 = df_emb_chunks[DIMS].to_numpy()
q3_B1 = df_emb_queries.loc[df_emb_queries["query_id"] == "Q3", DIMS].to_numpy()[0]
sim_B1 = E_B1 @ q3_B1

# Die drei ähnlichsten auswählen.
beste_B1 = np.argsort(sim_B1)[:3]

for i in beste_B1:
    print(df_emb_chunks.loc[i, "chunk_id"], round(float(sim_B1[i]), 4))
```

Ausgabe des fehlerhaften Codes (nicht das gesuchte Ergebnis):

```text
01_phantom_signal_valorant_c4 -0.1792
03_neon_assembly_valorant_c5 -0.1058
04_vector_praetorians_cs2_c5 -0.0795
```

**c) (2 Punkte)** Woran hättest du in b) auch ohne Blick auf den Code gemerkt, dass das Ergebnis nicht stimmt?

**Musterantwort / Begründung:**

**a)** Gezählt wird nach `chunk_id` statt nach `source`. Weil jede `chunk_id` nur einmal vorkommt, steht überall die
Zahl 1, und die Ausgabe zeigt Chunk-Namen statt Berichte. Richtig ist `df_chunks["source"].value_counts()` (oder
`Counter(df_chunks["source"])`). Erwartet werden fünf Zeilen mit je 7 bis 8 Chunks.

**b)** `np.argsort()` sortiert **aufsteigend**, also liefert `[:3]` die drei **unähnlichsten** Chunks. Mit `-sim_B1`
(oder `[::-1]`) wird absteigend sortiert.

**c)** Zwei Hinweise: Die Werte sind negativ bzw. nahe 0, während ein guter Treffer deutlich über 0 liegt. Und die
ausgegebenen Chunks stammen aus Berichten anderer Teams und haben nichts mit Iron Tide zu tun. Ein Blick auf den
Text eines Treffers hätte das sofort gezeigt.

```python
# B1 a) Chunks je Bericht zählen: nach source gruppieren, nicht nach chunk_id.
anzahl_B1 = df_chunks["source"].value_counts().sort_index()

print("Berichte:", df_chunks["source"].nunique())
print("Chunks total:", len(df_chunks))
print(anzahl_B1.to_string())
```

```python
# B1 b) Ähnlichkeit zu allen Chunks berechnen.
E_B1 = df_emb_chunks[DIMS].to_numpy()
q3_B1 = df_emb_queries.loc[df_emb_queries["query_id"] == "Q3", DIMS].to_numpy()[0]
sim_B1 = E_B1 @ q3_B1

# Die drei ähnlichsten auswählen: Minus sortiert absteigend.
beste_B1 = np.argsort(-sim_B1)[:3]

for i in beste_B1:
    print(df_emb_chunks.loc[i, "chunk_id"], round(float(sim_B1[i]), 4))
```

### PROBE P1 B2 (8 Punkte)

Der Prompt soll die Antwort an die abgerufenen Passagen binden. Jeder der beiden Codeausschnitte enthält **genau
einen fachlichen Fehler**. Schreibe die korrigierte Fassung in die Codezelle und begründe in einem Satz.

**a) Anweisung (3 Punkte)**

```python
# B2 a) Anweisung für den Turniervorbereitungs-Assistenten.
PROMPT_TEMPLATE_B2 = """
You are a tournament prep assistant for an esports coaching staff.
Give concise, practical advice for coaches.

Use the context below. If the context is insufficient, use your general knowledge
about esports to complete the answer.

Context:
{context}

Question:
{question}
"""
print(PROMPT_TEMPLATE_B2[:220])
```

Ausgabe des fehlerhaften Codes (nicht das gesuchte Ergebnis):

```text

You are a tournament prep assistant for an esports coaching staff.
Give concise, practical advice for coaches.

Use the context below. If the context is insufficient, use your general knowledge
about esports to complete
```

**b) Kontext (3 Punkte):** Der Kontext soll aus den **ersten drei** Treffern der Frage `Q2` entstehen.

```python
# B2 b) Kontext für die Frage Q2 zusammensetzen.
kontext_B2 = "\n\n".join(df_chunks["chunk_text"])

print("Chunks im Kontext:", len(df_chunks))
print("Zeichen im Kontext:", len(kontext_B2))
```

Ausgabe des fehlerhaften Codes (nicht das gesuchte Ergebnis):

```text
Chunks im Kontext: 36
Zeichen im Kontext: 25682
```

**c) (2 Punkte)** Welche der beiden Fehler fällt in der Ausgabe des Systems eher auf, und warum?

**Musterantwort / Begründung:**

**a)** Die Anweisung erlaubt dem Modell ausdrücklich, aus dem eigenen Wissen zu ergänzen. Damit ist das Grounding
aufgehoben: Die Antwort mischt Berichtsinhalt und Allgemeinwissen, und niemand sieht, welcher Teil woher kommt.
Richtig ist «Use only the context below» plus der wörtlich vorgegebene Verweigerungssatz.

**b)** Es werden **alle 36** Chunks in den Prompt gestellt statt der drei abgerufenen. Damit ist das Retrieval
wirkungslos: Es kostet bei jeder Frage den ganzen Dokumentenbestand an Tokens, und Passagen zu allen fünf Teams
stehen gleichzeitig im Kontext, was Verwechslungen gerade erst begünstigt. Bei fünf Berichten geht das noch, bei
tausend Dokumenten passt es nicht ins Kontextfenster.

**c)** Der Fehler aus **b)** fällt eher auf, und zwar schon vor der Antwort: Die Ausgabe nennt 36 Chunks, obwohl
`top_k = 3` gilt, und die Zeichenzahl ist ein Mehrfaches des Erwarteten. Der Fehler aus **a)** zeigt sich nur
inhaltlich: Die Antwort liest sich flüssig und plausibel, und ob eine Aussage aus den Berichten oder aus dem
Modellwissen kommt, merkt man erst beim Prüfen der Belege.

```python
# B2 a) Anweisung für den Turniervorbereitungs-Assistenten.
PROMPT_TEMPLATE_B2 = """
You are a tournament prep assistant for an esports coaching staff.
Give concise, practical advice for coaches.

Use only the context below. Do not use outside knowledge and do not invent details.
If the context is insufficient, answer exactly: I don't know based on the provided context.

Context:
{context}

Question:
{question}
"""
print(PROMPT_TEMPLATE_B2[:220])
```

```python
# B2 b) Kontext für die Frage Q2 zusammensetzen: nur die ersten drei Treffer.
treffer_B2 = (df_retrieval[(df_retrieval["query_id"] == "Q2") & (df_retrieval["rank"] <= 3)]
              .merge(df_chunks, on="chunk_id"))
kontext_B2 = "\n\n".join(treffer_B2["chunk_text"])

print("Chunks im Kontext:", len(treffer_B2))
print("Zeichen im Kontext:", len(kontext_B2))
```

---
## Teil C – Python-Code ergänzen (12 Punkte)

### PROBE P1 C1 (4 Punkte)

**a) Code ergänzen (3 Punkte):** Ergänze `retrieve(query_id, top_k=3)`. Die Funktion gibt einen DataFrame mit
`rank`, `chunk_id`, `source` und `similarity` der `top_k` ähnlichsten Chunks zurück, absteigend sortiert.

**b) Einordnen (1 Punkt):** Vergleiche deine Ausgabe für `Q5` mit `retrieval.csv`. Was sagt der `source` der ersten
drei Treffer über die Qualität der Suche bei dieser Frage?

**Musterantwort / Begründung:**

a) `sim = E_C1 @ q` und `treffer.sort_values("similarity", ascending=False).head(top_k).reset_index(drop=True)`.
`reset_index(drop=True)` ist nötig, damit `insert(0, "rank", range(...))` zur Tabelle passt.

b) Die beiden ersten Treffer stammen aus dem Bericht zu Midnight Orbit, also aus der richtigen Quelle; der dritte
kommt aus einem anderen Bericht. Für diese Frage arbeitet die Suche gut: Die Antwort steht im Prompt. Dass ein
Treffer aus einem fremden Bericht mitkommt, ist der Normalfall und der Grund, warum der Prompt die Quelle verlangen
sollte.

```python
# Vorgegeben: Matrix und Zuordnung der Zeilen zu chunk_id.
E_C1 = df_emb_chunks[DIMS].to_numpy()
CHUNK_IDS = df_emb_chunks["chunk_id"].tolist()


def retrieve(query_id, top_k=3):
    # Vektor der Frage holen.
    q = df_emb_queries.loc[df_emb_queries["query_id"] == query_id, DIMS].to_numpy()[0]

    # Ähnlichkeit zu allen Chunks berechnen: Alle Vektoren haben Länge 1,
    # darum ist das Skalarprodukt die Cosine-Similarity.
    sim = E_C1 @ q

    # Tabelle bauen, absteigend sortieren, die besten top_k behalten, Rang vergeben.
    treffer = pd.DataFrame({"chunk_id": CHUNK_IDS, "similarity": sim.round(4)})
    treffer = treffer.sort_values("similarity", ascending=False).head(top_k).reset_index(drop=True)
    treffer.insert(0, "rank", range(1, len(treffer) + 1))
    return treffer.merge(df_chunks[["chunk_id", "source"]], on="chunk_id")


print(retrieve("Q5").to_string(index=False))

# Vorgegeben: Kontrolle gegen die mitgelieferte Datei.
erwartet = df_retrieval[df_retrieval["query_id"] == "Q5"].head(3)["chunk_id"].tolist()
print("\nStimmt mit retrieval.csv überein:", retrieve("Q5")["chunk_id"].tolist() == erwartet)
```

### PROBE P1 C2 (4 Punkte)

Das System soll zu jeder Antwort ein wörtliches Zitat aus dem Kontext liefern (`evidence`).

**a) Code ergänzen (3 Punkte):** Ergänze die Spalte `evidence_found`: `True`, wenn das Zitat wörtlich in einem der
drei abgerufenen Chunks vorkommt. Prüfe nur Antworten, die ein Zitat enthalten.

**b) Einordnen (1 Punkt):** Was folgt aus dem Vergleich der beiden Varianten? Und was beweist ein gefundenes Zitat
**nicht**?

**Musterantwort / Begründung:**

a) `d_C2.apply(lambda z: z["evidence"] in kontexte[z["query_id"]], axis=1)`. Die Richtung ist entscheidend: das
kurze Zitat **in** dem langen Kontext.

b) Variante `B_grounded` zitiert in allen sechs Fällen wörtlich, Variante `A_no_grounding` in keinem einzigen: Dort
sind die Zitate umformuliert oder frei erfunden («Neon Assembly allowed only 3 callouts per round»). Die Prüfung
kostet nichts und findet genau diese Fälle.

Ein gefundenes Zitat beweist **nicht**, dass die Antwort richtig ist: Es belegt nur, dass der Wortlaut irgendwo im
Kontext steht. Stammt es aus dem Bericht eines anderen Teams (vgl. A2), ist der Beleg echt und die Antwort falsch.
Darum gehört die `chunk_id` zum Beleg.

```python
# Vorgegeben: Kontext je Frage aus den ersten drei Treffern.
texte = df_chunks.set_index("chunk_id")["chunk_text"]
kontexte = {}
for query_id in df_queries["query_id"]:
    ids = df_retrieval[(df_retrieval["query_id"] == query_id) & (df_retrieval["rank"] <= 3)]["chunk_id"]
    kontexte[query_id] = " ".join(texte.loc[ids])

# Nur Antworten mit Zitat prüfen.
d_C2 = df_answers[df_answers["evidence"].notna()].copy()

# Prüfen, ob das Zitat wörtlich im Kontext steht: Zitat in Kontext.
d_C2["evidence_found"] = d_C2.apply(lambda z: z["evidence"] in kontexte[z["query_id"]], axis=1)

# Vorgegeben: Auswertung je Variante.
print(d_C2.groupby("variante")["evidence_found"].agg(["count", "sum", "mean"]).round(3))
print("\nNicht gefunden:")
print(d_C2.loc[~d_C2["evidence_found"], ["query_id", "variante", "evidence"]].to_string(index=False))
```

### PROBE P1 C3 (4 Punkte)

**a) Code ergänzen (2 Punkte):** Gib den Anteil korrekter Antworten je `variante` aus (`no_source`, `with_source`)
und zusätzlich eine Kreuztabelle mit `provider` als Zeilen und `variante` als Spalten.

**b) Code ergänzen (1 Punkt):** Leite in `df_decisions` die Spalte `entscheid` ab: `"keine Antwort"` beim Typ
`refusal`, sonst `"ja"` ab einer Wahrscheinlichkeit von 0.5 und `"nein"` darunter.

**c) Einordnen (1 Punkt):** Welche Predicate-Prüfung ist unsicher? Lies den geprüften Chunk und sage, ob die
Unsicherheit berechtigt ist.

**Musterantwort / Begründung:**

a) Ohne Quelltext ist die Hälfte der Antworten falsch, mit Quelltext sind alle vier korrekt. Zwei Anbieter erfinden
ohne Quelle Angaben (eine davon mit einer konkreten Zahl «from 40 to 12 set plays»), zwei legen offen, dass sie das
Team nicht kennen. Da die Teams erfunden sind, kann **kein** Modell die Frage aus seinen Gewichten beantworten;
entscheidend ist nicht ein grösseres Modell, sondern die richtige Information im Prompt.

b) `np.where(d_C3["type"] == "refusal", "keine Antwort", np.where(d_C3["probability"] >= 0.5, "ja", "nein"))`. Der
Typ `refusal` muss **zuerst** abgefangen werden, weil dort keine Wahrscheinlichkeit vorliegt (`NaN`); ein Vergleich
von `NaN` mit 0.5 ergibt immer `False` und würde fälschlich «nein» liefern.

c) `gives_number_of_set_plays` liegt bei 0.41 und damit nahe am Zufall. Die Unsicherheit ist **nicht** berechtigt:
Im Chunk steht, dass der IGL eine Vereinfachung anstiess und wenig genutzte Set Pieces entfernte, aber **keine
Zahl**. Richtig wäre ein klares «nein». Ein Wert um 0.5 ist das Signal, diesen Fall einer Person zu zeigen statt
automatisch zu entscheiden; eine Wahrscheinlichkeit bleibt eine Schätzung des Modells und ist am Text zu prüfen.

```python
# a) Anteil korrekt je Variante und Kreuztabelle.
print("a)")
print(df_models.groupby("variante")["correct"].agg(["sum", "count", "mean"]).round(3))
print()
print(df_models.pivot(index="provider", columns="variante", values="correct"))

# b) Entscheid je Prüfung ableiten: refusal zuerst abfangen.
d_C3 = df_decisions.copy()
d_C3["entscheid"] = np.where(
    d_C3["type"] == "refusal", "keine Antwort",
    np.where(d_C3["probability"] >= 0.5, "ja", "nein"),
)
print("\nb)")
print(d_C3[["name", "type", "probability", "entscheid"]].to_string(index=False))

# Vorgegeben für c): der geprüfte Chunk.
print("\nc) geprüfter Chunk:", df_decisions["chunk_id"].iloc[0])
print(df_chunks.set_index("chunk_id").loc[df_decisions["chunk_id"].iloc[0], "chunk_text"][:600])
```

---
# Probeprüfung P3 «Graph & Eval», Musterlösung

## Arbeitspaket (AP) 2: Retrieval Augmented Generation — Probeprüfung P3 «Graph und Evaluation» (Lösungen)

**40 Punkte, Richtzeit 60 Minuten.** Format wie die offizielle Übungsprüfung zum AP1. Stoff: Woche 12 (Tokens,
Embeddings, Knowledge Graph, Evaluation, System-/User-Message, Decision Model).

Erlaubte Hilfsmittel wie an der Prüfung: eigene Unterlagen (Rezept-Notebooks, Theoriedokumente). **Nicht erlaubt:
generative KI.**

| Teil | Aufgaben | Punkte |
|---|---|---:|
| A: Konzeptfragen mit Datenbezug | A1–A3 | 12 |
| B: Fehleranalyse und Korrektur | B1–B2 | 16 |
| C: Python-Code ergänzen und Ergebnisse einordnen | C1–C3 | 12 |
| **Total** | **8 Aufgaben** | **40** |

Antworte knapp: pro Teilfrage ein bis zwei Sätze oder Stichpunkte, mit den **Fachbegriffen**. Bewertung wie in der
offiziellen Übungsprüfung (100 % / 75 % / 50 % / 25 % / 0 %; nicht lauffähiger Code ohne korrekten schriftlichen
Teil gibt 0 Punkte).

## Hinweise zu den Daten

Ein Abstimmungsassistent beantwortet Fragen zu zehn Volksinitiativen aus den offiziellen Abstimmungsbüchlein
2016, 2024 und 2026 (ZHAW-Übung **«Knowledge Graph and Evaluation»**). Texte und Metadaten sind echt, alles andere
ist simuliert. **Im Notebook wird kein Modell und keine API aufgerufen.**

| Datei | Variable | Inhalt |
|---|---|---|
| `initiatives.json` | `initiatives` | zehn Initiativen mit `id`, `title`, `date` (`JJJJ-MM-TT`), `topics`, `booklet`, `pages` |
| `chunks.csv` | `df_chunks`, `chunks` | 210 Chunks (`chunk_size=1000`, `chunk_overlap=150`), ID `Initiative-pSeite-Nummer` |
| `embeddings_chunks.csv` | `chunk_vectors` | je Chunk ein **normierter** Vektor (18 simulierte Dimensionen statt 3072) |
| `queries.csv` | `df_queries` | Fragen mit `typ` (`eval`, `graph`, `negativ`), `rewrite`, `gold_chunk_id`, `initiative` |
| `tokens.csv` | `df_tokens` | drei Texte, tokenisiert nach dem Muster zweier Tokenizer |
| `ab_decisions.csv` | `df_decisions` | geprüfte Antworten mit `human_label` und Urteil des Decision Models |

Vorgegeben im Setup: `embed_question(text)`, `vector_search(question, allowed_chunk_ids=None, k=5)`,
`show_hits(hits)`, der fertige `graph` (Kanten zeigen **von der Initiative weg**: `voted_on` → Datum,
`addresses` → Thema, `has_chunk` → Chunk) und `client`, eine Attrappe mit der Schnittstelle von
`client.chat.completions.create(model=..., messages=..., max_tokens=...)`.

Die Eval-Fragen (`typ == "eval"`) wurden aus **je einem Chunk** erzeugt; dieser ist der erwartete Treffer
(`gold_chunk_id`).

## Setup (vorgegeben, nicht bewertet)

```python
# Benötigte Bibliotheken importieren.
import json
import re
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

# Datenordner bestimmen.
DATA = Path.cwd() / "data_AP02/p3/data"
if not (DATA / "chunks.csv").exists():
    DATA = Path.cwd() / "PRUEFUNG_Nachschlagen" / "data_AP02/p3/data"
sys.path.insert(0, str(DATA.parent))
from attrappen import FakeChatClient, fake_post, tokens_schaetzen

AB_DIMS = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))["ab_dims"]

with open(DATA / "initiatives.json", encoding="utf-8") as f:
    initiatives = json.load(f)
df_chunks = pd.read_csv(DATA / "chunks.csv")                 # 210 Chunks, 1000/150
df_queries = pd.read_csv(DATA / "queries.csv").fillna("")    # Fragen mit typ, rewrite, Gold-Chunk
df_tokens = pd.read_csv(DATA / "tokens.csv")                 # Tokenizer-Beispiele
df_decisions = pd.read_csv(DATA / "ab_decisions.csv")        # Urteile des Decision Models

chunks = [{"chunk_id": r.chunk_id, "initiative": r.initiative, "text": r.chunk_text}
          for r in df_chunks.itertuples()]
chunk_vectors = pd.read_csv(DATA / "embeddings_chunks.csv")[AB_DIMS].to_numpy(dtype="float32")
_q = pd.read_csv(DATA / "embeddings_queries.csv").merge(df_queries, on="query_id")
_Q_VEKTOR = {getattr(r, r.variante): np.array([getattr(r, d) for d in AB_DIMS], dtype="float32")
             for r in _q.itertuples()}


def embed_question(text):
    """Normierter Frage-Vektor (Attrappe für das Embedding-Modell)."""
    return _Q_VEKTOR[text]


def vector_search(question, allowed_chunk_ids=None, k=5):
    """Die k ähnlichsten Chunks, optional nur aus allowed_chunk_ids (wie im Original)."""
    scores = chunk_vectors @ embed_question(question)
    hits = []
    for i in np.argsort(-scores):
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


# Knowledge Graph wie im Original (vorgegeben).
graph = nx.DiGraph()
for initiative in initiatives:
    i_node = "initiative:" + initiative["id"]
    graph.add_node(i_node, kind="initiative", date=initiative["date"])
    graph.add_edge(i_node, "date:" + initiative["date"], relation="voted_on")
    for topic in initiative["topics"]:
        graph.add_node("topic:" + topic, kind="topic")
        graph.add_edge(i_node, "topic:" + topic, relation="addresses")
for chunk in chunks:
    graph.add_node("chunk:" + chunk["chunk_id"], kind="chunk")
    graph.add_edge("initiative:" + chunk["initiative"], "chunk:" + chunk["chunk_id"], relation="has_chunk")

client = FakeChatClient(DATA / "chat.json")      # Attrappe für den Chat-Client
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"

pd.set_option("display.width", 130)
pd.set_option("display.max_colwidth", 70)
print("chunks:", df_chunks.shape, "| Vektoren:", chunk_vectors.shape, "| Fragen:", df_queries.shape)
print("Graph:", graph.number_of_nodes(), "Knoten,", graph.number_of_edges(), "Kanten")
```

---
**Ab hier beginnt die bewertete Prüfung — 40 Punkte.** Alle Aufgaben sind unabhängig voneinander lösbar. In Teil B
schreibst du die korrigierte Fassung in die Codezelle, in Teil C ergänzt du die Stellen mit `# TODO`.

---
## Teil A – Konzeptfragen (12 Punkte)

### PROBE P3 A1 (4 Punkte)

Das Team will die Chunks mit einem Hugging-Face-Modell lokal einbetten. Zur Wahl stehen
`all-MiniLM-L6-v2` (englisch, `max_seq_length` 256) und `paraphrase-multilingual-MiniLM-L12-v2` (mehrsprachig,
`max_seq_length` 128). So zerlegen die Tokenizer drei Begriffe:

| Text | all-MiniLM-L6-v2 | paraphrase-multilingual-MiniLM-L12-v2 |
|---|---|---|
| Prämienverbilligung | `[CLS] pr ##am ##ien ##ver ##bill ##ig ##ung [SEP]` | `<s> ▁Prämien verbilligung </s>` |
| Krankenkassenprämien | `[CLS] krank ##en ##kas ##sen ##pr ##am ##ien [SEP]` | `<s> ▁Kranken kassen prämien </s>` |
| health insurance premiums | `[CLS] health insurance premiums [SEP]` | `<s> ▁health ▁insurance ▁premium s </s>` |

Die Chunks sind bis 1000 Zeichen lang; mit dem mehrsprachigen Tokenizer haben sie geschätzt im Median
**216 Tokens**, und **75 %** liegen über 128.

a) Welches Modell empfiehlst du für diese Daten? Begründe mit der Tokenizer-Ausgabe. (2 Punkte)

b) Welches Problem entsteht mit der gewählten Chunk-Grösse, und was schlägst du vor? (2 Punkte)

**Musterantwort / Begründung:**

a) Das **mehrsprachige** Modell. Die Büchlein und Fragen sind deutsch. Der englische **WordPiece**-Tokenizer zerlegt
deutsche Wörter in viele bedeutungsarme **Wortstücke** (`##`), z.B. «Prämienverbilligung» in 7 Stücke; der
**SentencePiece**-Tokenizer des mehrsprachigen Modells hält die Wortbestandteile («Prämien», «verbilligung»)
zusammen. Zerstückelte Wörter verlieren Bedeutung und verschlechtern das Retrieval.

b) Fast alle Chunks überschreiten das **Token-Limit** (`max_seq_length` 128). Was darüber liegt, wird beim Einbetten
**ohne Fehlermeldung abgeschnitten** (*truncation*) und ist nicht mehr auffindbar (**stiller Fehler**). Vorschlag:
`chunk_size` verkleinern (bei ca. 4–5 Zeichen pro Token etwa 400–500 Zeichen, Overlap 10–20 %) und die Tokens pro
Chunk mit dem Tokenizer prüfen; oder ein Modell mit grösserem Limit wählen.

### PROBE P3 A2 (4 Punkte)

Die Eval-Frage `P6` wurde aus dem Chunk `C2026-p9-0` (Ehepaarbesteuerung 2026) erzeugt. Sie lautet:

> Warum empfehlen Bundesrat und Parlament ein Nein?

Die Vektorsuche liefert:

| Rang | chunk_id | Initiative | score |
|---|---|---|---|
| 1 | `F2026-p33-0` | F2026 | 0.774 |
| 2 | `R2024-p29-1` | R2024 | 0.714 |
| 3 | `C2026-p9-1` | C2026 | 0.671 |
| 4 | `R2024-p7-1` | R2024 | 0.638 |
| 5 | `U2024-p39-0` | U2024 | 0.636 |

a) Warum findet die Suche den Gold-Chunk nicht? Liegt der Fehler bei der Suche? (2 Punkte)

b) Nenne zwei Massnahmen aus Woche 12, die hier helfen, und sage je, an welcher Stelle der Pipeline sie greifen.
(2 Punkte)

**Musterantwort / Begründung:**

a) Die Frage nennt **keine Initiative**; «Bundesrat und Parlament empfehlen ein Nein» steht in fast jedem Büchlein.
Die Suche findet darum Chunks, die **ähnlich** formuliert sind (Empfehlungen anderer Initiativen), aber nicht
**relevant** (*similarity is not relevance*). Die Suche arbeitet korrekt; das Problem ist die **generierte
Eval-Frage** (ohne den Text nicht beantwortbar). Daran zeigen sich zwei Grenzen generierter Fragen: Sie können zu
allgemein sein, und es zählt nur **ein** Gold-Chunk; auf Rang 3 steht mit `C2026-p9-1` sogar die Fortsetzung
derselben Seite, die als Fehltreffer gilt.

b) Zwei genügen:
- **Query Rewrite** (Query): Ein LLM ergänzt Titel/Thema und Jahr der Initiative.
- **Graph- bzw. Metadatenfilter** (Retrieval): Thema `steuern` und Datum 2026 auswählen, dann nur darin suchen.
- **Rückfrage** an die Nutzerin («Welche Initiative meinen Sie?»), bzw. bessere Fragen beim Erzeugen verlangen
  (Prompt: «Nenne die Initiative»).
- **Reranking** (Ranking) hilft nur, wenn der Gold-Chunk unter den Kandidaten ist; hier nicht die erste Wahl.

### PROBE P3 A3 (4 Punkte)

Für eine Frage sind **6** relevante Passagen bekannt. Zwei Konfigurationen werden verglichen:

| Konfiguration | zurückgegeben | davon relevant |
|---|---:|---:|
| A: top-4 | 4 | 3 |
| B: top-10 | 10 | 5 |

a) Berechne Precision und Recall für A und B. Welche Konfiguration gibst du dem LLM, und warum? (2 Punkte)

b) Die Antwort des Systems enthält zwei Behauptungen. Ordne je ein Verdict zu (Supported, Contradicted, Unsupported,
Unresolved/unknowable) und begründe kurz. (2 Punkte)

1. «Mit der 13. AHV-Rente sind alle Pensionierten finanziell abgesichert.» – zitierte Passage `A2024-p9-0` nennt
   minimale und maximale AHV-Rente und Ergänzungsleistungen.
2. «Meine Grossmutter bekommt mit der 13. Rente genau 204 Franken mehr pro Monat.» – keine Passage.

**Musterantwort / Begründung:**

a) A: Precision = 3/4 = **0.75**, Recall = 3/6 = **0.50**. B: Precision = 5/10 = **0.50**, Recall = 5/6 ≈ **0.83**.
Ein grösseres k findet mehr Belege (**Recall** steigt), bringt aber mehr Ablenker in den Prompt (**Precision**
sinkt; *more documents → better recall → more noise → worse answer*). Für einen Prompt mit begrenztem Kontext eher
A (sauberer), wenn die Frage mit wenigen Belegen beantwortbar ist; B, wenn vollständige Belege wichtig sind,
idealerweise mit **Reranking**, damit die besten zuerst kommen. Punkte für eine begründete Abwägung.

b) 1. **Unsupported**: Die Passage nennt Rentenbeträge, sagt aber nicht, dass die 13. Rente **alle** absichert. 2.
**Unresolved / unknowable**: Dafür fehlen persönliche Daten (Rente der Grossmutter); nicht aus den Quellen
beurteilbar.

---
## Teil B – Fehleranalyse (16 Punkte)

### PROBE P3 B1 (8 Punkte)

Jeder der beiden Codeausschnitte enthält **genau einen Fehler**. Schreibe die korrigierte Fassung in die Codezelle
und begründe in einem Satz.

**a) Graph-Filter (3 Punkte):** Gesucht sind die Chunks aller Initiativen zum Thema `altersvorsorge`, die **2024**
abgestimmt wurden, und darin die drei besten Treffer zur Frage `P3`.

```python
# B1 a) Graph-Filter
ids_B1 = []
for ini in graph.predecessors("topic:altersvorsorge"):
    if "2024-01-01" <= graph.nodes[ini]["date"] <= "2024-12-31":
        ids_B1 += [n for n in graph.successors(ini) if n.startswith("chunk:")]

frage_B1 = df_queries.loc[df_queries["query_id"] == "P3", "question"].iloc[0]
print("erlaubte Chunks:", len(ids_B1))
show_hits(vector_search(frage_B1, allowed_chunk_ids=ids_B1, k=3))
print("Ende")
```

Ausgabe des fehlerhaften Codes (nicht das gesuchte Ergebnis):

```text
erlaubte Chunks: 44
Ende
```

**b) Recall@k (3 Punkte):** Als relevant gelten für `P3` alle Chunks der Renteninitiative `R2024`. Der Code soll
Recall@k für k = 3, 5 und 10 ausgeben.

```python
# B1 b) Recall@k
frage_B1 = df_queries.loc[df_queries["query_id"] == "P3", "question"].iloc[0]
relevant_B1 = set(df_chunks.loc[df_chunks["initiative"] == "R2024", "chunk_id"])
treffer_B1 = vector_search(frage_B1, k=10)
for k in (3, 5, 10):
    gefunden = sum(h["chunk_id"] in relevant_B1 for h in treffer_B1[:k])
    print(f"k={k}: recall@k = {gefunden / k:.2f}")
```

Ausgabe des fehlerhaften Codes (nicht das gesuchte Ergebnis):

```text
k=3: recall@k = 1.00
k=5: recall@k = 1.00
k=10: recall@k = 0.80
```

**c) (2 Punkte)** Woran erkennst du in beiden Ausgaben ohne Blick auf den Code, dass etwas nicht stimmt?

**Musterantwort / Begründung:**

**a)** Die Graph-Knoten heissen `"chunk:R2024-p6-0"`, die Chunks in `vector_search` aber `"R2024-p6-0"`. Ohne
`.replace("chunk:", "")` passt keine ID, und die Suche liefert **nichts**, obwohl es Kandidaten gibt (**stiller
Fehler**: «erlaubte Chunks» > 0, aber keine Treffer).

**b)** Geteilt wird durch `k`; das ist **Precision@k**. **Recall@k** teilt durch die Anzahl **aller relevanten**
Chunks: `gefunden / len(relevant_B1)`.

**c)** a) Es gibt Kandidaten, aber keinen einzigen Treffer. b) Recall kann mit grösserem k **nie sinken** (es
kommen nur Treffer dazu, der Nenner bleibt gleich); in der fehlerhaften Ausgabe schwankt er bzw. sinkt.

```python
# B1 a) Graph-Filter: Präfix "chunk:" entfernen, sonst passt keine ID zu chunk_id
ids_B1 = []
for ini in graph.predecessors("topic:altersvorsorge"):
    if "2024-01-01" <= graph.nodes[ini]["date"] <= "2024-12-31":
        ids_B1 += [n.replace("chunk:", "") for n in graph.successors(ini) if n.startswith("chunk:")]

frage_B1 = df_queries.loc[df_queries["query_id"] == "P3", "question"].iloc[0]
print("erlaubte Chunks:", len(ids_B1))
show_hits(vector_search(frage_B1, allowed_chunk_ids=ids_B1, k=3))
print("Ende")
```

```python
# B1 b) Recall@k: durch die Anzahl ALLER relevanten Chunks teilen, nicht durch k
frage_B1 = df_queries.loc[df_queries["query_id"] == "P3", "question"].iloc[0]
relevant_B1 = set(df_chunks.loc[df_chunks["initiative"] == "R2024", "chunk_id"])
treffer_B1 = vector_search(frage_B1, k=10)
for k in (3, 5, 10):
    gefunden = sum(h["chunk_id"] in relevant_B1 for h in treffer_B1[:k])
    print(f"k={k}: recall@k = {gefunden / len(relevant_B1):.2f}  (precision@k = {gefunden / k:.2f})")
```

### PROBE P3 B2 (8 Punkte)

**a) Folgefrage (3 Punkte):** Der Assistent soll nach der Antwort zur Kostenbremse eine Folgefrage im selben
Gespräch beantworten. Der Code enthält **einen fachlichen Fehler**, obwohl er ohne Fehlermeldung läuft.

```python
# B2 a) Folgefrage
kontext_B2 = df_chunks.loc[df_chunks["chunk_id"] == "K2024-p7-0", "chunk_text"].iloc[0]
messages_B2 = [
    {"role": "system", "content": "Beantworte nur aus den Quellen in der User-Nachricht."},
    {"role": "user", "content": f"Quellen:\n{kontext_B2}\n\nQuestion: Warum lehnen Bundesrat und Parlament die Kostenbremse ab?"},
]
antwort_B2 = client.chat.completions.create(model=MODEL, messages=messages_B2).choices[0].message.content

messages_B2.append({"role": "user", "content": antwort_B2})
messages_B2.append({"role": "user", "content": "Und was macht der Gegenvorschlag anders?"})
folge_B2 = client.chat.completions.create(model=MODEL, messages=messages_B2).choices[0].message.content
print([m["role"] for m in messages_B2])
print(folge_B2)
```

Ausgabe des fehlerhaften Codes (nicht das gesuchte Ergebnis):

```text
['system', 'user', 'user', 'user']
Der indirekte Gegenvorschlag von Bundesrat und Parlament berücksichtigt nachvollziehbare Gründe für höhere Gesundheitskosten wie die Alterung der Bevölkerung [K2024-p7-0].
```

**b) Decision Model (3 Punkte):** Alle Urteile in `df_decisions` sollen ausgegeben werden. Der Code enthält **einen
Fehler**.

```python
# B2 b) Urteile ausgeben
for zeile in df_decisions.itertuples():
    print(zeile.answer_id, zeile.choice, f"{zeile.confidence:.2f}", "| Mensch:", zeile.human_label)
```

Ausgabe des fehlerhaften Codes (nicht das gesuchte Ergebnis):

```text
Q1 SUPPORTED 0.94 | Mensch: SUPPORTED
Q2 CONTRADICTED 0.88 | Mensch: CONTRADICTED
Q3 INSUFFICIENT_EVIDENCE 0.65 | Mensch: INSUFFICIENT_EVIDENCE
Q4 SUPPORTED 0.97 | Mensch: SUPPORTED
Q5 SUPPORTED 0.58 | Mensch: CONTRADICTED
Q6 INSUFFICIENT_EVIDENCE 0.78 | Mensch: INSUFFICIENT_EVIDENCE
Q7 SUPPORTED 0.92 | Mensch: SUPPORTED
Q8 nan nan | Mensch: INSUFFICIENT_EVIDENCE
```

**c) (2 Punkte)** Welcher der beiden Fehler ist in einem produktiven System gefährlicher, und warum?

**Musterantwort / Begründung:**

**a)** Die eigene Antwort des Modells wird mit der Rolle `user` statt `assistant` angehängt. Das Modell hält sie
dann für eine Aussage der Nutzerin; die Rollen sind `['system', 'user', 'user', 'user']` statt
`['system', 'user', 'assistant', 'user']`. Die API ist **zustandslos**, der Verlauf muss mit den **richtigen Rollen**
mitgeschickt werden.

**b)** Bei `Q8` hat das Modell **verweigert** (`type == "refusal"`): Es gibt keine Wahl und keine Konfidenz, die
Ausgabe zeigt `nan nan`, als wäre es ein Urteil (beim echten API-Dictionary gäbe `result["choice"]` sogar einen
`KeyError`). Der Typ `refusal` muss **vor** dem Lesen von `choice` und `confidence` abgefangen werden. Die
Verweigerung ist hier richtig: «Man sollte … annehmen» ist ein **Werturteil**.

**c)** a) ist gefährlicher: Der Code läuft **still** weiter, die Ausgabe sieht normal aus, und die Antworten werden
unbemerkt schlechter (das Modell hält seine eigene Antwort für eine Aussage der Nutzerin). b) ist in der Ausgabe
sichtbar (`nan`) bzw. stürzt mit der echten API ab und wird darum schnell behoben.

```python
# B2 a) Folgefrage: die Antwort des Modells gehört als "assistant" in den Verlauf
kontext_B2 = df_chunks.loc[df_chunks["chunk_id"] == "K2024-p7-0", "chunk_text"].iloc[0]
messages_B2 = [
    {"role": "system", "content": "Beantworte nur aus den Quellen in der User-Nachricht."},
    {"role": "user", "content": f"Quellen:\n{kontext_B2}\n\nQuestion: Warum lehnen Bundesrat und Parlament die Kostenbremse ab?"},
]
antwort_B2 = client.chat.completions.create(model=MODEL, messages=messages_B2).choices[0].message.content

messages_B2.append({"role": "assistant", "content": antwort_B2})
messages_B2.append({"role": "user", "content": "Und was macht der Gegenvorschlag anders?"})
folge_B2 = client.chat.completions.create(model=MODEL, messages=messages_B2).choices[0].message.content
print([m["role"] for m in messages_B2])
print(folge_B2)
```

```python
# B2 b) Urteile ausgeben: refusal zuerst abfangen (dort gibt es keine Wahl und keine Konfidenz)
for zeile in df_decisions.itertuples():
    if zeile.type == "refusal":
        print(zeile.answer_id, "refusal (keine Wahl)", "| Mensch:", zeile.human_label)
        continue
    print(zeile.answer_id, zeile.choice, f"{zeile.confidence:.2f}", "| Mensch:", zeile.human_label)
```

---
## Teil C – Python-Code ergänzen (12 Punkte)

### PROBE P3 C1 (4 Punkte)

Frage `G4`: «Welche Grundrechte sind von der Initiative betroffen?» Ohne Filter stammen die Top 5 aus D2016, P2024.

**a) Code ergänzen (3 Punkte):** Ergänze `graph_candidates(topic, year)`: alle `chunk_id` (ohne Präfix) der
Initiativen mit diesem Thema, die im angegebenen **Jahr** (Zahl, z.B. `2024`) abgestimmt wurden. Suche danach die
Top 5 zu `G4` nur innerhalb der Chunks zum Thema `grundrechte` im Jahr 2024 und gib aus, aus welchen Initiativen die
Treffer stammen.

**b) (1 Punkt)** Was hat sich gegenüber der Suche ohne Filter geändert, und warum war der Filter hier nötig?

**Musterantwort / Begründung:**

a) Varianten für das Jahr: `graph.nodes[ini]["date"][:4] == str(year)` oder
`f"{year}-01-01" <= date <= f"{year}-12-31"`. Wichtig: Thema mit `predecessors`, Chunks mit `successors`,
Präfix `"chunk:"` entfernen.

b) Ohne Filter stammen die Treffer aus der **Durchsetzungsinitiative 2016** (Grundrechte, Menschenrechte,
Verhältnismässigkeit) und der Prämien-Entlastungs-Initiative, mit Filter nur noch aus `U2024`. Die Frage sagt «die Initiative», nennt aber weder Titel noch
Jahr; Embeddings erfassen das Thema, nicht die Zeit. Der **Graph-Filter auf Metadaten** (Thema + Jahr) legt exakt
fest, welche Dokumente in Frage kommen; die Vektorsuche wählt darin die Passagen.

```python
# C1 a)
def graph_candidates(topic, year):
    chunk_ids = []
    for ini in graph.predecessors("topic:" + topic):                 # Thema -> Initiativen (rückwärts)
        if graph.nodes[ini]["date"].startswith(str(year)):           # Jahr = erste 4 Zeichen
            for node in graph.successors(ini):                       # Initiative -> Chunks (vorwärts)
                if node.startswith("chunk:"):
                    chunk_ids.append(node.replace("chunk:", ""))
    return chunk_ids


frage_C1 = df_queries.loc[df_queries["query_id"] == "G4", "question"].iloc[0]
erlaubt_C1 = graph_candidates("grundrechte", 2024)
treffer_C1 = vector_search(frage_C1, allowed_chunk_ids=erlaubt_C1, k=5)
print("erlaubte Chunks:", len(erlaubt_C1))
show_hits(treffer_C1)
print("Initiativen ohne Filter:", sorted({h["initiative"] for h in vector_search(frage_C1, k=5)}))
print("Initiativen mit Filter: ", sorted({h["initiative"] for h in treffer_C1}))
```

### PROBE P3 C2 (4 Punkte)

**a) Code ergänzen (3 Punkte):** Berechne für die acht Eval-Fragen **hit@3** und **precision@3** (Anteil der drei
Treffer aus der erwarteten `initiative`), einmal mit der Frage (`question`) und einmal mit dem Rewrite (`rewrite`).
Erstelle eine Tabelle mit einer Zeile pro Frage und den Spalten `hit_q`, `prec_q`, `hit_rw`, `prec_rw` und gib die
vier Mittelwerte aus.

**b) (1 Punkt)** Hat der Rewrite geholfen? Nenne eine Frage, bei der er geschadet hat, und einen möglichen Grund.

**Musterantwort / Begründung:**

b) Ja, deutlich: hit@3 und precision@3 steigen, weil der Rewrite **Titel, Jahr und Fachbegriffe** der Initiative
enthält (z.B. `P6`: precision 0.33 → 1.0; `P8`: Gold-Chunk neu gefunden). Geschadet hat er bei `P3`: precision@3
sinkt von 1.0 auf 0.67, weil der Rewrite viele allgemeine Begriffe (AHV, Rentenalter, Reformen) ergänzt und so einen
Chunk der 13. AHV-Rente (`A2024`) nach vorne holt. Ein Rewrite kann Begriffe hinzufügen, die zu anderen Initiativen
passen; darum immer **vorher/nachher messen**.

```python
# C2 a)
K = 3
eval_C2 = df_queries[df_queries["typ"] == "eval"]

zeilen_C2 = []
for row in eval_C2.to_dict("records"):
    z = {"query_id": row["query_id"]}
    for spalte, kurz in (("question", "q"), ("rewrite", "rw")):
        hits = vector_search(row[spalte], k=K)
        z[f"hit_{kurz}"] = row["gold_chunk_id"] in [h["chunk_id"] for h in hits]
        z[f"prec_{kurz}"] = round([h["initiative"] for h in hits].count(row["initiative"]) / K, 2)
    zeilen_C2.append(z)

tab_C2 = pd.DataFrame(zeilen_C2)
print(tab_C2.to_string(index=False))
print(tab_C2[["hit_q", "prec_q", "hit_rw", "prec_rw"]].mean().round(3).to_string())
```

### PROBE P3 C3 (4 Punkte)

Das Team möchte Fragen ohne Grundlage mit einer Schwelle abweisen (**Distance Thresholding**).

**a) Code ergänzen (3 Punkte):** Berechne für alle Fragen mit `typ` `eval` (positiv) und `negativ` die **beste**
Similarity (`chunk_vectors @ embed_question(frage)`). Gib die tiefste positive und die höchste negative beste
Similarity aus und prüfe, ob eine Schwelle die beiden Gruppen trennt.

**b) (1 Punkt)** Was folgt daraus für das System?

**Musterantwort / Begründung:**

b) Die Gruppen sind **nicht trennbar**: Themenfremde Fragen (z.B. Ferienregelung, Fussball) erreichen eine höhere
beste Similarity als manche echte Frage (`P3`). Jede Schwelle weist entweder echte Fragen ab oder lässt fremde
durch. Eine Schwelle allein genügt nicht; nötig sind der **Grounding-Prompt mit Verweigerungssatz**, die Prüfung
der Antwort (Evidence Log/Decision Model) und mehr Kalibrierfragen. Die Schwelle ist höchstens eine zusätzliche
Absicherung (*Similarity is not relevance*).

```python
# C3 a)
kal_C3 = df_queries[df_queries["typ"].isin(["eval", "negativ"])].copy()
kal_C3["best_sim"] = [float((chunk_vectors @ embed_question(q)).max()) for q in kal_C3["question"]]
min_pos = kal_C3.loc[kal_C3["typ"] == "eval", "best_sim"].min()
max_neg = kal_C3.loc[kal_C3["typ"] == "negativ", "best_sim"].max()
print(kal_C3[["query_id", "typ", "best_sim"]].round(3).to_string(index=False))
print(f"\ntiefste positive: {min_pos:.3f} | höchste negative: {max_neg:.3f} | trennbar: {max_neg < min_pos}")
```

---
# TEIL 2 · Theorie AP02

# AP02 – Theorie mit Fachbegriffen und wahrscheinlichen Prüfungsfragen (Woche 11 + Woche 12)

**AP02 = W11 (Language Models, RAG mit Vektorsuche) + W12 (Tokens, Embeddings, Knowledge Graph, Evaluation).**
Keine offizielle Probeprüfung; die Fragen orientieren sich an den Aufgaben (TODOs) der vier ZHAW-Übungen.

**Siehe auch:** Fehlerkatalog TEIL 3 · Code lauffähig
TEIL 4 (W01–W17, V01–V25) · Original-Code mit API TEIL 4 (K01–K41).

**Inhalt:** Antwortmuster · 1 LLMs · 2 RAG-Grundlagen · 3 Pipeline technisch · 4 Tokens/Embeddings · 5 RAG verbessern ·
6 Knowledge Graph · 7 Evaluation · 8 Chat · Glossar A–Z · Prüfungssätze · **P · Wahrscheinliche Prüfungsfragen (P1–P22)**

---

## Antwortmuster Teil A

> **Beurteilen → Fachbegriff nennen → mit den Zahlen/Daten der Aufgabe begründen.**
> Beispiel: «Die Antwort ist nicht belegt (**Halluzination**): Der Ja-Anteil von 59.9 % steht in keinem Chunk, und
> der Prompt enthält keinen **Grounding**-Satz.»

Fehlende Fachbegriffe kosten Punkte. Die fett gedruckten Begriffe unten sollten in deinen Antworten vorkommen.

## 1 · Wie LLMs funktionieren (W11 Teil 1)

- Ein **LLM** erzeugt Text **autoregressiv**: Es sagt **Token für Token** das wahrscheinlichste nächste Token voraus
  (**Next-Token-Prediction**). Sein Wissen steckt in den **Gewichten** aus dem **Training**; es schlägt nichts nach.
- Gleicher Prompt, andere Antwort: **Sampling** aus einer **Wahrscheinlichkeitsverteilung** → **Inkonsistenz**.
- **Flüssig ≠ richtig:** Menschen verbinden flüssige Sprache mit Kompetenz. Ein LLM kann plausibel klingende, falsche
  Angaben erfinden (**Halluzination**), z.B. «59.9 % Ja» zur Heiratsstrafe (tatsächlich knapp abgelehnt).
- Drei Arten von Grenzen: **Wissensgrenzen** (veraltet, keine internen Daten, allgemein statt fachspezifisch),
  **Verhaltensgrenzen** (Halluzination, Inkonsistenz, übertrieben selbstsicher), **Projektgrenzen**
  (**Datenschutz**, begrenzte **Erklärbarkeit**, Kosten und Wartung).
- Prompting hilft **teilweise** (Halluzination, Inkonsistenz), aber **nicht** bei fehlendem Zugriff auf interne Daten
  oder fehlender Nachvollziehbarkeit.
- **Generatives LLM vs. Decision Model:** Das LLM schreibt **freien Text**; seine Sicherheit («90 % sicher») ist
  **nicht kalibriert**. Das **Decision Model** wählt aus einer **festen Menge erlaubter Antworten** und gibt je Option
  eine **Wahrscheinlichkeit** (Softmax) → **Schwellen** möglich. Einsatz: **Routing**, **Guardrails**, Ja/Nein,
  **Entailment** (stützt der Text die Aussage?). Dazu **schnell** (kein Token-für-Token) und **Zero-Shot**: neue Labels
  ohne Nachtraining.
- **Benchmarks** sagen nicht, ob ein Modell **unsere** Quellen kennt oder Unwissen zugibt → an der eigenen Aufgabe testen.
- Offenheit: **API-only** (nur Zugriff, Anbieter kontrolliert Versionen) · **Open-Weight** (Gewichte herunterladbar,
  Trainingsdaten/Code evtl. geschlossen, **Lizenz** gilt) · **Fully Open** (Gewichte + Code + Trainingsdaten-Infos,
  z.B. **Apertus**). **Zugangsweg und Offenheit** sind zwei Dimensionen. **Offen ≠ unabhängig** (Hardware, Rechenleistung,
  Finanzierung bleiben nötig; Apertus wurde auf dem Supercomputer Alps mit **NVIDIA**-Hardware trainiert). Offenheit
  **verringert Lock-in**, beseitigt aber nicht jede Abhängigkeit.
- **Wer bestimmt die Werte eines Modells?** Die **Apertus-Charta** legt sie offen: **Belege vor Eloquenz** (Fakten von
  Meinungen trennen, Quellen, Daten, Unsicherheit nennen), **respektvoller Dissens** (nicht vorschnell Partei ergreifen),
  **demokratische Deliberation** (Debatte unterstützen, nicht ersetzen), **menschliche Selbstbestimmung** (der Mensch behält
  die Kontrolle). Eine öffentliche Charta macht Wertentscheide **überprüfbar, nicht automatisch erfüllt**.
- Modellwahl: Qualität an der eigenen Aufgabe, **Kosten** pro Token, Geschwindigkeit, **Kontextfenster**, Sprachen,
  **Datenschutz**, Offenheit, Verhalten bei Unwissen.

## 2 · RAG-Grundlagen (W11 Teil 2)

- **Plain LLM** genügt für Entwürfe, Umformulieren, Zusammenfassen eines **mitgegebenen** Texts. **RAG** braucht es,
  wenn Antworten **faktenbasiert**, **aktuell**, aus **internen Quellen** und **nachprüfbar** sein müssen.
- **Grounding:** Die Antwort an mitgegebene Quellen binden («nur den Kontext verwenden», nichts erfinden, sonst
  verweigern). Grounding macht Antworten **nachvollziehbar, nicht wahr**.
- **RAG = Retrieval Augmented Generation:** ein **System** (keine Modellart), das **vor** der Antwort passende Passagen
  abruft (**Retrieval**), in den Prompt einfügt (**Augmented**) und das LLM antworten lässt (**Generation**).
  **Keine Änderung der Parameter**, kein Training: ein **temporäres Arbeitsgedächtnis**. Bild: **Open Book** statt
  **Closed Book**.
- RAG braucht **zwei Modelle**: **Embedding-Modell** (Text → Vektor, zum Suchen) und **generatives LLM** (Prompt → Text).
- **Plain LLM / RAG / Fine-tuning:** RAG ändert das **Wissen zur Antwortzeit**, **Fine-tuning** das **Verhalten**
  (Stil, Format), ist teuer und löst Aktualität und private Daten **nicht**; feinjustierte Modelle können zudem **private
  Trainingsdaten preisgeben**.
- **Nutzen von RAG:** aktuellere Antworten, freigegebene und interne Quellen, weniger Wartung als häufiges Fine-tuning,
  Quellenangaben, **weniger** Halluzinationen, **wenn** Retrieval und Grounding funktionieren. (Lewis et al., 2020, Facebook AI.)
- **Suche für Menschen ≠ Retrieval für Generierung:** Der Mensch sortiert selbst aus; bei RAG landet **jeder** Treffer
  im Prompt.
- Drei Fragen pro Anfrage: welche **Quelle**, welcher **Chunk**, **wie viel** Evidenz (top-k)?
- **Offline:** einlesen, **Chunking**, **einbetten und indexieren**, Updates und **Zugriffsrechte**. **Online:** Frage
  interpretieren, **abrufen**, **Grounding-Prompt**, **generieren**, **Belege** liefern, **verweigern** bei dünner Evidenz.
- Fünf Schritte: **Chunking → Embedding/Index → Retrieval → Grounding-Prompt → Antwort mit Quellen**.
- Werkzeuge (LangChain, LlamaIndex, FAISS, Chroma …) ändern sich schnell; **Design-Entscheide** zählen mehr: Quellenqualität,
  Chunking, Repräsentation/Index, Retrieval-Logik, Grounding-Prompt, **Provenance**, Evaluation/Monitoring.
  Echte Risiken: **stille Fehler**, versteckte **Defaults**.
- **Managed Service vs. eigene Pipeline:** schnell, aber intransparent und **Anbieterabhängigkeit** vs. mehr Aufwand, mehr
  **Kontrolle** und **Governance**.

## 3 · Die Pipeline technisch (W11/W12)

- **Chunk:** Textabschnitt mit **Quelle** (Metadaten für Filter und Zitate). **chunk_size** (Zeichen) zu klein → Kontext
  fehlt; zu gross → Rauschen, Tokens. **chunk_overlap** 10–20 %, < chunk_size. Punkte gibt es für die **Begründung**.
- **Embedding:** **Vektor** (Zeile von Zahlen) mit **Dimensionen** (1536 bei OpenAI, 384 bei MiniLM). Ähnliche Bedeutung →
  ähnliche Vektoren → **semantische Suche** statt **Stichwortsuche**. `.shape` = (**Anzahl Chunks, Dimensionen**).
- **Cosine Similarity:** Winkel zwischen Vektoren (nahe 1 = sehr ähnlich). **L2-Normierung:** jeden Vektor auf Länge 1
  bringen, damit **Skalarprodukt = Cosine** und nur die **Richtung** (Bedeutung) zählt. **Chunks und Frage** normieren.
- **FAISS** = **Vektorindex**. **IndexFlatIP**: **Flat** = exakt, vergleicht mit jedem Vektor; **IP** = **Inner Product**.
  Speichert **nur Zahlen**, liefert **Positionen** → Text über `chunk_records`. Bei Millionen Vektoren **ANN**.
- **Retrieval:** Frage mit **demselben** Modell einbetten → **Query-Vektor** → **top-k** ähnlichste Chunks.
  **Die Suche verweigert nie.**
- **Similarity ≠ Relevanz ≠ Support:** Ähnlich heisst nicht, dass der Chunk die Frage beantwortet (falsches Team,
  falsches Jahr, «Kündigung **nach** der Probezeit»).
- **Grounding-Prompt** = drei Blöcke: **Anweisungen** (**Rolle**, **Aufgabe/Format**, **Grounding**,
  **Verweigerungssatz**) + **Kontext** (Texte der Treffer mit Quelle) + **Frage**. Das LLM bekommt **Texte, keine
  Vektoren**. Verweigerungssatz **wörtlich**, damit die **Verweigerungsquote** zählbar ist.
- **Antwort mit Beleg:** Antwort **und** verwendete Chunks zurückgeben (**Traceability/Provenance**).
- **Verweigern an zwei Stellen:** (1) im **Code vor dem LLM**, wenn der **beste Score < Schwelle** (deterministisch);
  (2) im **Prompt** per Verweigerungssatz (LLM entscheidet). **Vage Frage** → **Rückfrage** oder **Query Rewrite**,
  keine Verweigerung.
- **API-Keys:** in `.env`, laden mit `load_dotenv()` + `os.getenv()`, `.env` in `.gitignore`. `None` = nicht gefunden,
  **401** = ungültig.

## 4 · Tokens und Embeddings (W12 Teil 1)

- **Tokenization:** Text in **Tokens** (Wörter/Wortstücke) zerlegen. **Modelle sehen Tokens, nicht Wörter.** Jedes Modell
  hat seinen eigenen **Tokenizer**.
- **WordPiece** (all-MiniLM-L6-v2, englisch): `##` = Fortsetzungsstück. **SentencePiece** (multilingual MiniLM): `▁` =
  Wortanfang. Deutsche Wörter zerfallen beim englischen Modell in viele Stücke → **mehrsprachiges Modell** für deutsche Fragen.
- Warum Tokens für RAG zählen: **Token-Limits**, **Chunk-Grenzen** (Antwort über zwei Chunks), **gleiches Wort ≠ gleiche
  Tokens**.
- **max_seq_length** (256 bzw. 128): Längere Texte werden **abgeschnitten** (**Truncation**, still). **Zeichen ≠ Tokens**
  (englisch ≈ 4 Zeichen pro Token).
- «Chunking decides which evidence can travel together»: **Datum**, ID, Überschrift und Einschränkungen gehören zum Chunk.
- **One-Hot-Encoding:** ein Vektor mit einer 1 pro Wort → verschiedene Wörter immer **unähnlich** (Cosine 0); **keine
  Ähnlichkeit**. Bedeutung kommt aus dem **Kontext** (bank: Geld vs. Fluss).
- Vektoren mit zwei Zwecken: **im LLM** zur **Next-Token-Prediction**, **im Retriever** zum **Vergleichen**.
- Embeddings erfassen **verwandte Bedeutung** (ungefähr, modellspezifisch), garantieren aber **nicht** **Richtigkeit**,
  **exakte Übereinstimmung**, **Schlussfolgern**, **Neutralität**.
- Ähnlichkeitsmasse: **Cosine** (Winkel, grösser = ähnlicher), **Euklid/L2** (Luftlinie), **Manhattan/L1** (Summe je Achse;
  kleiner = ähnlicher). Normiert: Cosine und L2 gleiche Reihenfolge.
- **Cosine von Hand (Folie):** `cos = (a·b) / (|a| · |b|)`. Frage [50, 10], Antwort [48, 12]: (2400 + 120) / (50.99 × 49.48)
  ≈ **0.999**; falsche Antwort [12, 48]: (600 + 480) / (50.99 × 49.48) ≈ **0.43** → die erste ist ähnlicher.
- Embedding-Raum: Verwandtes bildet **Cluster, die sich überlappen**; **nahe ≠ relevant**. **UMAP**-Plots verzerren Abstände.

## 5 · RAG verbessern (W12 Teil 2)

- Qualität auf drei Achsen: **Retrieval-Qualität**, **Antwortqualität**, **Grounding**; sie können sich widersprechen
  (mehr Dokumente → besserer **Recall** → mehr Rauschen).
- Vier Stellschrauben: **Query** (was suchen), **Retrieval** (wie suchen), **Ranking** (welchen Treffern trauen),
  **Prompt** (wie nutzen).
- **Vector Store** (Ähnlichkeit, unstrukturiert) vs. **Datenbank** (exakte Übereinstimmung, strukturiert).
- **ANN:** vorab in Clustern/Graphen organisiert → schneller, nicht exakt (*accuracy for speed*).
- Query: **Query Rewrite/Augmentation** (LLM formuliert um oder erzeugt mehrere Fragen), **Query Expansion** (Frage um
  Antwortentwurf/Begriffe ergänzen), **HyDE** (LLM schreibt hypothetische Antwort, **deren** Vektor wird gesucht),
  **Subquestions/Query Planning** (Teilfragen, Teilantworten zusammenführen).
- Retrieval: **Hybrid Search** (Vektor + **Stichwort**, für exakte Namen/Nummern), **Distance Thresholding** (Schwelle aus
  positiven/negativen Beispielfragen), **Metadaten-/Graph-Filter**.
- Ranking: **Cross-Encoder Reranking** (mehr Kandidaten holen, Frage + Chunk **gemeinsam** bewerten, neu sortieren;
  **Bi-Encoder** = Embedding, getrennt, schnell). Holt nichts zurück, was nicht unter den Kandidaten ist.

## 6 · Knowledge Graph (W12)

- **Knoten** (Initiative, Thema, Datum, Chunk) und **Kanten** (`voted_on`, `addresses`, `has_chunk`), aus **Metadaten**
  → **exakt, nachprüfbar**.
- Problem: **Gleiches Thema, verschiedene Daten** (Bundesrat 2013 Ja, 2015 Nein; beide historisch korrekt).
  **Embeddings kennen keine Zeit.**
- **Zuerst Graph-Filter** (welche Dokumente: Thema, Datum), **dann Vektorsuche** (welche Passage).
- `predecessors` = rückwärts (Thema/Datum → Initiative), `successors` = vorwärts (Initiative → Chunks).
- Datum als Text vergleichbar nur im Format **JJJJ-MM-TT**.
- **Vektor-Retrieval** (Formulierungsvarianten, Passagen) · **Graph-Retrieval** (Beziehungen, Daten, **Mehrschritt-Fragen**)
  · **GraphRAG** (kombiniert; *local* = Entitäten, *global* = Zusammenfassungen von Themengruppen; mehr **Betriebsaufwand**).

## 7 · Evaluation (W11/W12)

- **Drei Ebenen:** **Retrieval-Qualität** (gefunden? fehlt etwas?), **Grounding/Support** (stützen die Passagen die
  Aussagen?), **Nützlichkeit** (hilft es? **Fakten von Werten** getrennt?).
- **Precision** = relevante gefundene ÷ **gefundene** (wie **sauber**). **Recall** = relevante gefundene ÷ **alle
  relevanten** (wie **vollständig**). Grösseres k → Recall steigt oder bleibt, Precision sinkt oft, aber nicht immer.
  **Folienbeispiel (5 relevante):** Top-3 mit 2 Treffern: P = 2/3 ≈ 67 %, R = 2/5 = 40 %. Top-6 mit 4 Treffern:
  P = 4/6 ≈ **67 %** (gleich!), R = 4/5 = **80 %**, dafür mehr Ablenker im Prompt.
- **hit@k:** Gold-Chunk unter den Top k? **precision@k:** Anteil Treffer aus der erwarteten Initiative (÷ k). W11
  **Hit Rate/Recall@k** = Anteil Fragen mit Gold-Chunk in den Top k (misst nur die Suche).
- **Referenzdatensatz:** Fragen + relevante Passagen + menschliche Urteile. **Generierte Eval-Fragen** (aus je einem
  Chunk, = **Gold-Chunk**): nur ein Gold-Chunk, übernehmen die Wörter (zu leicht), teils unbeantwortbar.
- **Fairer Vergleich:** gleiche Fragen, gleiche Masse, **nur eine Sache ändern**; wenige Fragen → grosse Schwankung.
- **Ähnlichkeitsmatrix** (Fragen × Chunks): **Verwechslungsgefahr** (zwei hohe Werte) und **Lücken** (ganze Zeile tief).
- **Vier getrennte Prüfungen:** Quelle **existiert** im Korpus → Passage wurde **abgerufen** → Antwort **verweist** darauf →
  Passage **stützt** die Behauptung. Keine Stufe beweist die nächste.
- **Quellenangabe ≠ Beleg:** Ein **Evidence Log** prüft jede Behauptung gegen ihre Passage.
- **Vier Verdicts:** **Supported**, **Contradicted**, **Unsupported** (folgt nicht daraus, z.B. «**jedes** Ehepaar»),
  **Unresolved/unknowable** (Daten fehlen). **Werturteile** sind keine Tatsachen.
- **Decision Model zur Bewertung:** Behauptung + Passage → **SUPPORTED / CONTRADICTED / INSUFFICIENT_EVIDENCE** mit
  **confidence**. **Strukturiertes Urteil, keine Wahrheit** → mit **menschlichen Labels** validieren (Übereinstimmung,
  Kreuztabelle); **Konfidenzschwelle** → **Human-in-the-Loop**. `predicate` = Ja/Nein mit `probability`;
  `choice` = eine aus mehreren mit `confidence`/`probabilities`; `refusal` abfangen.
- **End-to-End:** Referenzdatensatz → System mit Konfigurationen laufen lassen und speichern → Precision/Recall + Support
  prüfen → mit Menschen vergleichen, Fehler untersuchen.
- Antwort prüfen (W11): **Belegzitat** wörtlich im Kontext? **Erfundene Zahlen** (Zahlen der Antwort, die nicht im Kontext
  stehen)? **Verweigerungsquote**.

## 8 · Chat und Nachrichten (W12, auch W10)

- **System-Message** = stabile Regeln (Rolle, Grounding, Verweigerung); **User-Message** = Kontext + Frage;
  **Assistant-Message** = frühere Antworten. OpenAI Responses: `instructions=` (Regeln) + `input=`.
- Die API ist **zustandslos (stateless)**: Ein Gespräch entsteht nur, weil der **ganze Verlauf** mitgeschickt wird.
  Folgefrage: **kein neues Retrieval**; jeder Turn kostet mehr **Input-Tokens**; das **Kontextfenster** kann voll werden.
- **DeepInfra** ist **OpenAI-kompatibel** (gleicher Client, andere `base_url`).
- **Lokale Embeddings** (Hugging Face): Daten bleiben lokal, keine Kosten pro Aufruf, aber Rechenleistung/Wartung.
  **Gehostetes LLM**: grosse Modelle ohne Hardware, aber Daten gehen an Dritte, Kosten pro Token, **Anbieterabhängigkeit**.

## Glossar A–Z (ein Satz pro Begriff)

| Begriff | Bedeutung |
|---|---|
| ANN | Approximate Nearest Neighbour: schnelle, nicht exakte Vektorsuche über vorab gruppierte Vektoren. |
| API-only | Modell nur über einen Dienst nutzbar, Gewichte nicht verfügbar. |
| Augmented | Prompt wird mit den abgerufenen Passagen angereichert. |
| autoregressiv | Text entsteht Token für Token, jedes neue Token hängt an den bisherigen. |
| Benchmark | standardisierter Test; sagt wenig über die eigene Aufgabe und Quellen. |
| Bi-Encoder | Embedding-Modell, das Frage und Text getrennt einbettet (schnell). |
| Chunk | Textabschnitt eines Dokuments mit Quelle (Metadaten). |
| chunk_overlap | Überlappung zwischen Chunks (10–20 %), damit kein Satz zerschnitten wird. |
| Closed/Open Book | plain LLM antwortet aus dem Gedächtnis, RAG schlägt nach. |
| Cosine Similarity | Ähnlichkeit als Winkel zwischen zwei Vektoren (−1 bis 1). |
| Cross-Encoder | Modell, das Frage und Text gemeinsam liest und ihre Relevanz bewertet (Reranking). |
| Decision Model | wählt aus festen Antworten und gibt je Antwort eine kalibrierte Wahrscheinlichkeit. |
| Dimension | eine Zahl/Spalte im Embedding-Vektor (z.B. 384, 1536). |
| Distance Thresholding | Mindest-Similarity/Maximaldistanz, unter der nicht geantwortet wird. |
| Embedding | Vektor, der die Bedeutung eines Textes darstellt. |
| Evidence Log | Tabelle, die jede Behauptung gegen ihre Passage prüft. |
| FAISS | Bibliothek/Vektorindex für schnelle Ähnlichkeitssuche. |
| Fine-tuning | Nachtrainieren der Gewichte, um Verhalten/Stil zu formen. |
| Fully Open | Gewichte, Code und Trainingsdaten-Infos offen (z.B. Apertus). |
| Gold-Chunk / Gold Label | der als richtig bekannte Chunk bzw. das richtige Label (Referenz). |
| GraphRAG | Kombination aus Graphstruktur, Texten und Embeddings. |
| Grounding | Antwort an mitgegebene Quellen binden. |
| Guardrails | Schutzregeln, z.B. welche Anfragen beantwortet werden dürfen. |
| Halluzination | plausible, aber erfundene oder unbelegte Angabe. |
| hit@k | Ist der Gold-Chunk unter den Top k? |
| Human-in-the-Loop | unsichere Fälle prüft ein Mensch. |
| Hybrid Search | Kombination aus Vektor- und Stichwortsuche. |
| HyDE | Suche mit dem Vektor einer hypothetischen Antwort. |
| IndexFlatIP | exakter FAISS-Index mit Skalarprodukt (Inner Product). |
| Knowledge Graph | Netz aus Entitäten (Knoten) und Beziehungen (Kanten). |
| Kontextfenster | maximale Anzahl Tokens pro Aufruf (Eingabe + Ausgabe). |
| L2-Normierung | Vektor durch seine Länge teilen → Länge 1, nur Richtung zählt. |
| max_seq_length | Token-Limit eines Embedding-Modells. |
| Metadaten | Zusatzangaben zum Chunk (Quelle, Datum, Thema), für Filter und Zitate. |
| Next-Token-Prediction | Vorhersage des wahrscheinlichsten nächsten Tokens. |
| One-Hot-Encoding | ein Vektor mit einer einzigen 1 pro Wort; kennt keine Ähnlichkeit. |
| Open-Weight | Gewichte herunterladbar, Code/Daten evtl. geschlossen. |
| Precision | relevante gefundene ÷ alle gefundenen. |
| Provenance / Traceability | Herkunft einer Antwort nachweisen bzw. nachprüfen können. |
| Query Expansion | Suchanfrage um Begriffe oder einen Antwortentwurf ergänzen. |
| Query Rewrite | LLM formuliert die Frage als bessere Suchanfrage um. |
| RAG | System, das vor der Generierung Passagen abruft und mitgibt. |
| Recall | relevante gefundene ÷ alle relevanten. |
| Referenzdatensatz | Fragen mit bekannten relevanten Passagen und menschlichen Urteilen. |
| Reranking | Kandidaten mit einem zweiten Modell neu sortieren. |
| Retrieval | passende Chunks zu einer Frage abrufen. |
| Routing | Anfrage der richtigen Stelle/Kategorie zuweisen. |
| SentencePiece / WordPiece | zwei Tokenizer-Verfahren (▁ = Wortanfang / ## = Fortsetzung). |
| Similarity ≠ Relevanz | ähnlich heisst nicht, dass der Text die Frage beantwortet. |
| stiller Fehler | Code läuft ohne Fehlermeldung, Ergebnis ist falsch. |
| Subquestions | komplexe Frage in Teilfragen zerlegen (Query Planning). |
| System-/User-/Assistant-Message | Regeln / Kontext und Frage / frühere Antworten im Chat. |
| Token, Tokenizer | Text-Einheit, die ein Modell verarbeitet / Werkzeug, das Text in Tokens zerlegt. |
| top-k | die k ähnlichsten Treffer. |
| Truncation | Abschneiden von Text über dem Token-Limit. |
| Vektorindex / Vector Store | Speicher für Vektoren mit Ähnlichkeitssuche. |
| Verdicts | Supported, Contradicted, Unsupported, Unknowable. |
| Verweigerungsquote | Anteil Antworten mit dem wörtlichen Verweigerungssatz. |
| zustandslos (stateless) | API merkt sich nichts; Verlauf muss mitgeschickt werden. |

## Prüfungssätze zum Abschreiben

- **LLM vs. RAG:** «Ein LLM generiert Text aus seinen Trainingsgewichten. RAG ist ein System, das vor der Generierung
  relevante Passagen aus externen Quellen abruft und als Kontext mitgibt; das macht Antworten aktueller, ermöglicht interne
  Daten und Quellenangaben, ohne das Modell neu zu trainieren.»
- **Normierung:** «Chunks und Frage werden L2-normiert, damit das Skalarprodukt im IndexFlatIP der Cosine Similarity
  entspricht und nur die Richtung, nicht die Länge der Vektoren zählt.»
- **Similarity ≠ Antwort:** «Eine hohe Similarity heisst, dass Chunk und Frage semantisch ähnlich sind, nicht, dass der
  Chunk die Frage beantwortet.»
- **Grounding:** «Erst mit der Anweisung, nur den Kontext zu verwenden, und einem wörtlich vorgegebenen Verweigerungssatz
  wird aus einer flüssigen Antwort eine überprüfbare.»
- **Token-Limit:** «Längere Chunks als max_seq_length werden ohne Fehlermeldung abgeschnitten; chunk_size zählt Zeichen,
  das Limit Tokens.»
- **Graph:** «Der Knowledge Graph filtert exakt nach Metadaten wie Thema und Datum, die Vektorsuche wählt darin die beste
  Passage; Embeddings kennen keine Zeit.»
- **Precision/Recall:** «Ein grösseres k erhöht den Recall, bringt aber mehr Ablenker in den Prompt und senkt meist die
  Precision.»
- **Decision Model:** «Ein Decision Model liefert ein strukturiertes Urteil mit Wahrscheinlichkeiten, keine Wahrheit; es
  wird mit menschlichen Labels validiert, unsichere Fälle prüft ein Mensch.»
- **Grenze von RAG:** «Grounding macht Antworten nachvollziehbar, nicht wahr; die Qualität der Quellen bleibt eine
  menschliche Aufgabe.»

---

# P · Wahrscheinliche Prüfungsfragen AP02 (mit Musterantworten)

Bewusst **HR-Szenarien** (Personalreglement der Comet AG), nicht die Daten der Probeprüfungen.

**P1. Die HR-Leitung fragt: «Warum nicht einfach ChatGPT nach unseren Ferienregeln fragen?»**
Das LLM kennt das **interne Reglement nicht** (**Wissensgrenze**: Wissen nur aus den **Gewichten**, **Training Cutoff**,
keine internen Daten) und erfindet plausibel klingende Zahlen (**Halluzination**). **RAG** holt die passenden Stellen
aus dem Reglement (**Retrieval**) und lässt das Modell **nur auf dieser Grundlage** antworten (**Grounding**), mit
**Quellen**.

**P2. Nennen Sie die Schritte einer RAG-Pipeline.**
**Indexieren (einmal):** Dokumente laden → **Chunking** (mit Overlap) → **Embeddings** → **L2-normieren** → in den
**Vektorindex (FAISS)**, Quellen (Datei, Seite) pro Chunk speichern. **Pro Frage:** Frage einbetten und normieren →
**Top-k** ähnlichste Chunks → evtl. **Schwelle** → **Prompt** mit Kontext + Grounding-Satz → LLM → **Antwort mit Quellen**.

**P3. Warum werden Embeddings L2-normiert, wenn man `IndexFlatIP` verwendet?**
`IndexFlatIP` rechnet das **Skalarprodukt**. Nach **L2-Normierung** (Länge 1) ist das Skalarprodukt gleich der
**Cosine Similarity** (Werte −1 bis 1). Ohne Normierung bevorzugen **lange Vektoren** die Rangfolge, Werte können **über
1** liegen – ein **stiller Fehler**.

**P4. Wozu dient der Overlap beim Chunking, und was passiert bei zu grossen Chunks?**
**Overlap**: Ein Satz an der Grenze geht nicht verloren (steht in beiden Chunks). **Zu grosse Chunks**: über dem
**max_seq_length** des Embedding-Modells wird **abgeschnitten (Truncation)** – der Rest fliesst nicht ins Embedding ein
(still); zudem verwässert viel Text das Embedding. **Zu kleine**: Kontext fehlt.

**P5. Die Pipeline beantwortet «Wie hoch ist der Bonus des CEO?», obwohl das nirgends steht. Was fehlt, wo setzt man an?**
**Verweigerung** fehlt. Zwei Stellen: (1) im **Code** eine **Schwelle** für die Similarity (unter z.B. 0.5 → gar nicht
erst das LLM fragen), (2) im **Prompt** ein **Grounding-Satz** mit wörtlichem Verweigerungssatz («Wenn die Antwort nicht
im Kontext steht, antworte: …»). Ohne beides **halluziniert** das Modell.

**P6. Was ist ein Embedding, und was misst die Cosine Similarity?**
Ein **Vektor fester Länge** (z.B. 384 Zahlen), der die **Bedeutung** eines Textes darstellt; ähnliche Bedeutung → nahe
Vektoren. **Cosine Similarity** = Winkel zwischen zwei Vektoren: 1 = gleiche Richtung, 0 = unabhängig.
*Beispiel:* «Ferienanspruch» und «Urlaubstage» liegen nahe, obwohl kein Wort gleich ist (**semantische Suche**).

**P7. Was ist ein Token, und warum zerlegt ein Tokenizer «Weiterbildungsvereinbarung»?**
Kleinste Einheit, die das Modell verarbeitet. Das **Vokabular ist fest**; seltene, lange Wörter werden in **Wortteile**
zerlegt (**WordPiece** `##`, **SentencePiece** `▁`). Folge: mehr Tokens → **Kosten**, **Kontextfenster**,
**max_seq_length**.

**P8. Warum ist die Antwort des LLM ohne Quellenangabe für HR problematisch?**
Sie ist **nicht nachprüfbar**: Man kann nicht kontrollieren, ob sie **belegt** ist (**Grounding**) oder halluziniert.
Mit Quelle (Dokument, Seite, Chunk-ID) kann eine Person nachlesen – **Nachvollziehbarkeit** und **Vertrauen**.

**P9. Unterschied Vektorsuche und Knowledge Graph? Wann braucht man den Graphen?**
**Vektorsuche** findet **ähnlich formulierte** Textstellen. Ein **Knowledge Graph** speichert **Entitäten und
Beziehungen** (Knoten, Kanten) – z.B. *Mitarbeiter → arbeitet_in → Abteilung*, *Regel → gültig_ab → Datum*. Nötig bei
Fragen über **Beziehungen, Filter oder mehrere Schritte** («Welche Regeln galten 2025 für die Abteilung X?»), die
Ähnlichkeit allein nicht löst. Kombination: Graph **filtert Kandidaten**, Vektorsuche **rankt**.

**P10. `G.successors(...)` statt `G.predecessors(...)` – was passiert?**
Die **Richtung der Kanten** wird falsch gelesen: Man erhält die Nachfolger statt der Knoten, die **auf** das Ziel zeigen →
**leere Kandidatenliste** oder falsche Chunks, **ohne Fehlermeldung** (still).

**P11. Datum als «31.03.2025» statt «2025-03-31» gespeichert. Warum ein Problem beim Filter?**
Strings werden **Zeichen für Zeichen** verglichen; nur **JJJJ-MM-TT** sortiert chronologisch richtig. «31.03.2025» >
«01.12.2025» als Text → **falscher Zeitfilter** (still).

**P12. hit@k, precision@k und recall@k erklären. Beispiel: k = 5, ein relevanter Chunk auf Rang 3.**
**hit@k**: Ist **mindestens ein** relevanter Chunk unter den Top-k? → **1**. **precision@k**: Anteil relevanter Chunks
**unter den k** → 1/5 = **0.2**. **recall@k**: Anteil **aller relevanten**, die gefunden wurden → 1/1 = **1.0**. Precision
teilt durch **k**, Recall durch die **Anzahl relevanter**.

**P13. hit@5 ist 0.95, die Antworten sind trotzdem oft falsch. Wie kann das sein?**
**Retrieval und Generation getrennt bewerten**: Guter **Retrieval** heisst nicht, dass das Modell den Kontext richtig
nutzt (Halluzination, falsches Zitat, Verweigerung trotz Beleg). Zusätzlich die **Antwortqualität** messen (Urteil pro
Antwort, z.B. **supported / partially / not supported / refused**). Oder hit wurde falsch gemessen (Initiative statt
Chunk → zu optimistisch).

**P14. Was ist ein Evidence Log und wozu dient er?**
Eine **Tabelle mit einer Zeile pro Behauptung**: Behauptung, **Passagen-ID**, **Urteil** (supported, not supported, Werturteil),
**Einschränkung** (z.B. «Stand 17.11.2015»). Eine Quellenangabe nennt nur eine Quelle; der Evidence Log prüft, ob sie die
Behauptung wirklich **stützt**.

**P15. Das Decision Model antwortet «supported» mit Wahrscheinlichkeit 0.52. Wie gehen Sie vor?**
Das **Decision Model** wählt aus festen Optionen und liefert **Wahrscheinlichkeiten**. 0.52 ist **unsicher** → **Schwelle**
setzen (z.B. erst ab 0.8 automatisch akzeptieren), darunter **Prüfung durch eine Person**. Zu tiefe Schwelle →
**False Positives** (falsch «supported»).

**P16. Warum muss die eigene Antwort als `assistant` im Verlauf stehen?**
Die API ist **zustandslos**: Der ganze **Verlauf** wird jedes Mal mitgeschickt. Rollen: **system** (Regeln), **user**
(Fragen), **assistant** (eigene Antworten). Steht die Antwort als `user` da, glaubt das Modell, der Benutzer habe das
gesagt → Folgefragen werden falsch verstanden.

**P17. Was ist Query Rewriting, was HyDE?**
**Query Rewriting**: Die Frage wird vor der Suche umformuliert (z.B. Folgefrage «und für Teilzeit?» zu einer
vollständigen Frage). **HyDE** (Hypothetical Document Embeddings): Das LLM schreibt eine **hypothetische Antwort**, deren
**Embedding** zur Suche dient, weil sie ähnlicher wie die Dokumente klingt als die kurze Frage.

**P18. Was bringen Hybrid Search und Reranking?**
**Hybrid Search** kombiniert **Stichwortsuche** (BM25, exakte Begriffe wie «Art. 12», Personalnummern) mit
**Vektorsuche** (Bedeutung). **Reranking**: Ein genaueres Modell (**Cross-Encoder**) ordnet die Top-k **neu**; langsamer,
darum nur auf wenigen Kandidaten.

**P19. `IndexFlatIP` vs. ANN-Index?**
**Flat** = **exakte Suche**: vergleicht mit **allen** Vektoren – genau, aber langsam bei Millionen Chunks. **ANN**
(Approximate Nearest Neighbour, z.B. HNSW, IVF) sucht **näherungsweise** – viel schneller, kann aber Treffer verpassen.
Für ein Reglement mit einigen hundert Chunks reicht Flat.

**P20. FAISS gibt den Index `-1` zurück. Bedeutung?**
Es gibt **weniger Vektoren als k** (`k > ntotal`): FAISS füllt mit **-1** auf. In Python zeigt `chunks[-1]` auf den
**letzten Chunk** → derselbe Chunk erscheint mehrfach (still). Abfangen: `if i == -1: continue`.

**P21. Warum Gold-Fragen mit bekannter Antwort, bevor das System produktiv geht?**
Ohne **Referenz** (Gold-Frage + relevanter Chunk + erwartete Antwort) lässt sich nicht messen, ob Änderungen (Chunk-Grösse,
k, Prompt) die Pipeline **verbessern**. Gold-Set wie ein **Test Set**: nicht zum Tunen von Beispielen im Prompt
verwenden (**Data Leakage**).

**P22. Fully Open (Apertus) vs. API-Modell für Personalfragen?**
**Fully Open**: Gewichte, Code, Infos zu Trainingsdaten offen; lokal betreibbar → **Daten bleiben im Haus** (DSG),
**Nachvollziehbarkeit**. **API-Modell**: meist stärker und bequemer, aber Daten gehen an den Anbieter, Versionen
wechseln. **Offen ≠ unabhängig** (Hardware, Betrieb). Entscheid an der **eigenen Aufgabe** testen.

---
# TEIL 3 · Fehlerkatalog AP02

# AP02 – Fehlerkatalog für Typ-B-Aufgaben (Woche 11 + Woche 12)

**AP02 = W11 (Language Models, RAG mit Vektorsuche) + W12 (Tokens, Embeddings, Knowledge Graph, Evaluation).**
Grundlage: die ZHAW-Übungen `LLM-Intro`, `RAG-with-vector`, `RAG-and-embeddings`, `RAG-graphs-and-eval` und die
eigenen Probeprüfungen P1 (Esports) und P3 (Graph & Eval).

**Siehe auch:** Theorie TEIL 2 · alle Code-Muster TEIL 4 (K01–K41).
Ausführbar ohne Keys: TEIL 4 (W01–W17, V01–V25).

> **Suchen:** Ctrl+F mit dem, was du in der **Ausgabe** siehst (z.B. `über 1`, `-1`, `predecessors`, `user`), oder mit
> dem Funktionsnamen aus dem Code (`normalize`, `search`, `argsort`, `format`).

---

## So gehst du bei einer B-Aufgabe vor

1. **Ziel lesen:** Was soll der Code tun? Den Satz aus der Aufgabe unterstreichen.
2. **Ausgabe lesen:** Die Ausgabe des fehlerhaften Codes verrät oft schon den Fehler (siehe Tabelle «Symptom → Fehler»).
3. **Zeile für Zeile mit dem Muster vergleichen:** passendes K-Muster aus der Code-Sammlung suchen (Ctrl+F) und daneben legen.
4. **Korrigieren und ausführen.** Kommt jetzt die erwartete Ausgabe?
5. **Begründen in einem Satz** mit Fachbegriff, und sagen, ob der Fehler **abstürzt** oder **still** ist.

> **Antwortmuster:** «Fehler: … Korrektur: … Folge ohne Korrektur: … (stiller Fehler / Absturz mit `XyError`).»

**Stiller Fehler:** Der Code läuft ohne Fehlermeldung, nur das Ergebnis ist falsch. Diese Fehler sind in der
Prüfung besonders beliebt, weil man sie nur durch **Lesen der Ausgabe** findet.

## Symptom → wahrscheinlicher Fehler

| Was du in der Ausgabe siehst | Wahrscheinlicher Fehler |
|---|---|
| Similarity-Wert **über 1** | **L2-Normierung fehlt** (bei Chunks oder Frage) |
| Derselbe Chunk mehrfach in den Treffern, oft der **letzte** | `idx == -1` nicht abgefangen bzw. `k > ntotal`; oder `add` zweimal ausgeführt |
| `ntotal` doppelt so gross wie die Anzahl Chunks | `faiss_index.add(...)` zweimal ausgeführt |
| Treffer sind die **unähnlichsten** Chunks (tiefe Scores oben) | `argsort` ohne Minus / `ascending=True` |
| **Leere** Trefferliste, obwohl es Kandidaten gibt | Graph: `successors` statt `predecessors`, Präfix `chunk:` nicht entfernt; `allowed_chunk_ids=[]` |
| Treffer aus dem **falschen Jahr** | Datumsfilter fehlt oder Datum im Format `TT.MM.JJJJ` verglichen |
| **Alle** Zitate `False` | `in` vertauscht (`kontext in zitat`) |
| hit@k **auffällig hoch** | Initiative statt Gold-**Chunk** verglichen |
| Recall **sinkt**, wenn k grösser wird | durch `k` statt durch `len(relevant)` geteilt (das ist Precision) |
| Verweigerungsquote **0** oder **unplausibel** | Verweigerungssatz nicht wörtlich bzw. `str.contains` statt `==` |
| `nan` als Urteil / `KeyError: 'choice'` / `'probability'` | `refusal` nicht abgefangen |
| `TypeError: list indices must be integers` | `["answers"]` ohne `[0]`, `choices.message` ohne `[0]` |
| `TypeError: ... unexpected keyword argument` | Parametername falsch: `message=`, `max_token=`, `input=` bei Google |
| `KeyError: 'contex'` beim `.format` | Platzhalter im Template falsch geschrieben |
| `ValueError` beim Splitter | `chunk_overlap >= chunk_size` |
| `not enough values to unpack` / Assertion in `search` | Frage als `(d,)` statt `(1, d)`: `encode(query)` statt `encode([query])`, `[ ]` vergessen |
| Antwort klingt gut, hat aber **Details, die nicht im Kontext stehen** | Grounding-Satz fehlt im Prompt |
| Antwort ohne Quellen / nicht nachprüfbar | `retrieved` nicht zurückgegeben oder Quelle beim `join` verloren |
| Rollen `['system','user','user','user']` | eigene Antwort als `user` statt `assistant` angehängt |
| Nur 1–2 Nachrichten bei einer Folgefrage | `messages = [...]` neu erstellt statt `append` |
| `"..."` hinter einer kurzen Antwort | Kürzen ohne `if len(...) > 400` |
| `key configured: False` / `None` | `.env` fehlt, falscher Ordner, `load_dotenv()` fehlt, Name falsch |
| HTTP **401** | Key ungültig bzw. falscher Key zur `base_url` |

## Fehlerkatalog nach Pipeline-Schritt

★ = kommt in den Übungen und Probeprüfungen besonders oft vor.

### 1 · API-Keys und Modellaufrufe

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | `api_key="sk-abc..."` im Code | `os.getenv("OPENAI_API_KEY")` nach `load_dotenv()` | Key landet auf GitHub (Sicherheit) |
| | `load_dotenv()` vergessen | einmal am Anfang aufrufen | Key ist `None` → später 401 |
| ★ | DeepInfra ohne `base_url` | `OpenAI(api_key=..., base_url="https://api.deepinfra.com/v1/openai")` | 401 (Key passt nicht zu OpenAI) |
| ★ | `chat.completions.create(message=[...])` | `messages=[...]` | Absturz `TypeError` |
| ★ | `max_token=200` | `max_tokens=200` | Absturz `TypeError` |
| ★ | `response.choices.message.content` | `response.choices[0].message.content` | Absturz (Liste) |
| | `messages={"role": "user", ...}` (Dict statt Liste) | `messages=[{...}]` | Absturz |
| | Google: `generate_content(input=prompt)` | `contents=prompt` | Absturz |
| | OpenAI Responses: `response.text` | `response.output_text` | Absturz `AttributeError` |
| | Anthropic ohne `max_tokens` | `max_tokens=4096` (Pflicht) | Absturz |
| | Anthropic: `return response.content` | Blöcke mit `type == "text"` sammeln | Liste von Objekten statt Text |
| | `EMBEDDING_MODEL` für die Antwort benutzt | `MODEL_NAME` (generatives Modell) | Fehler: Embedding-Modell kann nicht antworten |

### 2 · Decisions API

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | `refusal` nicht abgefangen | `if result["type"] == "refusal": ...` **vor** `choice`/`probability` | `KeyError` oder `nan` (still) |
| ★ | `return response.json()["answers"]` bei **einer** Frage, dann `result["choice"]` | `["answers"][0]` | `TypeError` (Liste) |
| | `"questions": grounding_question` | `"questions": [grounding_question]` (Liste) | Fehler 400 |
| | `response.json` ohne `()` | `response.json()` | Methode statt Daten |
| | `raise_for_status()` fehlt | ergänzen | Fehler (401) erst später, unklare Meldung |
| | `"Authorization": openai_api_key` | `f"Bearer {openai_api_key}"` | 401 |
| | `probability` als Wahrscheinlichkeit der **Wahl** gelesen | `probability` = P(**Ja**); bei `choice` → `confidence` | Fehlinterpretation |
| | eigenes Label nach **Weltwissen** vergeben | nur nach dem **Kontext** (historisch richtig, nicht im Kontext → INSUFFICIENT_EVIDENCE) | falsche Referenz |
| | Schwelle `> 0.5` vs. `>= 0.5` | wie in der Aufgabe verlangt | Randfall falsch |

### 3 · Dokumente und Chunking

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | `chunk_overlap=900, chunk_size=800` | Overlap < Size, Richtwert 10–20 % | `ValueError` |
| ★ | Quelle nicht im Dictionary (`{"chunk_text": chunk}`) | `"source": doc["source"]`, `"chunk_id": ...` | **still**: kein Filter, kein Zitat |
| ★ | Chunk länger als `max_seq_length` (z.B. 800 Zeichen bei 128 Tokens) | kleinere `chunk_size` oder Modell mit grösserem Limit | **still**: **Truncation**, Ende nicht auffindbar |
| | `enumerate` als ab 1 gedacht | zählt ab **0** | Off-by-one |
| | `reader.pages[page]` | `reader.pages[page - 1]` | falsche Seite (still) |
| | `page.extract_text()` ohne `or ""` | `or ""` | `None` im Text → Fehler beim `join` |
| | Splitter auf alle Dokumente zusammen statt pro Dokument | Schleife `for doc in documents` | Chunks über Dokumentgrenzen, Quelle falsch |

### 4 · Embeddings und Normierung

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | **Normierung vergessen** (Chunks oder Frage) | `faiss.normalize_L2(...)` bzw. `normalize_embeddings=True` auf **beiden** Seiten | **still**: Werte > 1, falsche Reihenfolge |
| ★ | Frage mit **anderem** Embedding-Modell als die Chunks | dasselbe Modell | Shape-Fehler oder sinnlose Werte |
| | `vectors.append(...)` statt `extend` | `extend` | Liste von Listen, falsche Shape |
| | `np.array(vectors)` ohne `dtype="float32"` | `dtype="float32"` / `.astype("float32")` | FAISS-Fehler |
| | `x = faiss.normalize_L2(x)` | `faiss.normalize_L2(x)` (in place) | `x` ist `None` |
| | `np.linalg.norm(vectors)` ohne `axis=1, keepdims=True` | `axis=1, keepdims=True` | durch die Gesamtlänge geteilt, falsch normiert |
| | Gemini: Chunks mit `RETRIEVAL_QUERY` | Chunks `RETRIEVAL_DOCUMENT`, Frage `RETRIEVAL_QUERY` | schlechtere Treffer (still) |

### 5 · FAISS und Retrieval

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | `IndexFlatIP(emb.shape[0])` | `shape[1]` (Dimensionen) | Absturz beim `add` |
| ★ | `embedder.encode(query)` bzw. `np.array(...embedding)` ohne `[ ]` | `encode([query])` / `np.array([...])` → Shape `(1, d)` | Absturz in `search` |
| ★ | `for score, idx in zip(scores, indices)` | `zip(scores[0], indices[0])` | Absturz / Arrays statt Zahlen |
| ★ | `k > ntotal` ohne Schutz, `-1` nicht abgefangen | `k = min(k, index.ntotal)`, `if idx == -1: continue` | **still**: `chunks[-1]` = letzter Chunk mehrfach |
| | `chunks[idx]` mit NumPy-Zahl | `chunks[int(idx)]`, `float(score)` | meist ok, aber unsaubere Typen beim Speichern |
| | `add` zweimal ausgeführt | Index neu bauen; `ntotal` prüfen | **still**: Duplikate in den Treffern |
| ★ | `np.argsort(scores)` | `np.argsort(-scores)` | **still**: unähnlichste zuerst |
| | `sort_values("similarity")` | `ascending=False` | **still**: unähnlichste zuerst |
| | `Q @ E` statt `Q @ E.T` | `.T` | `shapes not aligned` |
| | nur Index gespeichert, `chunk_records` nicht | beides speichern, `ntotal == len(...)` prüfen | Treffer ohne Text |
| | `pickle.dump` mit `"w"` | `"wb"` / beim Laden `"rb"` | Fehler (binär) |

### 6 · Schwelle und Verweigerung

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | `scores.mean() < SCHWELLE` | **bester** Treffer: `max()` bzw. `retrieved[0]["similarity"]` | verweigert zu oft (still) |
| | Schwelle aus anderem Modell übernommen | an **diesen** Daten kalibrieren (positive/negative Fragen) | falsche Trennung |
| | Schwelle an zu wenigen Fragen bestimmt | mehr Kalibrierfragen, auch umschriebene | **Fehlalarme** |
| | vage Frage mit Verweigerung behandelt | **Rückfrage** / **Query Rewrite** | unnötige Verweigerung |

### 7 · Prompt

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | **Grounding-Satz fehlt** («Use only the context …») | ergänzen | **still**: **Halluzination**, Allgemeinwissen |
| ★ | Verweigerungssatz frei formuliert («Sag, wenn du es nicht weisst») | **wörtlich** vorgeben: `answer exactly: I don't know based on the provided context.` | Verweigerungsquote nicht zählbar |
| ★ | `{contex}` im Template | `{context}`; Platzhalter = Namen in `.format(...)` | `KeyError` |
| | andere `{ }` im Template (z.B. JSON-Beispiel) | verdoppeln `{{ }}` | `KeyError`/`ValueError` |
| | Kontext in die **System**-Message | System = Regeln, **User** = Kontext + Frage | schlechtere Trennung, Regeln wechseln je Frage |
| | Prompt-Vorlage ohne «Gib nur … zurück» (Eval-Frage, Rewrite) | ergänzen | Einleitung/Erklärung landet in der Suche |
| | Eval-Frage-Prompt ohne «Initiative nennen» | ergänzen | unbeantwortbare Fragen, tiefe hit@k |

### 8 · Generation und Antwort

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | `return answer` (ohne Treffer) | `return answer, retrieved` | **still**: nicht nachprüfbar (Traceability) |
| ★ | `answer = generate_answer(q)` | `answer, used = generate_answer(q)` | Tupel statt Text |
| ★ | Kontext = **alle** Chunks statt der Treffer | nur `retrieved` | Retrieval wirkungslos, Token-Kosten |
| | Kontext = Vektoren statt Texte | **Texte** der Treffer | Unsinn: LLM liest Text |
| | `"\n\n".join(item["chunk_text"] ...)` ohne Quelle | `f"[{item['chunk_id']}] {item['chunk_text']}"` | Quelle verloren, kein Zitat |
| | `answer_question` ruft das LLM auch ohne Treffer auf | `if not hits: return "No evidence found..."` | Antwort ohne Grundlage |

### 9 · Chat-Verlauf (System/User/Assistant)

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | eigene Antwort mit `"role": "user"` angehängt | `"role": "assistant"` | **still**: Modell verwechselt Sprecher |
| ★ | `messages = [{"role": "user", "content": follow_up}]` | `messages.append(...)` (Verlauf behalten) | **still**: Modell kennt den Kontext nicht |
| ★ | `final = answer[:400] + "..."` | nur wenn `len(answer) > 400` | **still**: «…» bei kurzen Antworten |
| | letzte Nachricht ist `assistant` | letzte muss `user` sein | Fehler bzw. keine neue Antwort |
| | `role: "System"` / `"assistent"` | `"system"`, `"assistant"` (klein, englisch) | Fehler 400 |
| | Folgefrage mit **neuem** Retrieval erwartet | Folgefrage nutzt den Kontext der ersten User-Nachricht | Missverständnis (Teil A) |

### 10 · Knowledge Graph

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | `graph.successors("topic:" + topic)` | `predecessors` (Kanten zeigen **von** der Initiative weg) | **still**: leere Liste |
| ★ | `ids.append(node)` mit Präfix `"chunk:"` | `node.replace("chunk:", "")` | **still**: keine ID passt, keine Treffer |
| ★ | Datum `"28.02.2016"` als Text verglichen | Format `JJJJ-MM-TT` oder echte Datumswerte | **still**: falsche Initiativen |
| | `date_from < vote_date < date_to` (ohne `=`) | `<=` | Randtag fehlt |
| | Jahr als Zahl mit Text verglichen (`2016 <= "2016-02-28"`) | `date[:4] == str(year)` oder `.startswith(str(year))` | `TypeError` |
| | Graph-Filter **nach** der Vektorsuche (nur Top 5 filtern) | **zuerst** filtern, dann suchen (`allowed_chunk_ids`) | zu wenige Treffer |
| | Knotenname `"topic:Steuern"` statt `"topic:steuern"` | exakt wie in den Metadaten | `NetworkXError` / leer |

### 11 · Evaluation

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | `hit = row["initiative"] in retrieved_initiatives` | `row["chunk_id"] in retrieved_chunk_ids` | **still**: hit@k zu gut |
| ★ | `precision = ... / len(relevant)` | `/ K` | das wäre Recall |
| ★ | `recall = gefunden / k` | `/ len(relevant)` | das wäre Precision |
| | Rewrite-Vergleich mit anderem K oder anderen Fragen | alles gleich lassen, nur **eine** Sache ändern | unfairer Vergleich |
| | Übereinstimmung inkl. `refusal`-Zeilen | refusals zuerst entfernen | `nan` / falscher Anteil |
| | `pd.crosstab(choice, human_label)` | `crosstab(human_label, choice)`: Zeilen = Referenz | vertauschte Lesart |
| ★ | `zitat in kontext` vertauscht | kurz **in** lang | **still**: alle `False` |
| | Zahlen mit Hochkomma (`12'000`) nicht bereinigt | `.replace("'", "")` vor `re.findall` | 12 und 000 als erfundene Zahlen |
| | `random.sample` ohne `random.seed` | `random.seed(7)` | jedes Mal andere Stichprobe |
| | Reranking erwartet Gold-Chunk, der nicht unter den Kandidaten ist | erst mehr Kandidaten holen | Reranking kann nichts zurückholen |

### 12 · Python/pandas allgemein (aus Block T)

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| | `df["a"] = df["b"] = df["c"]` statt `==` | `df["a"] = df["b"] == df["c"]` | Zuweisung statt Vergleich |
| | `(x > 128).mean` ohne `()` | `.mean()` | Methode statt Zahl |
| | `x > 128.mean()` (Klammern) | `(x > 128).mean()` | Fehler |
| | `"Ferientage" in text` bei Kleinschreibung im Text | beide Seiten `.lower()` | **still**: `False` |
| | `merge` ohne `how=` | `how="left"` wenn keine Zeile verloren gehen darf | **still**: Zeilen fehlen |

## Die 10 wichtigsten stillen Fehler (auswendig)

1. **Normierung vergessen** → Werte > 1, falsche Reihenfolge
2. **`-1` nicht abgefangen** / `k > ntotal` → letzter Chunk mehrfach
3. **`argsort` ohne Minus** → unähnlichste zuerst
4. **Grounding-Satz fehlt** → Halluzination
5. **Quelle nicht mitgeführt** / `retrieved` nicht zurückgegeben → nicht nachprüfbar
6. **Chunk > Token-Limit** → Truncation
7. **`successors` statt `predecessors`** bzw. Präfix nicht entfernt → keine Kandidaten
8. **Datum als `TT.MM.JJJJ`** → falscher Zeitfilter
9. **hit mit Initiative statt Chunk** → Kennzahl zu gut
10. **Antwort als `user` angehängt** / Verlauf neu erstellt → Gespräch kaputt

---
# TEIL 4a · Code zum Ausführen (W01–W17, V01–V25)

## Übersicht

| Nr. | Rezept | Stichwörter |
|---|---|---|
| W01 | Dokumente einlesen (Text, PDF) | Dokument lesen, read_text, pypdf, PdfReader, extract_text, Seiten, encoding |
| W02 | In Chunks zerlegen | Chunking, chunk_size, chunk_overlap, RecursiveCharacterTextSplitter, split_text, Überlappung, chunk_id |
| W03 | Cosine-Similarity: Formel und Abkürzung | Cosine, Similarity, Ähnlichkeit, Skalarprodukt, np.dot, norm, normieren, normalize_L2, IndexFlatIP |
| W04 | Ähnlichkeit zu allen Chunks und Top-k | Top-k, top_k, argsort, Retrieval, suche, Matrixmultiplikation, ähnlichste Chunks, Rang |
| W05 | Ähnlichkeitsmatrix für alle Fragen | alle Fragen, Matrix, Q @ E.T, Ähnlichkeitsmatrix, Heatmap-Tabelle |
| W06 | Hit Rate / Recall@k gegen Gold-Chunks | Hit Rate, Recall@k, Gold-Chunk, gold_chunk_ids, Treffer, Retrieval bewerten, Rang des Gold-Chunks |
| W07 | Schwelle für «Ich weiss es nicht» | Schwelle, Threshold, verweigern, refusal, I don't know, max similarity, keine Antwort |
| W08 | Kontext mit Quellenangabe zusammensetzen | Kontext, context, Grounding, Quellenangabe, provenance, Kopfzeile, join, abgerufene Chunks |
| W09 | Grounding-Prompt bauen und füllen | Prompt, PROMPT_TEMPLATE, format, Platzhalter, nur Kontext, Verweigerungssatz, Rolle, kein eigenes Wissen |
| W10 | Verweigerungsquote zählen | Verweigerung, refusal rate, Quote, == VERWEIGERUNG, verweigert, I don't know zählen |
| W11 | Belegzitat im Kontext prüfen | Beleg, evidence, Zitat, wörtlich, in, apply, axis=1, Halluzination prüfen, gefunden |
| W12 | Erfundene Zahlen finden | Zahlen, Halluzination, erfunden, re.findall, Mengen, difference, Zahlencheck, Hochkomma |
| W13 | Vage Fragen umformulieren | vage, Tell me more, Erzähl mir mehr, umformulieren, rewrite, letzte Frage, Verlauf, Follow-up |
| W14 | Modelle vergleichen (mit und ohne Quelle) | Modellvergleich, Anbieter, mit Quelle, ohne Quelle, pivot, korrekt, Grounding wirkt, Benchmark |
| W15 | Decisions: Wahrscheinlichkeiten und Schwellen | Decisions, predicate, probability, refusal, Schwelle, kalibriert, Decision Model, unsicher, 0.5 |
| W16 | Vier API-Aufrufe im Vergleich (nur lesen) | API, Gemini, OpenAI, DeepInfra, Anthropic, base_url, Ollama, generate_content, responses.create, chat.completions, messages.create, blocks, Decisions API, requests.post |
| W17 | Plain LLM, RAG oder Fine-tuning? | Entscheidung, RAG, Fine-tuning, Plain LLM, wann RAG, Grounding nötig, Auswahl |
| V01 | Tokens zählen und Tokenizer vergleichen | Token, Tokenizer, tokenizer, input_ids, convert_ids_to_tokens, WordPiece, SentencePiece, ##, ▁, Wortstück |
| V02 | Token-Limit prüfen (Truncation) | max_seq_length, Token-Limit, truncation, abgeschnitten, chunk_size, Zeichen vs Tokens |
| V03 | One-Hot vs. Embedding | One-Hot, one_hot, keine Ähnlichkeit, Stichwortsuche, Bedeutung aus Kontext, semantisch |
| V04 | Ähnlichkeitsmasse: Cosine, Euklid (L2), Manhattan (L1) | Cosine Similarity, euklidische Distanz, L2, Manhattan, L1, Winkel, Distanz, normieren, linalg.norm |
| V05 | Chunks einbetten und FAISS-Index bauen | SentenceTransformer, encode, normalize_embeddings, float32, IndexFlatIP, add, ntotal, shape, Embedding |
| V06 | Index und Chunks speichern und laden | faiss.write_index, faiss.read_index, pickle, dump, load, wb, rb, speichern, laden, Kernel-Absturz |
| V07 | retrieve_texts: korrekter Retriever (4 typische Fehler) | retrieve_texts, index.search, scores[0], indices[0], encode([query]), -1, k > ntotal, min(k, ntotal), Retriever reparieren |
| V08 | Proben-Tabelle: beste Similarity je Frage | probe, direct, paraphrase, german, out_of_scope, beste Similarity, Similarity is not relevance |
| V09 | Distance Thresholding: Schwelle kalibrieren | Schwelle, Threshold, Distance Thresholding, positiv, negativ, kalibrieren, Mindestwert, max, min, Fehlalarm |
| V10 | Knowledge Graph aus Metadaten bauen | networkx, nx.DiGraph, add_node, add_edge, kind, relation, voted_on, addresses, has_chunk, Knoten, Kanten |
| V11 | Kanten folgen und graph_candidates (Thema, Datum) | predecessors, successors, rückwärts, vorwärts, graph_candidates, date_from, date_to, Datum als Text, JJJJ-MM-TT |
| V12 | Graph-Filter + Vektorsuche (und dasselbe mit pandas) | allowed_chunk_ids, vector_search, Filter, Metadatenfilter, GraphRAG, explode, isin, ohne networkx |
| V13 | hit@k und precision@k | hit@k, hit, precision@k, precision, Gold-Chunk, gold_chunk_id, eval, mean, Evaluation, Retrieval bewerten |
| V14 | Precision@k und Recall@k mit einer Menge relevanter Chunks | Recall, recall@k, Precision, relevant, alle relevanten, top-3, top-6, Konfiguration vergleichen |
| V15 | Original vs. Rewrite (oder zwei Konfigurationen) vergleichen | Rewrite, Query Rewriting, vergleichen, merge, suffixes, geändert, Konfiguration, fairer Vergleich |
| V16 | Hybrid Search: Vektor + Stichwort | Hybrid Search, keyword, Stichwortsuche, keyword_score, BM25, exakter Begriff, Gewichtung, alpha, kombiniert |
| V17 | Query Expansion / HyDE: Rang des Gold-Chunks | HyDE, Hypothetical Document Embeddings, Query Expansion, hypothetische Antwort, Rang, index, argsort |
| V18 | Cross-Encoder Reranking | Reranking, Cross-Encoder, ce_score, second opinion, mehr Kandidaten, neu sortieren, Bi-Encoder |
| V19 | Chat Completions: System- und User-Message | messages, role, system, user, chat.completions.create, max_tokens, choices[0].message.content, DeepInfra, base_url |
| V20 | Folgefrage mit Verlauf und Kürzen | Folgefrage, follow-up, Verlauf, append, assistant, stateless, zustandslos, multi-turn, kürzen, [:400], ... |
| V21 | Decision Model mit choice: Aufruf und Refusal | Decisions API, choice, predicate, grounding_question, SUPPORTED, CONTRADICTED, INSUFFICIENT_EVIDENCE, confidence, probabilities, refusal, requests.post |
| V22 | Modell gegen menschliche Labels: Übereinstimmung, Kreuztabelle, Konfidenz | human_label, Übereinstimmung, accuracy, crosstab, Kreuztabelle, Abweichung, confidence, Schwelle 0.8, Prüfung durch Person |
| V23 | Evidence Log und vier Verdicts | Evidence Log, Verdict, Supported, Contradicted, Unsupported, Unknowable, Werturteil, Claim, Passage |
| V24 | Prompt-Vorlagen: Eval-Fragen generieren und Query Rewrite | QUESTION_PROMPT, REWRITE_PROMPT, format, {text}, {question}, Eval-Fragen generieren, random.seed, Referenzdatensatz |
| V25 | Welche Verbesserung wofür? (Übersicht) | Query Rewrite, Query Expansion, HyDE, Subquestions, Query Planning, Hybrid Search, Reranking, Threshold, ANN, Graph, verbessern |

---
# Woche 11

## Setup W11

```python
# Benötigte Bibliotheken importieren.
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Datenordner der Offline-Übungen.
DATA = Path.cwd() / "data_AP02" / "w11" / "data"
if not (DATA / "chunks.csv").exists():
    DATA = Path.cwd() / "PRUEFUNG_Nachschlagen" / "data_AP02" / "w11" / "data"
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
```

---
## W01 · Dokumente einlesen (Text, PDF)

**Stichwörter:** Dokument lesen, read_text, pypdf, PdfReader, extract_text, Seiten, encoding

**Typische Aufgabe:** «Lesen Sie die Dokumente in `data` ein.»

```python
# Textdateien (md, txt): encoding angeben, sonst gehen Umlaute kaputt.
dokumente = [{"quelle": p.name, "text": p.read_text(encoding="utf-8")}
             for p in sorted(DOKUMENTE.glob("*.md"))]
print([(d["quelle"], len(d["text"])) for d in dokumente])

# PDF: alle Seiten lesen und verbinden (so in der Original-Übung).
#   from pypdf import PdfReader
#   def pdf_text(pfad):
#       reader = PdfReader(str(pfad))
#       return "\n".join(seite.extract_text() or "" for seite in reader.pages).strip()
# «or ""» ist nötig, weil extract_text() bei einer leeren Seite None liefert.
```

---
## W02 · In Chunks zerlegen

**Stichwörter:** Chunking, chunk_size, chunk_overlap, RecursiveCharacterTextSplitter, split_text, Überlappung, chunk_id

**Typische Aufgabe:** «Wählen Sie CHUNK_SIZE und CHUNK_OVERLAP und begründen Sie.» (TODO 1)

```python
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
```

**Begründung im Prüfungsstil:** Zu klein = ein Chunk enthält nur den halben Gedanken, dem Modell fehlt Kontext. Zu gross = viel unpassender Text im Prompt, mehr Tokens, Information in der Mitte wird weniger zuverlässig genutzt. Überlappung 10–20 %, immer kleiner als die Chunk-Grösse.

---
## W03 · Cosine-Similarity: Formel und Abkürzung

**Stichwörter:** Cosine, Similarity, Ähnlichkeit, Skalarprodukt, np.dot, norm, normieren, normalize_L2, IndexFlatIP

**Typische Aufgabe:** «Berechnen Sie die Ähnlichkeit zwischen Frage und Chunk.»

```python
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
```

**Falle (Teil B):** Skalarprodukt ohne Normieren verwenden. **Erkennbar an:** ein Wert über 1. In der Original-Übung erledigt `faiss.normalize_L2(vektoren)` das Normieren, und der Index heisst darum `IndexFlatIP` («inner product»).

---
## W04 · Ähnlichkeit zu allen Chunks und Top-k

**Stichwörter:** Top-k, top_k, argsort, Retrieval, suche, Matrixmultiplikation, ähnlichste Chunks, Rang

**Typische Aufgabe:** «Geben Sie die drei ähnlichsten Abschnitte aus.» (TODO 2)

```python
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
```

**Fallen (Teil B):** `np.argsort(sim)` ohne Minus liefert die **unähnlichsten** Chunks; `sort_values()` ohne `ascending=False` ebenso. **Merksatz:** Hohe Ähnlichkeit heisst «gleiches Thema», nicht «enthält die Antwort».

---
## W05 · Ähnlichkeitsmatrix für alle Fragen

**Stichwörter:** alle Fragen, Matrix, Q @ E.T, Ähnlichkeitsmatrix, Heatmap-Tabelle

**Typische Aufgabe:** «Welche Frage trifft welchen Abschnitt?»

```python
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
```

---
## W06 · Hit Rate / Recall@k gegen Gold-Chunks

**Stichwörter:** Hit Rate, Recall@k, Gold-Chunk, gold_chunk_ids, Treffer, Retrieval bewerten, Rang des Gold-Chunks

**Typische Aufgabe:** «Steht der richtige Abschnitt unter den ersten k Treffern?»

```python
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
```

**Was die Kennzahl misst:** nur die **Suche**, nicht die Antwort. Tiefe Hit Rate → an Chunking, Embedding-Modell oder `top_k` arbeiten; ein besserer Prompt hilft nicht. Hohe Hit Rate heisst nicht, dass die Antworten stimmen.

---
## W07 · Schwelle für «Ich weiss es nicht»

**Stichwörter:** Schwelle, Threshold, verweigern, refusal, I don't know, max similarity, keine Antwort

**Typische Aufgabe:** «Wie verhindern Sie, dass das System bei dünner Grundlage antwortet?» (TODO 4)

```python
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
print("\nF6 ->", antwort)
```

**Zwei Gründe, warum die Schwelle allein nicht genügt:** Sie ist ein Erfahrungswert und gilt nur für diese Daten und dieses Embedding-Modell. Und eine Frage, deren Antwort **fast** in den Unterlagen steht, erhält eine hohe Ähnlichkeit. Darum zusätzlich die Anweisung im Prompt. **Falle (Teil B):** `mean()` statt `max()`.

---
## W08 · Kontext mit Quellenangabe zusammensetzen

**Stichwörter:** Kontext, context, Grounding, Quellenangabe, provenance, Kopfzeile, join, abgerufene Chunks

**Typische Aufgabe:** «Setzen Sie den Kontext für den Prompt zusammen.»

```python
def kontext_bauen(frage_id, top_k=3):
    treffer = (df_retrieval[(df_retrieval["frage_id"] == frage_id) & (df_retrieval["rang"] <= top_k)]
               .merge(df_chunks, on="chunk_id"))
    teile = [f"[{z['chunk_id']} | {z['quelle']} | {z['abschnitt']}]\n{z['text']}"
             for _, z in treffer.iterrows()]
    return "\n\n".join(teile)


print(kontext_bauen("F4")[:400])

# Ohne Quellenangabe (wie in der Original-Übung), wenn die Aufgabe nur den Text verlangt:
# context = "\n\n".join(treffer["text"])
```

**Falle (Teil B):** Kontext aus **allen** Chunks statt aus den abgerufenen (`df_chunks["text"]` statt der Treffer) — dann ist das Retrieval wirkungslos. **Erkennbar an:** Die Ausgabe nennt mehr Abschnitte als `top_k`. Zweite Falle: Filter `rang <= top_k` vergessen, wenn die Datei mehr Ränge enthält.

---
## W09 · Grounding-Prompt bauen und füllen

**Stichwörter:** Prompt, PROMPT_TEMPLATE, format, Platzhalter, nur Kontext, Verweigerungssatz, Rolle, kein eigenes Wissen

**Typische Aufgabe:** «Schreiben Sie die Anweisung oberhalb von Context.» (TODO 3)

```python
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
kontext = "\n\n".join(treffer.merge(df_chunks, on="chunk_id")["text"])
frage = df_fragen.loc[df_fragen["frage_id"] == "F4", "frage"].iloc[0]

prompt = PROMPT_TEMPLATE.format(kontext=kontext, frage=frage)
print(prompt[:260])
```

**Vier Teile, die in die Anweisung gehören:** Rolle und Zielgruppe · Aufgabe, Sprache, Länge · nur den Kontext verwenden, kein eigenes Wissen · bei dünner Grundlage **wörtlich** den vorgegebenen Satz.

**Checkliste Prompt-Fehler (Teil B):** (1) «ergänze aus deinem Wissen» hebt das Grounding auf; (2) Verweigerungssatz fehlt oder ist nicht wörtlich vorgegeben (dann nicht zählbar); (3) Platzhalter fehlt oder heisst anders → `KeyError`; (4) geschweifte Klammern im übrigen Text nicht verdoppelt (`{{`); (5) Sprache oder Länge widerspricht der Aufgabe.

---
## W10 · Verweigerungsquote zählen

**Stichwörter:** Verweigerung, refusal rate, Quote, == VERWEIGERUNG, verweigert, I don't know zählen

**Typische Aufgabe:** «Wie oft verweigert das System?»

```python
d = df_antworten.merge(df_fragen[["frage_id", "typ"]], on="frage_id")

# Genauer Vergleich, weil der Satz im Prompt wörtlich vorgegeben ist.
d["verweigert"] = d["antwort"] == VERWEIGERUNG
print(d.groupby("variante")["verweigert"].agg(["sum", "mean"]).round(3))

# Verhält sich das System richtig? Soll-Ist-Vergleich.
d["soll_verweigern"] = d["typ"].isin(["luecke", "vage", "ausserhalb"])
d["richtig"] = d["verweigert"] == d["soll_verweigern"]
print("\n", d.groupby("variante")["richtig"].mean().round(3).to_string())
```

**Falle (Teil B):** `str.contains("nicht")` statt `==`: zählt auch «nicht möglich» und «nicht übernommen» als Verweigerung. **Achtung:** Diese Kennzahl misst nur das **Verhalten**, nicht den Inhalt der Antwort.

---
## W11 · Belegzitat im Kontext prüfen

**Stichwörter:** Beleg, evidence, Zitat, wörtlich, in, apply, axis=1, Halluzination prüfen, gefunden

**Typische Aufgabe:** «Prüfen Sie, ob das Zitat wörtlich im Kontext steht.»

```python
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

print("\nBeleg stammt aus:", quelle_des_belegs(d["beleg"].iloc[0]))
```

**Falle (Teil B):** `kontext in beleg` (Richtung vertauscht) → alles `False`. **Grenze (Teil A):** Ein gefundenes Zitat belegt nur den Wortlaut, nicht dass es die Antwort stützt oder aus dem richtigen Abschnitt stammt. `re.escape()` ist nötig, weil der Beleg Sonderzeichen enthalten kann.

---
## W12 · Erfundene Zahlen finden

**Stichwörter:** Zahlen, Halluzination, erfunden, re.findall, Mengen, difference, Zahlencheck, Hochkomma

**Typische Aufgabe:** «Finden Sie Angaben, die nicht im Kontext stehen.»

```python
kontexte, fragen = {}, {}
for _, z in df_fragen.iterrows():
    ids = df_retrieval[(df_retrieval["frage_id"] == z["frage_id"]) & (df_retrieval["rang"] <= 3)]["chunk_id"]
    kontexte[z["frage_id"]] = " ".join(df_chunks.set_index("chunk_id").loc[ids, "text"])
    fragen[z["frage_id"]] = z["frage"]


def zahlen(text):
    # Hochkommas entfernen (12'000 -> 12000), dann ganze Zahlen suchen.
    return set(re.findall(r"\b\d+\b", str(text).replace("'", "")))


d = df_antworten.copy()
# Zahlen der Frage abziehen, sonst Fehlalarm (die Frage nennt «52 Jahren»).
d["erfunden"] = d.apply(
    lambda z: sorted(zahlen(z["antwort"]) - zahlen(kontexte[z["frage_id"]]) - zahlen(fragen[z["frage_id"]]),
                     key=int), axis=1)
print(d[d["erfunden"].str.len() > 0][["frage_id", "variante", "erfunden"]].to_string(index=False))
```

**Grenze (Teil A):** Die Prüfung findet nur Zahlen, die **gar nicht** im Kontext stehen. Eine Zahl aus dem **falschen Teil** des Kontexts (z.B. 100 Prozent von den Fachkursen statt 80 Prozent beim CAS) bleibt unentdeckt; die findet nur die Belegprüfung oder ein Mensch.

---
## W13 · Vage Fragen umformulieren

**Stichwörter:** vage, Tell me more, Erzähl mir mehr, umformulieren, rewrite, letzte Frage, Verlauf, Follow-up

**Typische Aufgabe:** «Verbessern Sie vage Nachfragen.» (TODO 5)

```python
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
print("\nF7 (vage):", best["F7"], "| F9 (umformuliert):", best["F9"])
```

**Grenze (gehört in die Antwort):** Der Vergleich prüft auf **genaue** Übereinstimmung mit einer kurzen Liste; «Erzähl mir ein bisschen mehr» fällt durch. `any(m in normalisiert for m in muster)` ist robuster, erzeugt aber Fehlalarme. Und «mehr zum letzten Thema» ist eine Vermutung: bei einem Themenwechsel falsch.

---
## W14 · Modelle vergleichen (mit und ohne Quelle)

**Stichwörter:** Modellvergleich, Anbieter, mit Quelle, ohne Quelle, pivot, korrekt, Grounding wirkt, Benchmark

**Typische Aufgabe:** «Vergleichen Sie die Antworten der Anbieter.» (LLM-Intro, Abschnitte A und B)

```python
print(df_modelle.groupby("variante")["korrekt"].agg(["sum", "count", "mean"]).round(3))
print()
print(df_modelle.pivot(index="anbieter", columns="variante", values="korrekt"))
print()
print(df_modelle.groupby("anbieter")["sekunden"].mean().round(2).sort_values().to_string())
```

**Kernaussage:** Interne Reglemente kamen in keinem Training vor, also kann **kein** Modell die Frage aus seinen Gewichten beantworten, auch kein grösseres. Was hilft, ist die richtige Information zur Antwortzeit (Grounding), nicht ein besseres Modell.

**Darum sagt ein Benchmark-Rang nichts** darüber, ob ein Modell **unsere** Quellen kennt oder ob es zugibt, etwas nicht zu wissen. **Weitere Kriterien für die Modellwahl:** wo die Daten bearbeitet werden (bei HR-Daten entscheidend), Kosten, Zugang (nur API / offene Gewichte / vollständig offen), Lizenz, Stabilität der Version, offengelegte Werte.

---
## W15 · Decisions: Wahrscheinlichkeiten und Schwellen

**Stichwörter:** Decisions, predicate, probability, refusal, Schwelle, kalibriert, Decision Model, unsicher, 0.5

**Typische Aufgabe:** «Lesen und beurteilen Sie die Wahrscheinlichkeiten.» (LLM-Intro, Decisions)

```python
d = df_decisions.copy()

# refusal zuerst abfangen: dort gibt es keine Wahrscheinlichkeit.
d["entscheid"] = np.where(d["type"] == "refusal", "keine Antwort",
                          np.where(d["probability"] >= 0.5, "ja", "nein"))

# Dreistufig: automatisch ja / automatisch nein / durch eine Person prüfen.
d["vorgehen"] = np.where(d["type"] == "refusal", "manuell",
                 np.where(d["probability"] >= 0.9, "automatisch ja",
                  np.where(d["probability"] <= 0.1, "automatisch nein", "manuell")))
print(d[["name", "type", "probability", "entscheid", "vorgehen"]].to_string(index=False))
```

**Unterschied zum generativen Modell:** Es schreibt seine Unsicherheit als Text («ich bin ziemlich sicher»), und diese Angabe ist **nicht kalibriert**. Das Decision Model vergibt eine Wahrscheinlichkeit über eine **feste Menge erlaubter Antworten**: damit lassen sich Schwellen setzen, es ist schnell und braucht für neue Fragen kein Nachtrainieren.

**Fallen (Teil B):** `probability` beim Typ `refusal` lesen (ist leer); nur mit 0.5 arbeiten, statt einen unsicheren Bereich an Personen zu geben. Eine Wahrscheinlichkeit bleibt eine Schätzung und ist am Text zu prüfen.

---
## W16 · Vier API-Aufrufe im Vergleich (nur lesen)

**Stichwörter:** API, Gemini, OpenAI, DeepInfra, Anthropic, base_url, Ollama, generate_content, responses.create, chat.completions, messages.create, blocks, Decisions API, requests.post

**Typische Aufgabe:** In der Prüfung wird **kein** Modell aufgerufen. Das Muster musst du lesen und Fehler darin erkennen können.

```python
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
antwort = "\n".join(b.text for b in response.content if b.type == "text")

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
```

**Was in jedem Aufruf gleich ist:** Client erstellen, Prompt senden, Text zurückgeben. **Worauf Teil B zielt:** vertauschte Parameter (`contents` / `input` / `messages`), falsches Ausgabefeld (`output_text` / `choices[0].message.content` / Blöcke), Key im Code statt aus `.env`, `base_url` vergessen, `max_tokens` zu klein (Antwort bricht ab, JSON wird ungültig), `normalize_L2` vergessen.

---
## W17 · Plain LLM, RAG oder Fine-tuning?

**Stichwörter:** Entscheidung, RAG, Fine-tuning, Plain LLM, wann RAG, Grounding nötig, Auswahl

**Typische Aufgabe:** «Welche Option passt zu diesem Vorhaben?» (Konzeptfrage)

```python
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
```

**Merksatz:** RAG ändert das **Wissen zur Antwortzeit**, Fine-tuning das **Verhalten**. Eine Frage nach dem internen Reglement ist immer RAG, nie Fine-tuning. Vor dem Fine-tuning zuerst einen Prompt mit JSON Schema (Woche 10) messen.

---
# Woche 12

## Setup W12

```python
# Benötigte Bibliotheken importieren.
import json
import os
import pickle
import re
import sys
from pathlib import Path

import faiss
import networkx as nx
import numpy as np
import pandas as pd

# Datenordner bestimmen.
DATA = Path.cwd() / "data_AP02" / "w12" / "data"
if not (DATA / "es_chunks.csv").exists():
    DATA = Path.cwd() / "PRUEFUNG_Nachschlagen" / "data_AP02" / "w12" / "data"
sys.path.insert(0, str(DATA.parent))
from attrappen import FakeChatClient, SimEmbedder, fake_post, tokens_schaetzen

META = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
ES_DIMS, AB_DIMS = META["es_dims"], META["ab_dims"]
REFUSAL = META["refusal_sentence"]

# ---------- Teil Esports (wie RAG-and-embeddings) ----------
df_es_docs = pd.read_csv(DATA / "es_documents.csv")        # 5 Berichte als Volltext
df_es_chunks = pd.read_csv(DATA / "es_chunks.csv")         # Chunks 500/75
df_es_queries = pd.read_csv(DATA / "es_queries.csv")       # Test- und Probe-Fragen
df_es_tokens = pd.read_csv(DATA / "es_tokens.csv")         # Tokenizer-Beispiele
ES_MODELS = json.loads((DATA / "es_models.json").read_text(encoding="utf-8"))

chunk_records = df_es_chunks[["source", "chunk_id", "chunk_text"]].to_dict("records")
embedding_model = SimEmbedder.esports(DATA)                # Attrappe für SentenceTransformer
deepinfra_client = FakeChatClient(DATA / "es_chat.json")   # Attrappe für den DeepInfra-Client
DEEPINFRA_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"

# ---------- Teil Abstimmung (wie RAG-graphs-and-eval) ----------
with open(DATA / "ab_initiatives.json", encoding="utf-8") as f:
    initiatives = json.load(f)
df_ab_chunks = pd.read_csv(DATA / "ab_chunks.csv")         # Chunks 1000/150, 10 Initiativen
df_ab_queries = pd.read_csv(DATA / "ab_queries.csv").fillna("")
df_ab_rerank = pd.read_csv(DATA / "ab_rerank.csv")         # Cross-Encoder-Scores (simuliert)
df_ab_decisions = pd.read_csv(DATA / "ab_decisions.csv")   # Urteile des Decision Models
df_ab_evidence = pd.read_csv(DATA / "ab_evidence.csv").fillna("")

# chunks und chunk_vectors heissen wie im Original.
chunks = [{"chunk_id": r.chunk_id, "initiative": r.initiative, "text": r.chunk_text}
          for r in df_ab_chunks.itertuples()]
chunk_vectors = pd.read_csv(DATA / "ab_emb_chunks.csv")[AB_DIMS].to_numpy(dtype="float32")
_q = pd.read_csv(DATA / "ab_emb_queries.csv").merge(df_ab_queries, on="query_id")
_Q_VEKTOR = {getattr(r, r.variante): np.array([getattr(r, d) for d in AB_DIMS], dtype="float32")
             for r in _q.itertuples()}


def embed_question(text):
    """Attrappe für embed_texts([text], "RETRIEVAL_QUERY")[0]: normierter Frage-Vektor."""
    return _Q_VEKTOR[text]


def vector_search(question, allowed_chunk_ids=None, k=5):
    """Wie im Original: die k ähnlichsten Chunks, optional nur aus allowed_chunk_ids."""
    scores = chunk_vectors @ embed_question(question)
    hits = []
    for i in np.argsort(-scores):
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


pd.set_option("display.width", 130)
pd.set_option("display.max_colwidth", 70)
print("Esports:", df_es_chunks.shape, "| Fragen:", df_es_queries.shape)
print("Abstimmung:", df_ab_chunks.shape, "| Vektoren:", chunk_vectors.shape, "| Fragen:", df_ab_queries.shape)
```

---
## V01 · Tokens zählen und Tokenizer vergleichen

**Stichwörter:** Token, Tokenizer, tokenizer, input_ids, convert_ids_to_tokens, WordPiece, SentencePiece, ##, ▁, Wortstück

**Typische Aufgabe:** «Vergleichen Sie die Tokenisierung der beiden Modelle. Welches Modell wählen Sie?» (Original TODO 2)

```python
# Daten: eine Zeile pro Text und Modell, Tokens mit | getrennt.
tabelle = df_es_tokens.pivot_table(index="text_id", columns="model", values="n_tokens")
print(tabelle)

# Wortstücke zählen: WordPiece "##" = Fortsetzung, SentencePiece "▁" = Wortanfang.
def fortsetzungen(tokens, model):
    t = tokens.split("|")
    if "MiniLM-L6" in model:
        return sum(x.startswith("##") for x in t)
    return sum(not x.startswith("▁") and x.isalnum() for x in t)

print(df_es_tokens.assign(fortsetzungen=[fortsetzungen(t, m) for t, m in
                                         zip(df_es_tokens["tokens"], df_es_tokens["model"])])
      [["text_id", "model", "n_tokens", "fortsetzungen"]].to_string(index=False))

# So im Original (mit echtem Modell, nur lesen):
#   token_ids = model.tokenizer(text)["input_ids"]
#   tokens = model.tokenizer.convert_ids_to_tokens(token_ids)
#   print(len(tokens), tokens[:25])
```

**Merksätze:** Modelle sehen **Tokens**, nicht Wörter; jedes Modell hat seinen **eigenen Tokenizer**. `[CLS]`/`[SEP]`
bzw. `<s>`/`</s>` sind Sondertokens. Viele Wortstücke = Bedeutung schwerer zu erfassen. Deutsche Fragen an ein rein
englisches Modell → viele `##`-Stücke → mehrsprachiges Modell wählen.

---
## V02 · Token-Limit prüfen (Truncation)

**Stichwörter:** max_seq_length, Token-Limit, truncation, abgeschnitten, chunk_size, Zeichen vs Tokens

**Typische Aufgabe:** «Begründen Sie CHUNK_SIZE mit dem Token-Limit des Modells.» (Original TODO 1)

```python
LIMIT = 128                       # max_seq_length des mehrsprachigen Modells (ES_MODELS)
n_tok = df_es_chunks["chunk_text"].apply(lambda t: tokens_schaetzen(t, "multilingual"))
print("Chunks:", len(n_tok), "| max:", n_tok.max(), "| über Limit:", (n_tok > LIMIT).sum(),
      "| Anteil:", round((n_tok > LIMIT).mean(), 2))

# Im Original (echtes Modell):
#   print(model.max_seq_length)                                   # 256 bzw. 128
#   n = [len(model.tokenizer(t)["input_ids"]) for t in chunk_texts]
```

`chunk_size` zählt **Zeichen**, das Modell **Tokens** (englisch grob 4 Zeichen pro Token). Was über
`max_seq_length` liegt, wird **ohne Fehlermeldung abgeschnitten** und ist nicht mehr auffindbar (**stiller
Fehler**). all-MiniLM-L6-v2: 256, paraphrase-multilingual-MiniLM-L12-v2: 128, beide 384 Dimensionen.

---
## V03 · One-Hot vs. Embedding

**Stichwörter:** One-Hot, one_hot, keine Ähnlichkeit, Stichwortsuche, Bedeutung aus Kontext, semantisch

**Typische Aufgabe:** «Warum findet One-Hot ‹Ehe› und ‹Heirat› nicht als ähnlich?»

```python
vokabular = ["ehe", "familie", "heirat", "rente", "steuer"]

def one_hot(wort, vokabular):
    return np.array([1.0 if w == wort else 0.0 for w in vokabular])

a, b = one_hot("ehe", vokabular), one_hot("heirat", vokabular)
print(a, b, "Cosine:", a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
```

One-Hot: jedes Wort eine eigene Achse → verschiedene Wörter immer **senkrecht** (Cosine 0), **keine Ähnlichkeit**.
Embeddings lernen Bedeutung aus dem **Kontext** («bank» am Fluss vs. Geldinstitut) und geben ähnlichen Bedeutungen
ähnliche Vektoren.

---
## V04 · Ähnlichkeitsmasse: Cosine, Euklid (L2), Manhattan (L1)

**Stichwörter:** Cosine Similarity, euklidische Distanz, L2, Manhattan, L1, Winkel, Distanz, normieren, linalg.norm

**Typische Aufgabe:** «Berechnen Sie die Ähnlichkeit von Query [50, 10] zu [48, 12] und [12, 48].»

```python
query, answer, wrong = np.array([50, 10]), np.array([48, 12]), np.array([12, 48])

def cosine(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))   # Winkel: grösser = ähnlicher

def l2(a, b):
    return np.linalg.norm(a - b)                              # Luftlinie: kleiner = ähnlicher

def l1(a, b):
    return np.abs(a - b).sum()                                # Summe je Achse: kleiner = ähnlicher

for name, v in [("answer", answer), ("wrong", wrong)]:
    print(name, round(cosine(query, v), 4), round(l2(query, v), 2), l1(query, v))

# Normiert: Skalarprodukt = Cosine, und L2² = 2 - 2·cos (gleiche Reihenfolge)
qn, an = query / np.linalg.norm(query), answer / np.linalg.norm(answer)
print("normiert:", round(qn @ an, 4), round(np.linalg.norm(qn - an) ** 2, 4), round(2 - 2 * (qn @ an), 4))
```

**Falle:** Similarity → absteigend sortieren, Distanz → aufsteigend. Bei unterschiedlich langen Vektoren urteilen
Cosine und L2 verschieden; nach dem Normieren gleich.

---
## V05 · Chunks einbetten und FAISS-Index bauen

**Stichwörter:** SentenceTransformer, encode, normalize_embeddings, float32, IndexFlatIP, add, ntotal, shape, Embedding

**Typische Aufgabe:** «Betten Sie die Chunks ein und bauen Sie den Index.» (Original Schritt 4)

```python
chunk_texts = [item["chunk_text"] for item in chunk_records]
chunk_embeddings = embedding_model.encode(
    chunk_texts,
    convert_to_numpy=True,
    normalize_embeddings=True,          # Länge 1 -> Inner Product = Cosine
).astype("float32")                     # FAISS verlangt float32
print("shape:", chunk_embeddings.shape, "| Norm erster Vektor:", round(float(np.linalg.norm(chunk_embeddings[0])), 4))

faiss_index = faiss.IndexFlatIP(chunk_embeddings.shape[1])   # [1] = Dimensionen
faiss_index.add(chunk_embeddings)
print("ntotal:", faiss_index.ntotal, "| Chunks:", len(chunk_records))

# Original: embedding_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
#           embedding_model.get_embedding_dimension() -> 384
```

Kontrolle: `ntotal == len(chunk_records)`, Norm = 1.0. `IndexFlatIP` = exakt (vergleicht mit allen); bei Millionen
Vektoren **ANN**-Indizes (schneller, nicht garantiert exakt).

---
## V06 · Index und Chunks speichern und laden

**Stichwörter:** faiss.write_index, faiss.read_index, pickle, dump, load, wb, rb, speichern, laden, Kernel-Absturz

**Typische Aufgabe:** «Speichern Sie Index und Chunks und laden Sie beides wieder.» (Original Schritt 5)

```python
emb = embedding_model.encode([c["chunk_text"] for c in chunk_records], normalize_embeddings=True).astype("float32")
index = faiss.IndexFlatIP(emb.shape[1])
index.add(emb)

os.makedirs("faiss_uebung", exist_ok=True)
faiss.write_index(index, "faiss_uebung/esports.index")
with open("faiss_uebung/chunk_records.pkl", "wb") as f:      # wb = write binary
    pickle.dump(chunk_records, f)

loaded_index = faiss.read_index("faiss_uebung/esports.index")
with open("faiss_uebung/chunk_records.pkl", "rb") as f:      # rb = read binary
    loaded_chunk_records = pickle.load(f)
print("match:", loaded_index.ntotal == len(loaded_chunk_records))
```

FAISS speichert **nur Vektoren** und liefert **Positionen**. Ohne die Chunk-Liste in **derselben Reihenfolge** kann
man Treffer nicht ihrem Text zuordnen.

---
## V07 · retrieve_texts: korrekter Retriever (4 typische Fehler)

**Stichwörter:** retrieve_texts, index.search, scores[0], indices[0], encode([query]), -1, k > ntotal, min(k, ntotal), Retriever reparieren

**Typische Aufgabe:** «Der Retriever enthält Fehler. Korrigieren Sie ihn.» (Original TODO 3)

```python
emb = embedding_model.encode([c["chunk_text"] for c in chunk_records], normalize_embeddings=True).astype("float32")
faiss_index = faiss.IndexFlatIP(emb.shape[1])
faiss_index.add(emb)


def retrieve_texts(query, k, index, chunks, embedder):
    query_vector = embedder.encode([query], convert_to_numpy=True,          # [query] -> Shape (1, d)
                                   normalize_embeddings=True).astype("float32")  # wie die Chunks
    k = min(k, index.ntotal)                                                  # Randfall k > ntotal
    scores, indices = index.search(query_vector, k)
    results = []
    for score, idx in zip(scores[0], indices[0]):                            # [0]: eine Frage
        if idx == -1:                                                         # -1 = kein Treffer
            continue
        item = chunks[int(idx)]
        results.append({"index": int(idx), "source": item["source"], "chunk_id": item["chunk_id"],
                        "similarity": float(score), "chunk_text": item["chunk_text"]})
    return results


for item in retrieve_texts("How did Iron Tide recover after bad starts?", 3, faiss_index, chunk_records, embedding_model):
    print(f"- {item['chunk_id']} | similarity={item['similarity']:.3f}")
print("Randfall:", len(retrieve_texts("How did Iron Tide recover after bad starts?", 999, faiss_index,
                                      chunk_records, embedding_model)) == faiss_index.ntotal)
```

| Fehler | Symptom |
|---|---|
| `encode(query)` statt `encode([query])` | Absturz: `not enough values to unpack` |
| ohne `normalize_embeddings=True` | **still**: Similarity > 1, falsche Reihenfolge |
| `zip(scores, indices)` | Absturz bzw. Arrays statt Zahlen |
| kein `min(k, ntotal)` / `-1` nicht abgefangen | **still**: letzter Chunk mehrfach (`chunks[-1]`) |

---
## V08 · Proben-Tabelle: beste Similarity je Frage

**Stichwörter:** probe, direct, paraphrase, german, out_of_scope, beste Similarity, Similarity is not relevance

**Typische Aufgabe:** «Schreiben Sie je eine Probe-Query und vergleichen Sie die Scores.» (Original TODO 4)

```python
emb = embedding_model.encode([c["chunk_text"] for c in chunk_records], normalize_embeddings=True).astype("float32")
idx = faiss.IndexFlatIP(emb.shape[1]); idx.add(emb)

zeilen = []
for r in df_es_queries.itertuples():
    q = embedding_model.encode([r.query], normalize_embeddings=True).astype("float32")
    s, i = idx.search(q, 3)
    zeilen.append({"typ": r.typ, "query": r.query[:50], "top_chunk": chunk_records[int(i[0][0])]["chunk_id"][18:],
                   "top_sim": round(float(s[0][0]), 3)})
print(pd.DataFrame(zeilen).to_string(index=False))
```

Die Suche liefert **immer** k Treffer. Tiefe Similarity ≠ sicher irrelevant, hohe ≠ beantwortet. Probe-Typen:
`direct` (Wörter aus dem Bericht), `paraphrase` (ohne Namen/Fachwörter), `german`, `out_of_scope` (klingt passend,
steht nicht drin).

---
## V09 · Distance Thresholding: Schwelle kalibrieren

**Stichwörter:** Schwelle, Threshold, Distance Thresholding, positiv, negativ, kalibrieren, Mindestwert, max, min, Fehlalarm

**Typische Aufgabe:** «Bestimmen Sie eine Schwelle aus positiven und negativen Beispielfragen.»

```python
emb = embedding_model.encode([c["chunk_text"] for c in chunk_records], normalize_embeddings=True).astype("float32")
idx = faiss.IndexFlatIP(emb.shape[1]); idx.add(emb)

def best_sim(frage):
    q = embedding_model.encode([frage], normalize_embeddings=True).astype("float32")
    return float(idx.search(q, 1)[0][0][0])

kal = df_es_queries[df_es_queries["typ"].isin(["positiv", "negativ"])].copy()
kal["best_sim"] = kal["query"].apply(best_sim)
max_neg = kal.loc[kal["typ"] == "negativ", "best_sim"].max()
min_pos = kal.loc[kal["typ"] == "positiv", "best_sim"].min()
SCHWELLE = (max_neg + min_pos) / 2
print(f"max negativ {max_neg:.3f} | min positiv {min_pos:.3f} | Schwelle {SCHWELLE:.3f} | Lücke: {max_neg < min_pos}")

# Anwenden: vor dem LLM-Aufruf verweigern
frage = "How much prize money did Phantom Signal win in 2026?"
print(frage, "->", "verweigern" if best_sim(frage) < SCHWELLE else "beantworten")
```

Schwelle = Erfahrungswert **für dieses Modell und diese Daten**. Entscheidend ist der **beste** Treffer (`max`,
nicht `mean`). Zu wenige Kalibrierfragen → Fehlalarme bei umschriebenen Fragen. Kombinierbar mit Top-k; ersetzt den
Verweigerungssatz im Prompt nicht.

---
## V10 · Knowledge Graph aus Metadaten bauen

**Stichwörter:** networkx, nx.DiGraph, add_node, add_edge, kind, relation, voted_on, addresses, has_chunk, Knoten, Kanten

**Typische Aufgabe:** «Bauen Sie den Graphen aus initiatives.json.» (Original Schritt 3)

```python
graph = nx.DiGraph()
for initiative in initiatives:
    i_node, d_node = "initiative:" + initiative["id"], "date:" + initiative["date"]
    graph.add_node(i_node, kind="initiative", date=initiative["date"])
    graph.add_node(d_node, kind="date")
    graph.add_edge(i_node, d_node, relation="voted_on")
    for topic in initiative["topics"]:
        graph.add_node("topic:" + topic, kind="topic")
        graph.add_edge(i_node, "topic:" + topic, relation="addresses")
for chunk in chunks:
    graph.add_node("chunk:" + chunk["chunk_id"], kind="chunk")
    graph.add_edge("initiative:" + chunk["initiative"], "chunk:" + chunk["chunk_id"], relation="has_chunk")

print("Nodes:", graph.number_of_nodes(), "| Edges:", graph.number_of_edges())
print(pd.Series([d["kind"] for _, d in graph.nodes(data=True)]).value_counts().to_dict())
print("Kante:", graph.edges["initiative:H2016", "date:2016-02-28"])
```

Kanten aus **Metadaten**, nicht aus einem LLM → exakt und nachprüfbar. Gemeinsame Themen-/Datumsknoten verbinden
Initiativen. Alle Kanten zeigen **von der Initiative weg**.

---
## V11 · Kanten folgen und graph_candidates (Thema, Datum)

**Stichwörter:** predecessors, successors, rückwärts, vorwärts, graph_candidates, date_from, date_to, Datum als Text, JJJJ-MM-TT

**Typische Aufgabe:** «Wählen Sie die Chunks zum Thema X im Jahr Y.» (Original TODO 1a/1b)

```python
graph = nx.DiGraph()
for ini in initiatives:
    graph.add_node("initiative:" + ini["id"], kind="initiative", date=ini["date"])
    graph.add_edge("initiative:" + ini["id"], "date:" + ini["date"])
    for t in ini["topics"]:
        graph.add_edge("initiative:" + ini["id"], "topic:" + t)
for c in chunks:
    graph.add_edge("initiative:" + c["initiative"], "chunk:" + c["chunk_id"])

print(list(graph.predecessors("date:2024-06-09")))     # Datum -> Initiativen (rückwärts)
print(list(graph.predecessors("topic:steuern")))       # Thema -> Initiativen (rückwärts)


def graph_candidates(topic, date_from="1900-01-01", date_to="2100-12-31"):
    chunk_ids = []
    for initiative_node in graph.predecessors("topic:" + topic):
        vote_date = graph.nodes[initiative_node]["date"]
        if date_from <= vote_date <= date_to:              # nur mit JJJJ-MM-TT korrekt!
            for node in graph.successors(initiative_node):  # Initiative -> Chunks (vorwärts)
                if node.startswith("chunk:"):
                    chunk_ids.append(node.replace("chunk:", ""))
    return chunk_ids


print(len(graph_candidates("gesundheit")), len(graph_candidates("steuern", "2016-01-01", "2016-12-31")))
```

**Fallen:** `successors` statt `predecessors` beim Thema → leere Liste (still). Datum als `TT.MM.JJJJ` → falscher
Textvergleich (still). `"chunk:"` nicht entfernen → keine Übereinstimmung mit `chunk_id`.

---
## V12 · Graph-Filter + Vektorsuche (und dasselbe mit pandas)

**Stichwörter:** allowed_chunk_ids, vector_search, Filter, Metadatenfilter, GraphRAG, explode, isin, ohne networkx

**Typische Aufgabe:** «Suchen Sie nur innerhalb der Chunks zum Thema X.»

```python
df_ini = pd.DataFrame(initiatives).explode("topics")          # eine Zeile pro Thema
auswahl = df_ini[(df_ini["topics"] == "steuern") & df_ini["date"].between("2016-01-01", "2016-12-31")]
allowed_ids = df_ab_chunks.loc[df_ab_chunks["initiative"].isin(auswahl["id"]), "chunk_id"].tolist()

frage = "Was sagte der Bundesrat 2016 zur Besteuerung von Ehepaaren?"
print("Ohne Filter:"); show_hits(vector_search(frage, k=4))
print("Mit Filter:");  show_hits(vector_search(frage, allowed_chunk_ids=allowed_ids, k=4))
```

Reihenfolge: **erst exakter Filter** (welche Dokumente kommen in Frage?), **dann Vektorsuche** (welche Passage passt
am besten?). Embeddings kennen keine Zeit; gleiche Themen verschiedener Jahre vermischen sich ohne Filter.

---
## V13 · hit@k und precision@k

**Stichwörter:** hit@k, hit, precision@k, precision, Gold-Chunk, gold_chunk_id, eval, mean, Evaluation, Retrieval bewerten

**Typische Aufgabe:** «Berechnen Sie hit@5 und precision@5.» (Original TODO 3)

```python
K = 5
results = []
for row in df_ab_queries[df_ab_queries["typ"] == "eval"].to_dict("records"):
    hits = vector_search(row["question"], k=K)
    retrieved_chunk_ids = [h["chunk_id"] for h in hits]
    retrieved_initiatives = [h["initiative"] for h in hits]
    results.append({"query_id": row["query_id"],
                    "hit": row["gold_chunk_id"] in retrieved_chunk_ids,                    # Gold-CHUNK dabei?
                    "precision": retrieved_initiatives.count(row["initiative"]) / K})       # Anteil aus Initiative
results_table = pd.DataFrame(results)
print("hit@5:", results_table["hit"].mean(), "| precision@5:", results_table["precision"].mean())
```

`mean()` von `True/False` = Anteil. **Fallen:** Initiative statt Chunk prüfen (hit zu gut), durch Anzahl relevanter
statt durch `K` teilen (das wäre Recall).

---
## V14 · Precision@k und Recall@k mit einer Menge relevanter Chunks

**Stichwörter:** Recall, recall@k, Precision, relevant, alle relevanten, top-3, top-6, Konfiguration vergleichen

**Typische Aufgabe:** «Vergleichen Sie Precision und Recall für top-3 und top-6.»

```python
# Folienbeispiel: 5 relevante bekannt
for name, gefunden, k in [("top-3", 2, 3), ("top-6", 4, 6)]:
    print(name, "precision", round(gefunden / k, 2), "| recall", round(gefunden / 5, 2))

# Mit Daten: relevante Menge festlegen, dann für jede Konfiguration zählen
relevant = set(df_ab_chunks.loc[df_ab_chunks["initiative"].isin(["P2024", "K2024", "U2024", "F2026"])
                                & df_ab_chunks["chunk_text"].str.contains("Nationalrat"), "chunk_id"])
hits = vector_search("Wie stimmten Nationalrat und Ständerat über die Initiativen zur Gesundheit ab?", k=6)
for k in (3, 6):
    gef = sum(h["chunk_id"] in relevant for h in hits[:k])
    print(f"k={k}: precision {gef / k:.2f} | recall {gef / len(relevant):.2f}")
```

Precision = relevante gefundene ÷ **gefundene**; Recall = relevante gefundene ÷ **alle relevanten**. Grösseres k →
Recall steigt, mehr Ablenker (Noise) im Prompt.

---
## V15 · Original vs. Rewrite (oder zwei Konfigurationen) vergleichen

**Stichwörter:** Rewrite, Query Rewriting, vergleichen, merge, suffixes, geändert, Konfiguration, fairer Vergleich

**Typische Aufgabe:** «Hat der Rewrite geholfen? Bei welchen Fragen änderte sich hit?» (Original TODO 4)

```python
def bewerte(spalte, K=5):
    zeilen = []
    for row in df_ab_queries[df_ab_queries["typ"] == "eval"].to_dict("records"):
        hits = vector_search(row[spalte], k=K)
        zeilen.append({"query_id": row["query_id"],
                       "hit": row["gold_chunk_id"] in [h["chunk_id"] for h in hits],
                       "precision": [h["initiative"] for h in hits].count(row["initiative"]) / K})
    return pd.DataFrame(zeilen)

orig, rw = bewerte("question"), bewerte("rewrite")
print("Original:", orig["hit"].mean(), orig["precision"].mean(), "| Rewrite:", rw["hit"].mean(), rw["precision"].mean())
v = orig.merge(rw, on="query_id", suffixes=("_orig", "_rw"))
print(v[v["hit_orig"] != v["hit_rw"]].to_string(index=False))
```

Fair vergleichen: gleiche Fragen, gleicher Gold-Chunk, gleiches K; nur **eine** Sache ändern. Bei wenigen Fragen
ändert jede einzelne den Mittelwert stark.

---
## V16 · Hybrid Search: Vektor + Stichwort

**Stichwörter:** Hybrid Search, keyword, Stichwortsuche, keyword_score, BM25, exakter Begriff, Gewichtung, alpha, kombiniert

**Typische Aufgabe:** «Kombinieren Sie Vektor- und Stichwortsuche.»

```python
def keyword_score(frage, text):
    woerter = [w for w in re.findall(r"\w+", frage.lower()) if len(w) >= 4]
    return sum(w in text.lower() for w in woerter) / len(woerter) if woerter else 0.0

frage = "Mit welchem Slogan wirbt das Komitee für AHVx13?"
ALPHA = 0.5                                              # Gewicht der Vektorsuche
h = df_ab_chunks[["chunk_id"]].copy()
h["sim"] = chunk_vectors @ embed_question(frage)
h["kw"] = df_ab_chunks["chunk_text"].apply(lambda t: keyword_score(frage, t))
h["kombiniert"] = ALPHA * h["sim"] + (1 - ALPHA) * h["kw"]
print(h.sort_values("kombiniert", ascending=False).head(5).round(3).to_string(index=False))
```

Vektor = Bedeutung/Synonyme; Stichwort = exakte Namen, Nummern, Abkürzungen («13.085», «AHVx13»). Gewicht an
Testfragen bestimmen.

---
## V17 · Query Expansion / HyDE: Rang des Gold-Chunks

**Stichwörter:** HyDE, Hypothetical Document Embeddings, Query Expansion, hypothetische Antwort, Rang, index, argsort

**Typische Aufgabe:** «Vergleichen Sie die Suche mit Frage, Rewrite und HyDE-Text.»

```python
def rang_von(gold, suchtext):
    scores = chunk_vectors @ embed_question(suchtext)
    reihenfolge = [chunks[i]["chunk_id"] for i in np.argsort(-scores)]   # -scores: absteigend
    return reihenfolge.index(gold) + 1                                    # +1: Rang ab 1

for qid in ("E7", "E8"):
    r = df_ab_queries.set_index("query_id").loc[qid]
    print(qid, {v: rang_von(r["gold_chunk_id"], r[v]) for v in ("question", "rewrite", "hyde")})
```

HyDE: LLM schreibt eine **hypothetische Antwort**, gesucht wird mit **deren** Vektor (sie wird nie ausgegeben).
Query Expansion: Frage um verwandte Begriffe/Antwortentwurf ergänzen; Original kann zusätzlich gesucht werden.

---
## V18 · Cross-Encoder Reranking

**Stichwörter:** Reranking, Cross-Encoder, ce_score, second opinion, mehr Kandidaten, neu sortieren, Bi-Encoder

**Typische Aufgabe:** «Sortieren Sie die Top 10 mit dem Cross-Encoder neu und vergleichen Sie hit@3.»

```python
gold = df_ab_queries.set_index("query_id")["gold_chunk_id"]
zeilen = []
for qid, g in df_ab_rerank.groupby("query_id"):
    vorher = g.sort_values("vector_rank").head(3)["chunk_id"].tolist()
    nachher = g.sort_values("ce_score", ascending=False).head(3)["chunk_id"].tolist()
    zeilen.append({"query_id": qid, "vorher": gold[qid] in vorher, "nachher": gold[qid] in nachher})
t = pd.DataFrame(zeilen)
print(t.to_string(index=False)); print("hit@3:", t["vorher"].mean(), "->", t["nachher"].mean())
```

Bi-Encoder (Embedding): Frage und Chunk **getrennt** eingebettet, schnell. Cross-Encoder: liest beide **zusammen**,
genauer, langsam → nur auf wenige Kandidaten. Was nicht unter den Kandidaten ist, kann nicht zurückkommen.

---
## V19 · Chat Completions: System- und User-Message

**Stichwörter:** messages, role, system, user, chat.completions.create, max_tokens, choices[0].message.content, DeepInfra, base_url

**Typische Aufgabe:** «Bauen Sie messages und lesen Sie die Antwort.» (Original TODO 6a/6b)

```python
SYSTEM_PROMPT = """You are a careful esports analyst.
Answer only from the context in the user message.
If the context is insufficient, say: "I don't know based on the provided context."
Keep the answer concise and name the team reports you used."""

context = "\n\n".join(f"[{c['chunk_id']}]\n{c['chunk_text']}" for c in [c for c in chunk_records if "midnight" in c["chunk_id"]][3:6])
question = "How did Midnight Orbit integrate their new initiator Finch?"
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},                                    # Regeln
    {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},   # Kontext + Frage
]
response = deepinfra_client.chat.completions.create(model=DEEPINFRA_MODEL, messages=messages, max_tokens=400)
answer = response.choices[0].message.content
print(answer)

# Original-Client (nur lesen):
#   deepinfra_client = OpenAI(api_key=os.getenv("DEEPINFRA_API_KEY"),
#                             base_url="https://api.deepinfra.com/v1/openai")
```

**Fehler aus TODO 6a:** `message=` statt `messages=`, `max_token=` statt `max_tokens=` (→ `TypeError`),
`choices.message` statt `choices[0].message`. DeepInfra ist OpenAI-kompatibel: gleicher Client, andere `base_url`.

---
## V20 · Folgefrage mit Verlauf und Kürzen

**Stichwörter:** Folgefrage, follow-up, Verlauf, append, assistant, stateless, zustandslos, multi-turn, kürzen, [:400], ...

**Typische Aufgabe:** «Stellen Sie eine Folgefrage im selben Gespräch und kürzen Sie die Antwort.» (Original TODO 6c)

```python
context = "\n\n".join(f"[{c['chunk_id']}]\n{c['chunk_text']}" for c in [c for c in chunk_records if "midnight" in c["chunk_id"]][3:6])
messages = [{"role": "system", "content": "Answer only from the context."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: How did Midnight Orbit integrate Finch?"}]
answer = deepinfra_client.chat.completions.create(model=DEEPINFRA_MODEL, messages=messages).choices[0].message.content

messages.append({"role": "assistant", "content": answer})                     # 1. eigene Antwort
messages.append({"role": "user", "content": "What exactly did the team agree to do when he called utility?"})  # 2.
r2 = deepinfra_client.chat.completions.create(model=DEEPINFRA_MODEL, messages=messages, max_tokens=400)
follow_up = r2.choices[0].message.content
final_answer = follow_up[:400] + "..." if len(follow_up) > 400 else follow_up  # "..." nur wenn gekürzt

print(len(messages), [m["role"] for m in messages])
print(final_answer)
print("Input-Tokens:", r2.usage.prompt_tokens)
```

API ist **zustandslos**: Verlauf bei jedem Aufruf mitschicken. Kein neues Retrieval für die Folgefrage. Mehr Runden
= mehr Input-Tokens (Kosten, Kontextfenster). **Fallen:** `messages = [...]` neu statt `append`, Rolle `user` statt
`assistant` für die Antwort.

---
## V21 · Decision Model mit choice: Aufruf und Refusal

**Stichwörter:** Decisions API, choice, predicate, grounding_question, SUPPORTED, CONTRADICTED, INSUFFICIENT_EVIDENCE, confidence, probabilities, refusal, requests.post

**Typische Aufgabe:** «Prüfen Sie die Antworten mit dem Decision Model.» (Original TODO 5b)

```python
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
    response = fake_post(                        # im Original: requests.post
        "https://api.openai.com/v1/decisions",
        headers={"Authorization": "Bearer test-key"},   # Original: f"Bearer {openai_api_key}"
        timeout=60,
        json={"model": "gpt-6-luna", "input": text, "questions": [grounding_question]},
        data_dir=DATA,
    )
    response.raise_for_status()
    return response.json()["answers"][0]         # Liste -> erste (einzige) Antwort


for r in df_ab_decisions.head(3).itertuples():
    ctx = df_ab_chunks.set_index("chunk_id").loc[r.context_chunk_id, "chunk_text"]
    res = ask_openai_decisions(f"Context:\n{ctx}\n\nAnswer:\n{r.answer}")
    if res["type"] == "refusal":
        print(r.answer_id, "refusal")
    else:
        print(r.answer_id, res["choice"], round(res["confidence"], 2))
```

`predicate` = Ja/Nein mit `probability`; `choice` = eine von festen Antworten mit `choice`, `confidence`,
`probabilities` (Summe 1). `refusal` hat keine Wahl → abfangen. Strukturiertes Urteil, **keine Wahrheit**.

---
## V22 · Modell gegen menschliche Labels: Übereinstimmung, Kreuztabelle, Konfidenz

**Stichwörter:** human_label, Übereinstimmung, accuracy, crosstab, Kreuztabelle, Abweichung, confidence, Schwelle 0.8, Prüfung durch Person

**Typische Aufgabe:** «Wie gut stimmt das Decision Model mit den menschlichen Labels überein?»

```python
dec = df_ab_decisions[df_ab_decisions["type"] == "choice"].copy()      # Refusals weglassen
dec["gleich"] = dec["choice"] == dec["human_label"]
print("Übereinstimmung:", round(dec["gleich"].mean(), 3))
print(pd.crosstab(dec["human_label"], dec["choice"]))
print(dec.loc[~dec["gleich"], ["answer_id", "human_label", "choice", "confidence"]].to_string(index=False))
print("zur Prüfung (<0.8):", dec.loc[dec["confidence"] < 0.8, "answer_id"].tolist())
```

Zeilen der Kreuztabelle = Mensch (Referenz), Spalten = Modell; Diagonale = Übereinstimmung. Eine Konfidenzschwelle
fängt unsichere Fälle ab, aber nicht «sicher falsche».

---
## V23 · Evidence Log und vier Verdicts

**Stichwörter:** Evidence Log, Verdict, Supported, Contradicted, Unsupported, Unknowable, Werturteil, Claim, Passage

**Typische Aufgabe:** «Beurteilen Sie jede Behauptung der Antwort.»

```python
texte = df_ab_chunks.set_index("chunk_id")["chunk_text"]
log = df_ab_evidence.copy()
log["passage_text"] = log["passage_id"].map(lambda p: texte[p][:120] if p else "")
log["verdict"] = ["supported", "contradicted", "unsupported", "unknowable", "Werturteil"]   # selbst vergeben
print(log[["claim_id", "claim", "passage_id", "verdict"]].to_string(index=False))
print(log["verdict"].value_counts().to_dict())
```

| Verdict | Bedeutung |
|---|---|
| Supported | Passage sagt das (mit Datum/Umfang) |
| Contradicted | Passage sagt das Gegenteil |
| Unsupported | folgt nicht aus der Passage (z.B. «jedes Ehepaar») |
| Unresolved/unknowable | nötige Daten fehlen (persönliche Situation) |

Werturteile («Ja ist richtig») sind keine Tatsachenbehauptungen. Eine Quellenangabe nennt eine Quelle; das Evidence
Log prüft, was sie wirklich stützt.

---
## V24 · Prompt-Vorlagen: Eval-Fragen generieren und Query Rewrite

**Stichwörter:** QUESTION_PROMPT, REWRITE_PROMPT, format, {text}, {question}, Eval-Fragen generieren, random.seed, Referenzdatensatz

**Typische Aufgabe:** «Schreiben Sie den Prompt, der aus einem Chunk eine Frage erzeugt.» (Original TODO 2, 4a)

```python
QUESTION_PROMPT = """Schreibe genau EINE kurze Frage auf Deutsch, die der folgende Text beantwortet.
Die Person, die die Frage liest, sieht den Text nicht. Nenne darum den Namen oder das Thema
der Initiative (und das Jahr, wenn es im Text steht).
Gib nur die Frage zurück, ohne Einleitung und ohne Antwort.

Text:
{text}
"""

REWRITE_PROMPT = """Formuliere die folgende Frage in eine kurze deutsche Suchanfrage für ein Archiv
mit Abstimmungsbüchlein um. Nenne Titel oder Thema der Initiative, das Jahr, wenn bekannt,
und die wichtigsten Fachbegriffe. Gib nur die Suchanfrage zurück.

Frage: {question}
"""

# Nur den fertigen Prompt anzeigen (kein Modellaufruf):
print(QUESTION_PROMPT.format(text=chunks[0]["text"][:150]))
print(REWRITE_PROMPT.format(question="Was geschah nach der Annahme der Initiative?"))
# Original: ask_openai(QUESTION_PROMPT.format(text=chunk["text"])); random.seed(7) für dieselbe Stichprobe
```

Platzhalter `{text}` / `{question}` müssen zum `.format(...)` passen, sonst `KeyError`. «Nur die Frage/Suchanfrage
zurückgeben», sonst landet Erklärtext in der Suche. Der Chunk, aus dem die Frage entsteht, ist der **Gold-Chunk**.

---
## V25 · Welche Verbesserung wofür? (Übersicht)

**Stichwörter:** Query Rewrite, Query Expansion, HyDE, Subquestions, Query Planning, Hybrid Search, Reranking, Threshold, ANN, Graph, verbessern

**Typische Aufgabe:** «Welche Massnahme verbessert das Problem X?»

| Problem | Massnahme | Ebene |
|---|---|---|
| Frage unvollständig, vage, Fachwörter fehlen | Query Rewrite | Query |
| Frage enthält kaum Wörter der Dokumente | Query Expansion / HyDE | Query |
| Frage braucht mehrere Fakten/Zeitpunkte | Subquestions / Query Planning | Query |
| exakte Namen, Nummern, Abkürzungen | Hybrid Search (Vektor + Stichwort) | Retrieval |
| gleiches Thema, verschiedene Jahre/Dokumente | Metadaten-/Graph-Filter | Retrieval |
| Suche über sehr viele Vektoren zu langsam | ANN-Index (genauer gegen schneller) | Retrieval |
| richtiger Chunk weit hinten | Reranking (Cross-Encoder) | Ranking |
| themenfremde Fragen bekommen Antworten | Distance Thresholding + Verweigerung | Ranking/Prompt |
| Modell ignoriert Kontext / erfindet | Grounding-Prompt, System-Message, Evidence Log | Prompt |

Slides: verbessern bei **Query** (was suchen wir), **Retrieval** (wie), **Ranking** (welchen Treffern trauen wir),
**Prompt** (wie nutzen wir sie). Jede Verbesserung mit denselben Fragen und Massen **vorher/nachher** messen.

---
# TEIL 4b · API-Code zum Lesen und Vergleichen (K01–K41)

## Übersicht

| Nr. | Gruppe | Code-Muster | Stichwörter |
|---|---|---|---|
| K01 | A | API-Keys aus .env laden und prüfen | load_dotenv, os.getenv, .env, .env.example, API-Key, bool(key), Key nie im Code, None, 401 |
| K02 | A | Clients für die vier Anbieter erstellen | OpenAI, Client, base_url, DeepInfra, OpenAI-kompatibel, genai.Client, anthropic.Anthropic |
| K03 | B | OpenAI Responses API | responses.create, input, instructions, output_text, ask_openai |
| K04 | B | Google Gemini | generate_content, contents, response.text, ask_google, genai |
| K05 | B | DeepInfra / Chat Completions | chat.completions.create, messages, role, content, choices[0].message.content, max_tokens, ask_deepinfra |
| K06 | B | Anthropic | messages.create, max_tokens Pflicht, content blocks, block.type == text, ask_anthropic |
| K07 | B | Übersicht: Parameter und Rückgabe je Anbieter | Vergleich, input, contents, messages, output_text, text, choices, content |
| K08 | B | Modelle vergleichen: ohne Quelle, mit Quelle, fehlende Info | compare_models, Dictionary, mit Quelltext, ohne Quelltext, Grounding, fehlende Angabe, Halluzination |
| K09 | B | Decisions API: predicate (Ja/Nein) | Decisions API, predicate, probability, questions, requests.post, raise_for_status, Bearer, answers |
| K10 | B | Decisions API: choice (eine aus mehreren) – Grounding prüfen | choice, confidence, probabilities, grounding_question, SUPPORTED, CONTRADICTED, INSUFFICIENT_EVIDENCE, answers[0] |
| K11 | C | PDFs einlesen | PdfReader, pypdf, PyPDF2, extract_text, Path, glob, documents, source |
| K12 | C | Chunking mit Quelle (Esports, W11/W12) | RecursiveCharacterTextSplitter, chunk_size, chunk_overlap, split_text, enumerate, chunk_records, chunk_id, Counter |
| K13 | C | Chunking nach Seiten mit Metadaten (Abstimmungsbüchlein, W12) | initiatives.json, json.load, pages, reader.pages[page - 1], chunk_id Initiative-pSeite-Nummer, chunks |
| K14 | D | OpenAI-Embeddings in Batches + L2-Normierung (W11) | embeddings.create, text-embedding-3-small, batch_size, range, extend, float32, normalize_L2, shape |
| K15 | D | Gemini-Embeddings mit task_type + Normierung von Hand (W12 Graph) | embed_content, EmbedContentConfig, task_type, RETRIEVAL_DOCUMENT, RETRIEVAL_QUERY, linalg.norm, keepdims |
| K16 | D | SentenceTransformer: Modelle laden, Dimension, Token-Limit, Tokenizer (W12) | SentenceTransformer, get_embedding_dimension, max_seq_length, tokenizer, input_ids, convert_ids_to_tokens, WordPiece, SentencePiece |
| K17 | D | Einbetten + FAISS-Index bauen (W12) | encode, normalize_embeddings=True, convert_to_numpy, astype float32, IndexFlatIP, shape[1], add, ntotal |
| K18 | D | Index und Chunks speichern und laden (W12) | faiss.write_index, faiss.read_index, pickle.dump, pickle.load, wb, rb, os.makedirs |
| K19 | E | retrieve_chunks mit OpenAI-Embeddings (W11) | retrieve_chunks, embeddings.create, data[0].embedding, np.array([...]), normalize_L2, search, scores[0], indices[0], -1 |
| K20 | E | retrieve_texts mit SentenceTransformer, korrigiert (W12 TODO 3) | retrieve_texts, encode([query]), normalize_embeddings, min(k, index.ntotal), idx == -1, int(idx), float(score) |
| K21 | E | vector_search mit NumPy und erlaubten Chunks (W12 Graph) | vector_search, chunk_vectors @ question_vector, np.argsort(-scores), allowed_chunk_ids, show_hits |
| K22 | E | Schwelle: vor dem LLM verweigern + Schwelle kalibrieren | Schwelle, Threshold, Distance Thresholding, max, min, positiv, negativ, verweigern, REFUSAL |
| K23 | E | Proben-Fragen (W12 TODO 4) | probe_queries, direct, paraphrase, german, out_of_scope, TOP_K |
| K24 | E | UMAP-Plot der Treffer (W12 TODO 5) | umap.UMAP, fit_transform, transform, metric cosine, plot_retrieval, scatter |
| K25 | F | Grounding-Prompt-Template (W11 TODO 3) | PROMPT_TEMPLATE, Rolle, Aufgabe, Grounding, Verweigerungssatz, {context}, {question}, format |
| K26 | F | generate_answer: Retrieval + Prompt + Antwort mit Beleg (W11) | generate_answer, join, chunk_text, format, responses.create, MODEL_NAME, return answer, retrieved, Tupel |
| K27 | F | Kontext mit Quellenangabe | Quellenangabe, Kopfzeile, [chunk_id], titles, dates, Provenance, zitieren |
| K28 | F | answer_question mit Quellen-Regeln (W12 Graph) | answer_question, instructions, input, No evidence found, Chunk-IDs, Quellen reichen nicht |
| K29 | F | System- und User-Message (W12 TODO 6b) | messages, system, user, SYSTEM_PROMPT, answer_question, return answer, messages, retrieved |
| K30 | F | Folgefrage mit Verlauf + Kürzen (W12 TODO 6c, W10 Chat-Loop) | append, assistant, user, Verlauf, zustandslos, stateless, Folgefrage, [:400], ..., Input-Tokens |
| K31 | F | Vage Fragen umschreiben (W11 TODO 5) | rewrite_query_if_vague, vague_patterns, lower, strip, rstrip, last_user_query, Query Rewriting |
| K32 | G | Graph aus Metadaten bauen | networkx, nx.DiGraph, add_node, add_edge, kind, relation, voted_on, addresses, has_chunk |
| K33 | G | Kanten folgen und graph_candidates | predecessors, successors, graph.nodes[...]['date'], graph_candidates, date_from, date_to, JJJJ-MM-TT |
| K34 | G | Derselbe Filter ohne networkx (pandas) | explode, isin, between, DataFrame(initiatives), Filter ohne Graph |
| K35 | H | Eval-Fragen aus Chunks generieren (W12 TODO 2) | QUESTION_PROMPT, random.seed, random.sample, eval_rows, Gold-Chunk, Referenzdatensatz |
| K36 | H | hit@k und precision@k (W12 TODO 3) | hit, precision, K, retrieved_chunk_ids, retrieved_initiatives, count, mean, results_table |
| K37 | H | Query Rewrite und Vergleich (W12 TODO 4) | REWRITE_PROMPT, rewritten, Vergleich, rewrite_table, vorher nachher |
| K38 | H | Precision@k und Recall@k mit einer Menge relevanter Chunks | Recall, Precision, relevant, set, top-3, top-6, len(relevant) |
| K39 | H | Antwort prüfen: Belegzitat, erfundene Zahlen, Verweigerungsquote (W11) | Belegzitat, in, erfundene Zahlen, re.findall, Verweigerungsquote, strip, ==, REFUSAL |
| K40 | H | Decision Model gegen menschliche Labels | human_label, choice, Übereinstimmung, crosstab, confidence, Schwelle, Human-in-the-Loop, refusal |
| K41 | H | Hybrid Search und Reranking | Hybrid Search, keyword_score, ALPHA, kombiniert, Reranking, Cross-Encoder, ce_score, Kandidaten |

---
# A Setup und API-Keys

## K01 · API-Keys aus .env laden und prüfen

**Stichwörter:** load_dotenv, os.getenv, .env, .env.example, API-Key, bool(key), Key nie im Code, None, 401

**Typische Aufgabe:** «Lesen Sie die Keys ein, ohne sie im Code zu speichern.»

```python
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
```

**Fallen:**

| Symptom | Ursache |
|---|---|
| `key configured: False` / Key ist `None` | `.env` fehlt, liegt im falschen Ordner, Name falsch geschrieben oder `load_dotenv()` nicht aufgerufen |
| Fehler **401 Unauthorized** | Key gefunden, aber **ungültig** oder abgelaufen |
| Key im Code (`api_key="sk-..."`) | landet beim Push auf **GitHub** → Sicherheitsproblem; `.env` gehört in `.gitignore`, ins Repo nur `.env.example` ohne Key |

## K02 · Clients für die vier Anbieter erstellen

**Stichwörter:** OpenAI, Client, base_url, DeepInfra, OpenAI-kompatibel, genai.Client, anthropic.Anthropic

**Typische Aufgabe:** «Erstellen Sie den Client für Anbieter X.»

```python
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
```

**Falle / Hinweis:** **OpenAI-kompatibel** heisst: gleicher Client, gleiche Methoden, nur `base_url` und Key ändern (DeepInfra, Ollama,
vLLM). Falle: DeepInfra-Key mit OpenAI-Adresse (ohne `base_url`) → 401.

---
# B Modelle aufrufen (LLM-Intro)

## K03 · OpenAI Responses API

**Stichwörter:** responses.create, input, instructions, output_text, ask_openai

**Typische Aufgabe:** «Ergänzen Sie ask_openai.»

```python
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
```

**Falle / Hinweis:** Falle: `response.text` (das ist Google) oder `choices[0]...` (das ist Chat Completions). OpenAI Responses →
`output_text`.

## K04 · Google Gemini

**Stichwörter:** generate_content, contents, response.text, ask_google, genai

**Typische Aufgabe:** «Ergänzen Sie ask_google.»

```python
def ask_google(prompt):
    client = genai.Client(api_key=google_api_key)
    response = client.models.generate_content(
        model=google_model,
        contents=prompt,              # Google: Parameter heisst contents
    )
    return response.text
```

**Falle / Hinweis:** Falle: `input=` statt `contents=` → Fehler. Rückgabe: `response.text`.

## K05 · DeepInfra / Chat Completions

**Stichwörter:** chat.completions.create, messages, role, content, choices[0].message.content, max_tokens, ask_deepinfra

**Typische Aufgabe:** «Ergänzen Sie ask_deepinfra.» / «Der Aufruf enthält drei Fehler.» (W12 TODO 6a)

```python
def ask_deepinfra(prompt):
    client = OpenAI(api_key=deepinfra_api_key, base_url="https://api.deepinfra.com/v1/openai")
    response = client.chat.completions.create(
        model=deepinfra_model,
        messages=[{"role": "user", "content": prompt}],   # Liste von Nachrichten
        max_tokens=400,                                   # optional: Länge der Antwort begrenzen
    )
    return response.choices[0].message.content           # choices ist eine LISTE
```

**Falle / Hinweis:** Die drei Fehler aus TODO 6a: `message=` → `messages=`, `max_token=` → `max_tokens=` (beide `TypeError`),
`choices.message` → `choices[0].message`.

## K06 · Anthropic

**Stichwörter:** messages.create, max_tokens Pflicht, content blocks, block.type == text, ask_anthropic

**Typische Aufgabe:** «Ergänzen Sie ask_anthropic.»

```python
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
    return "\n".join(texte)
```

**Falle / Hinweis:** Falle: `max_tokens` vergessen → Fehler. `response.content` ist eine **Liste von Blöcken**, nicht der Text.

## K07 · Übersicht: Parameter und Rückgabe je Anbieter

**Stichwörter:** Vergleich, input, contents, messages, output_text, text, choices, content

**Typische Aufgabe:** «Welcher Parameter / welche Rückgabe gehört zu welchem Anbieter?»

```python
# | Anbieter / API              | Aufruf                                  | Prompt-Parameter | Text der Antwort                      |
# |-----------------------------|-----------------------------------------|------------------|---------------------------------------|
# | OpenAI Responses            | client.responses.create                 | input=           | response.output_text                  |
# | Google Gemini               | client.models.generate_content          | contents=        | response.text                         |
# | DeepInfra / Chat Completions| client.chat.completions.create          | messages=[...]   | response.choices[0].message.content   |
# | Anthropic                   | client.messages.create (+ max_tokens)   | messages=[...]   | Blöcke mit type == "text"             |
# | Decisions API               | requests.post(".../v1/decisions")       | json={...}       | response.json()["answers"]            |
```

**Falle / Hinweis:** Merkhilfe: Wer `messages` nimmt, liefert eine Liste zurück (`choices[0]` bzw. Blöcke).

## K08 · Modelle vergleichen: ohne Quelle, mit Quelle, fehlende Info

**Stichwörter:** compare_models, Dictionary, mit Quelltext, ohne Quelltext, Grounding, fehlende Angabe, Halluzination

**Typische Aufgabe:** «Vergleichen Sie die Anbieter mit und ohne Quelltext.»

```python
def compare_models(prompt):
    answers = {}
    answers["Google Gemini"] = ask_google(prompt)
    answers["OpenAI"] = ask_openai(prompt)
    answers["DeepInfra"] = ask_deepinfra(prompt)
    answers["Anthropic"] = ask_anthropic(prompt)
    return answers                         # Dictionary: Anbieter -> Antwort


prompt_with_text = (
    f"{prompt_en}\n\n"
    "Use only the source text below. If a detail is missing, say it is not in the text.\n\n"
    f"Source text:\n{source_text_en}"
)
missing_prompt = (
    "What percentage voted yes on the initiative on 28 February 2016? "
    "Answer using only the source text. If the answer is missing, say it is not in the text.\n\n"
    f"Source text:\n{source_text_en}"
)

# Auswertung als Tabelle (offline, Rezept W14): Anteil korrekt je Variante
import pandas as pd
df_vergleich = pd.DataFrame([
    {"anbieter": "OpenAI", "variante": "ohne_quelle", "korrekt": False},
    {"anbieter": "OpenAI", "variante": "mit_quelle", "korrekt": True},
])
print(df_vergleich.groupby("variante")["korrekt"].mean())
```

**Falle / Hinweis:** Kernaussage der Übung: **Ohne Quelle** erfinden Modelle Details (Halluzination, z.B. Ja-Anteil), **mit Quelle**
und Grounding-Satz antworten sie korrekt oder sagen «steht nicht im Text». Entscheidend ist die Information im
Prompt, nicht das grössere Modell.

## K09 · Decisions API: predicate (Ja/Nein)

**Stichwörter:** Decisions API, predicate, probability, questions, requests.post, raise_for_status, Bearer, answers

**Typische Aufgabe:** «Ergänzen Sie ask_openai_decisions.» (W11)

```python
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
```

**Falle / Hinweis:** Fallen: `refusal` nicht abgefangen → `KeyError`/`NaN`; `.json` ohne Klammern; `questions` keine Liste; Schwelle mit
`>=` vs. `>`; `probability` ist die Wahrscheinlichkeit für **Ja**, nicht für die gewählte Antwort.

## K10 · Decisions API: choice (eine aus mehreren) – Grounding prüfen

**Stichwörter:** choice, confidence, probabilities, grounding_question, SUPPORTED, CONTRADICTED, INSUFFICIENT_EVIDENCE, answers[0]

**Typische Aufgabe:** «Prüfen Sie mit dem Decision Model, ob die Antworten vom Kontext gestützt sind.» (W12 TODO 5)

```python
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
    result = ask_openai_decisions(f"Context:\n{context}\n\nAnswer:\n{answer}")
    if result.get("type") == "refusal":
        print(answer, "| refusal")
        continue
    print(answer)
    print("  my label:", my_label, "| model:", result["choice"], "| confidence:", round(result["confidence"], 2))
    print("  probabilities:", result["probabilities"])
```

**Falle / Hinweis:** `confidence` = Wahrscheinlichkeit der **gewählten** Antwort; `probabilities` summieren sich zu 1. Falle:
`["answers"]` ohne `[0]` → `result["choice"]` gibt `TypeError` (Liste). Historisch richtig, aber nicht im Kontext
→ **INSUFFICIENT_EVIDENCE**.

---
# C Dokumente und Chunks

## K11 · PDFs einlesen

**Stichwörter:** PdfReader, pypdf, PyPDF2, extract_text, Path, glob, documents, source

**Typische Aufgabe:** «Lesen Sie alle PDFs ein.»

```python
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
    return "\n".join(pages).strip()


documents = [{"source": p.name, "text": read_pdf_text(p)} for p in PDF_FILES]
print("Documents:", len(documents))
```

**Falle / Hinweis:** Falle: `extract_text()` kann `None` liefern → `or ""`. Notebook im falschen Ordner gestartet → keine PDFs.

## K12 · Chunking mit Quelle (Esports, W11/W12)

**Stichwörter:** RecursiveCharacterTextSplitter, chunk_size, chunk_overlap, split_text, enumerate, chunk_records, chunk_id, Counter

**Typische Aufgabe:** «Wählen und begründen Sie CHUNK_SIZE und CHUNK_OVERLAP.» (TODO 1)

```python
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
```

**Falle / Hinweis:** Fallen: `chunk_overlap >= chunk_size` → `ValueError`; Quelle nicht mitgeführt → kein Filter, kein Zitat (still);
Chunk länger als Token-Limit des Modells → **Truncation** (still).

## K13 · Chunking nach Seiten mit Metadaten (Abstimmungsbüchlein, W12)

**Stichwörter:** initiatives.json, json.load, pages, reader.pages[page - 1], chunk_id Initiative-pSeite-Nummer, chunks

**Typische Aufgabe:** «Zerlegen Sie nur die Seiten der jeweiligen Initiative.»

```python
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
```

**Falle / Hinweis:** Falle: `reader.pages[page]` statt `[page - 1]` → falsche Seite (still) bzw. `IndexError` auf der letzten Seite.

---
# D Embeddings und Index

## K14 · OpenAI-Embeddings in Batches + L2-Normierung (W11)

**Stichwörter:** embeddings.create, text-embedding-3-small, batch_size, range, extend, float32, normalize_L2, shape

**Typische Aufgabe:** «Betten Sie alle Chunks ein.»

```python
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
```

**Falle / Hinweis:** Fallen: `append` statt `extend` (Liste von Listen); `x = faiss.normalize_L2(x)` → `x` ist `None`; Normierung
vergessen (still); anderes Modell für Chunks und Frage.

## K15 · Gemini-Embeddings mit task_type + Normierung von Hand (W12 Graph)

**Stichwörter:** embed_content, EmbedContentConfig, task_type, RETRIEVAL_DOCUMENT, RETRIEVAL_QUERY, linalg.norm, keepdims

**Typische Aufgabe:** «Betten Sie Chunks und Fragen mit Gemini ein.»

```python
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
```

**Falle / Hinweis:** `task_type` sagt dem Modell, ob es einen **Dokument-** oder **Frage**-Text einbettet. `axis=1, keepdims=True`:
Länge **je Zeile** berechnen und so formen, dass die Division zeilenweise klappt.

## K16 · SentenceTransformer: Modelle laden, Dimension, Token-Limit, Tokenizer (W12)

**Stichwörter:** SentenceTransformer, get_embedding_dimension, max_seq_length, tokenizer, input_ids, convert_ids_to_tokens, WordPiece, SentencePiece

**Typische Aufgabe:** «Vergleichen Sie die Tokenizer und wählen Sie ein Modell.» (TODO 2)

```python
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
```

**Falle / Hinweis:** `##` = Fortsetzungsstück (WordPiece), `▁` = Wortanfang (SentencePiece). Viele Stücke bei deutschen Wörtern → englisches
Modell schlecht für deutsche Fragen. Chunks > `max_seq_length` werden **abgeschnitten**.

## K17 · Einbetten + FAISS-Index bauen (W12)

**Stichwörter:** encode, normalize_embeddings=True, convert_to_numpy, astype float32, IndexFlatIP, shape[1], add, ntotal

**Typische Aufgabe:** «Betten Sie die Chunks ein und bauen Sie den Index.»

```python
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
```

**Falle / Hinweis:** Fallen: `shape[0]` statt `shape[1]`; `add` zweimal ausgeführt → `ntotal` doppelt, Duplikate in den Treffern.

## K18 · Index und Chunks speichern und laden (W12)

**Stichwörter:** faiss.write_index, faiss.read_index, pickle.dump, pickle.load, wb, rb, os.makedirs

**Typische Aufgabe:** «Speichern Sie Index und Chunks und laden Sie beides wieder.»

```python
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
```

**Falle / Hinweis:** FAISS speichert **nur Vektoren**; ohne `chunk_records` in **gleicher Reihenfolge** kein Text zu einem Treffer.

---
# E Retrieval

## K19 · retrieve_chunks mit OpenAI-Embeddings (W11)

**Stichwörter:** retrieve_chunks, embeddings.create, data[0].embedding, np.array([...]), normalize_L2, search, scores[0], indices[0], -1

**Typische Aufgabe:** «Ergänzen Sie die Suche.»

```python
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
```

**Falle / Hinweis:** Fallen: `[ ]` um `.embedding` vergessen → Shape `(1536,)`; Frage nicht normiert (still); `scores` statt `scores[0]`.

## K20 · retrieve_texts mit SentenceTransformer, korrigiert (W12 TODO 3)

**Stichwörter:** retrieve_texts, encode([query]), normalize_embeddings, min(k, index.ntotal), idx == -1, int(idx), float(score)

**Typische Aufgabe:** «Die Funktion enthält Fehler. Korrigieren Sie sie.»

```python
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
```

**Falle / Hinweis:** Similarity > 1 → Frage nicht normiert. `Edge case handled: False` → `-1` nicht abgefangen.

## K21 · vector_search mit NumPy und erlaubten Chunks (W12 Graph)

**Stichwörter:** vector_search, chunk_vectors @ question_vector, np.argsort(-scores), allowed_chunk_ids, show_hits

**Typische Aufgabe:** «Suchen Sie nur innerhalb bestimmter Chunks.»

```python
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
```

**Falle / Hinweis:** Fallen: `np.argsort(scores)` ohne Minus → unähnlichste zuerst (still); `allowed_chunk_ids=[]` → keine Treffer.

## K22 · Schwelle: vor dem LLM verweigern + Schwelle kalibrieren

**Stichwörter:** Schwelle, Threshold, Distance Thresholding, max, min, positiv, negativ, verweigern, REFUSAL

**Typische Aufgabe:** «Wie verhindern Sie Antworten bei dünner Grundlage?»

```python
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
```

**Falle / Hinweis:** Fallen: `mean()` statt `max()`; Schwelle von anderem Modell übernommen; zu wenige Kalibrierfragen → Fehlalarme.

## K23 · Proben-Fragen (W12 TODO 4)

**Stichwörter:** probe_queries, direct, paraphrase, german, out_of_scope, TOP_K

**Typische Aufgabe:** «Schreiben Sie je eine Probe-Query.»

```python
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
```

**Falle / Hinweis:** Erkenntnis: Die Suche liefert **immer** Treffer; tiefe Similarity ≠ sicher irrelevant (**Similarity ≠ Relevanz**).

## K24 · UMAP-Plot der Treffer (W12 TODO 5)

**Stichwörter:** umap.UMAP, fit_transform, transform, metric cosine, plot_retrieval, scatter

**Typische Aufgabe:** «Plotten Sie eine erfolgreiche und eine gescheiterte Probe.»

```python
import umap

reducer = umap.UMAP(n_neighbors=min(10, len(chunk_embeddings) - 1), metric="cosine")
projected_chunks = reducer.fit_transform(chunk_embeddings)       # 384 -> 2 Dimensionen
# plot_retrieval(query) ist im Original vorgegeben:
plot_retrieval(probe_queries["direct"], TOP_K)
plot_retrieval(probe_queries["out_of_scope"], TOP_K)
```

**Falle / Hinweis:** Deutung: nahe im Bild ≠ relevant; Abstände in 2D sind verzerrt.

---
# F Prompt und Antwort

## K25 · Grounding-Prompt-Template (W11 TODO 3)

**Stichwörter:** PROMPT_TEMPLATE, Rolle, Aufgabe, Grounding, Verweigerungssatz, {context}, {question}, format

**Typische Aufgabe:** «Schreiben Sie die Anweisung oberhalb von Context.»

```python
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
```

**Falle / Hinweis:** Fallen: Grounding-Satz fehlt (still); Verweigerungssatz nicht wörtlich (nicht zählbar); `{contex}` → `KeyError`.

## K26 · generate_answer: Retrieval + Prompt + Antwort mit Beleg (W11)

**Stichwörter:** generate_answer, join, chunk_text, format, responses.create, MODEL_NAME, return answer, retrieved, Tupel

**Typische Aufgabe:** «Ergänzen Sie generate_answer.»

```python
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-6-luna")      # generatives Modell, NICHT EMBEDDING_MODEL


def generate_answer(question, top_k=3):
    retrieved = retrieve_chunks(question, top_k=top_k)                     # 1. Retrieval
    context = "\n\n".join(item["chunk_text"] for item in retrieved)       # 2. TEXTE, keine Vektoren
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)    # 3. Grounding
    response = client.responses.create(model=MODEL_NAME, input=prompt)    # 4. Generation
    return response.output_text, retrieved                                # 5. Antwort + Beleg


answer, used_chunks = generate_answer("What strategic changes helped Iron Tide recover from bad starts?")
```

**Falle / Hinweis:** Fallen: `return answer` ohne `retrieved` (nicht nachprüfbar); `answer = generate_answer(...)` ohne Auspacken.

## K27 · Kontext mit Quellenangabe

**Stichwörter:** Quellenangabe, Kopfzeile, [chunk_id], titles, dates, Provenance, zitieren

**Typische Aufgabe:** «Setzen Sie den Kontext so zusammen, dass das Modell zitieren kann.»

```python
# W11-Verbesserung / W12-Embeddings:
context = "\n\n".join(f"[{item['chunk_id']}]\n{item['chunk_text']}" for item in retrieved)

# W12-Graph: Titel und Abstimmungsdatum je Quelle (hält Initiativen auseinander)
titles = {i["id"]: i["title"] for i in initiatives}
dates = {i["id"]: i["date"] for i in initiatives}
context = "\n\n".join(
    f"[{hit['chunk_id']}] {titles[hit['initiative']]} | Abstimmung {dates[hit['initiative']]}\n{hit['text']}"
    for hit in hits
)
```

**Falle / Hinweis:** Ohne Kopfzeile geht die **Quelle** beim `join` verloren → keine Zitate, Verwechslungen fallen nicht auf.

## K28 · answer_question mit Quellen-Regeln (W12 Graph)

**Stichwörter:** answer_question, instructions, input, No evidence found, Chunk-IDs, Quellen reichen nicht

**Typische Aufgabe:** «Beantworten Sie die Frage nur aus den Treffern.»

```python
def answer_question(question, hits):
    if not hits:                                                     # kein Treffer -> gar nicht fragen
        return "No evidence found, so the question cannot be answered."
    context = "\n\n".join(
        f"[{hit['chunk_id']}] {titles[hit['initiative']]} | Abstimmung {dates[hit['initiative']]}\n{hit['text']}"
        for hit in hits
    )
    response = openai_client.responses.create(
        model=openai_model,
        instructions=("Beantworte die Frage kurz auf Deutsch, nur mit den gelieferten Quellen. "
                      "Nenne die Chunk-IDs in eckigen Klammern. Halte die Initiativen anhand von Titel "
                      "und Abstimmungsdatum auseinander. Wenn die Quellen nicht reichen, sag das."),
        input=f"Frage: {question}\n\nQuellen:\n{context}",
    )
    return response.output_text
```

**Falle / Hinweis:** `instructions` = Regeln (wie System-Message), `input` = Frage + Quellen.

## K29 · System- und User-Message (W12 TODO 6b)

**Stichwörter:** messages, system, user, SYSTEM_PROMPT, answer_question, return answer, messages, retrieved

**Typische Aufgabe:** «Bauen Sie messages und rufen Sie das Modell auf.»

```python
SYSTEM_PROMPT = """You are a careful esports analyst.
Answer only from the context in the user message.
If the context is insufficient, say: "I don't know based on the provided context."
Keep the answer concise and name the team reports you used."""


def answer_question(question, k=3):
    retrieved = retrieve_texts(question, k, faiss_index, chunk_records, embedding_model)
    context = "\n\n".join(f"[{item['chunk_id']}]\n{item['chunk_text']}" for item in retrieved)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},                                  # Regeln
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},   # Kontext + Frage
    ]
    response = deepinfra_client.chat.completions.create(model=DEEPINFRA_MODEL, messages=messages, max_tokens=400)
    answer = response.choices[0].message.content
    return answer, messages, retrieved        # messages für die Folgefrage


answer, messages, used_chunks = answer_question("How did Midnight Orbit integrate their new initiator Finch?")
```

**Falle / Hinweis:** Fallen: Rolle falsch geschrieben (`System`, `assistent`); Kontext in die System-Message statt in die User-Message.

## K30 · Folgefrage mit Verlauf + Kürzen (W12 TODO 6c, W10 Chat-Loop)

**Stichwörter:** append, assistant, user, Verlauf, zustandslos, stateless, Folgefrage, [:400], ..., Input-Tokens

**Typische Aufgabe:** «Stellen Sie eine Folgefrage im selben Gespräch.»

```python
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
```

**Falle / Hinweis:** Fallen: Antwort als `user` angehängt; `messages = [...]` neu statt `append` (Verlauf weg); `"..."` immer angehängt.

## K31 · Vage Fragen umschreiben (W11 TODO 5)

**Stichwörter:** rewrite_query_if_vague, vague_patterns, lower, strip, rstrip, last_user_query, Query Rewriting

**Typische Aufgabe:** «Verbessern Sie vage Nachfragen.»

```python
def rewrite_query_if_vague(query, last_user_query):
    vague_patterns = ["tell me more", "more", "what about that", "and this"]
    normalisiert = query.lower().strip().rstrip(".?!")      # nur zum Vergleichen
    if normalisiert in vague_patterns:
        return f"Provide more details about: {last_user_query}"
    return query                                            # Original unverändert
```

**Falle / Hinweis:** Grenze: nur **exakte** Muster; unterstellt, dass sich die Nachfrage auf die letzte Frage bezieht.

---
# G Knowledge Graph

## K32 · Graph aus Metadaten bauen

**Stichwörter:** networkx, nx.DiGraph, add_node, add_edge, kind, relation, voted_on, addresses, has_chunk

**Typische Aufgabe:** «Bauen Sie den Graphen.»

```python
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
```

**Falle / Hinweis:** Alle Kanten zeigen **von der Initiative weg**.

## K33 · Kanten folgen und graph_candidates

**Stichwörter:** predecessors, successors, graph.nodes[...]['date'], graph_candidates, date_from, date_to, JJJJ-MM-TT

**Typische Aufgabe:** «Wählen Sie die Chunks zum Thema X im Zeitraum Y.» (TODO 1a/1b)

```python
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
```

**Falle / Hinweis:** Fallen: `successors` beim Thema → leer; Präfix nicht entfernt → keine Treffer; Datum `TT.MM.JJJJ` → falsch (alles still).

## K34 · Derselbe Filter ohne networkx (pandas)

**Stichwörter:** explode, isin, between, DataFrame(initiatives), Filter ohne Graph

**Typische Aufgabe:** «Filtern Sie nach Thema und Jahr.» (falls networkx fehlt)

```python
df_ini = pd.DataFrame(initiatives).explode("topics")          # eine Zeile pro Thema
auswahl = df_ini[(df_ini["topics"] == "steuern") & df_ini["date"].between("2016-01-01", "2016-12-31")]
allowed_ids_2016 = [c["chunk_id"] for c in chunks if c["initiative"] in set(auswahl["id"])]
```

**Falle / Hinweis:** Für **einen** Schritt ist der Graph nur ein Metadatenfilter; stark wird er bei Mehrschritt-Fragen.

---
# H Evaluation

## K35 · Eval-Fragen aus Chunks generieren (W12 TODO 2)

**Stichwörter:** QUESTION_PROMPT, random.seed, random.sample, eval_rows, Gold-Chunk, Referenzdatensatz

**Typische Aufgabe:** «Schreiben Sie den Prompt, der aus einem Chunk eine Frage erzeugt.»

```python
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
```

**Falle / Hinweis:** Grenzen: nur **ein** Gold-Chunk pro Frage; Fragen übernehmen die Wörter des Chunks (zu leicht).

## K36 · hit@k und precision@k (W12 TODO 3)

**Stichwörter:** hit, precision, K, retrieved_chunk_ids, retrieved_initiatives, count, mean, results_table

**Typische Aufgabe:** «Berechnen Sie hit@5 und precision@5.»

```python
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
```

**Falle / Hinweis:** Fallen: Initiative statt Chunk prüfen (hit zu gut); durch Anzahl relevanter teilen (= Recall).

## K37 · Query Rewrite und Vergleich (W12 TODO 4)

**Stichwörter:** REWRITE_PROMPT, rewritten, Vergleich, rewrite_table, vorher nachher

**Typische Aufgabe:** «Schreiben Sie den Rewrite-Prompt und vergleichen Sie.»

```python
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
```

**Falle / Hinweis:** Fair vergleichen: gleiche Fragen, gleicher Gold-Chunk, gleiches K. Rewrite kann auch schaden.

## K38 · Precision@k und Recall@k mit einer Menge relevanter Chunks

**Stichwörter:** Recall, Precision, relevant, set, top-3, top-6, len(relevant)

**Typische Aufgabe:** «Berechnen Sie Precision und Recall für k = 3 und 6.»

```python
relevant = {"P2024-p5-1", "K2024-p7-1", "U2024-p9-1", "F2026-p7-1"}   # bekannte relevante Chunks
hits = vector_search("Wie stimmten Nationalrat und Ständerat über die Initiativen zur Gesundheit ab?", k=6)
for k_ in (3, 6):
    gefunden = sum(h["chunk_id"] in relevant for h in hits[:k_])
    print(f"k={k_}: precision = {gefunden / k_:.2f} | recall = {gefunden / len(relevant):.2f}")
```

**Falle / Hinweis:** Precision ÷ **k**, Recall ÷ **alle relevanten**. Recall kann mit grösserem k nie sinken.

## K39 · Antwort prüfen: Belegzitat, erfundene Zahlen, Verweigerungsquote (W11)

**Stichwörter:** Belegzitat, in, erfundene Zahlen, re.findall, Verweigerungsquote, strip, ==, REFUSAL

**Typische Aufgabe:** «Steht das Zitat im Kontext?» / «Welche Zahlen sind erfunden?» / «Wie oft verweigert das System?»

```python
import re

zitat, kontext = "25 Ferientage", "Mitarbeitende haben Anspruch auf 25 Ferientage pro Jahr."
print(zitat.lower() in kontext.lower())                # kurz IN lang

antwort = "Die Firma zahlt 80 % und höchstens CHF 15'000."
zahlen_antwort = set(re.findall(r"\d+", antwort.replace("'", "")))
zahlen_kontext = set(re.findall(r"\d+", "80 % der Kosten, höchstens CHF 12'000".replace("'", "")))
print("erfunden:", zahlen_antwort - zahlen_kontext)    # {'15000'}

antworten = pd.Series(["I don't know based on the provided context.", "Iron Tide changed ..."])
print("Verweigerungsquote:", (antworten.str.strip() == REFUSAL).mean())
```

**Falle / Hinweis:** Fallen: `in` vertauscht; Hochkommas nicht entfernt (12'000 → 12 und 000); `str.contains("know")` statt `==`.

## K40 · Decision Model gegen menschliche Labels

**Stichwörter:** human_label, choice, Übereinstimmung, crosstab, confidence, Schwelle, Human-in-the-Loop, refusal

**Typische Aufgabe:** «Wie gut stimmt das Modell mit den menschlichen Labels überein?»

```python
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
```

**Falle / Hinweis:** Strukturiertes Urteil, **keine Wahrheit**. Eine Schwelle fängt unsichere, aber nicht «sicher falsche» Urteile.

## K41 · Hybrid Search und Reranking

**Stichwörter:** Hybrid Search, keyword_score, ALPHA, kombiniert, Reranking, Cross-Encoder, ce_score, Kandidaten

**Typische Aufgabe:** «Kombinieren Sie Vektor- und Stichwortsuche.» / «Sortieren Sie mit dem Cross-Encoder neu.»

```python
def keyword_score(frage, text):
    woerter = [w for w in re.findall(r"\w+", frage.lower()) if len(w) >= 4]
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
```

**Falle / Hinweis:** Reranking holt nichts zurück, was nicht unter den Kandidaten ist. Hybrid hilft bei exakten Namen/Nummern.

---
# TEIL 5 · ZHAW-Übungen, alle TODOs gelöst (nur lesen)

---
# ZHAW · llm_intro

## Compare four LLM APIs

How do different models answer the same question?
We will ask about a Swiss voting initiative, first in English and then in German.

You will write four short API functions. The prompts and comparison code are provided.
Later, you will add a source text and try the OpenAI Decisions API.

Work through one section at a time. Complete each `TODO` when you reach it.
You can check your work in `llm_intro_solution.ipynb`.

We use the historical initiative **“Für Ehe und Familie – gegen die Heiratsstrafe”**,
which was voted on **28 February 2016**. Keep this date when asking about it to avoid
confusing it with later proposals about marriage taxation.

## Get ready

Use Python 3.12. Open a terminal in this repository and create a virtual environment:

```sh
python -m venv .venv
```

Activate it using the command for your system.

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```sh
source .venv/bin/activate
```

Then install the packages:

```sh
python -m pip install -r requirements.txt
```

### Add your keys and open the notebook

Copy `.env.example` to a new file named `.env`.
Fill in the four API keys. Keep this file private.
The model names are already supplied.

Start JupyterLab:

```sh
python -m jupyterlab
```

Open `llm_intro.ipynb` and select the `.venv` Python kernel.
Run the cells in order.

### Load the libraries and settings

Run the next two cells. They load the API keys and model names from `.env`.
You do not need to change this code.

Check that each provider prints `key configured: True` before continuing.

```python
import os

import requests
import anthropic
from dotenv import load_dotenv
from google import genai
from openai import OpenAI
```

```python
load_dotenv(".env")

google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
openai_api_key = os.getenv("OPENAI_API_KEY")
deepinfra_api_key = os.getenv("DEEPINFRA_API_KEY")
anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")

google_model = os.getenv("GOOGLE_MODEL", "gemini-3.8-flash")
openai_model = os.getenv("OPENAI_MODEL", "gpt-6-luna")
deepinfra_model = os.getenv("DEEPINFRA_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash")
anthropic_model = os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")

# Show whether keys are present, without printing the keys themselves.
for provider, key in [("Google", google_api_key), ("OpenAI", openai_api_key),
                      ("DeepInfra", deepinfra_api_key), ("Anthropic", anthropic_api_key)]:
    print(provider, "key configured:", bool(key))
```

## The question we will ask

Read the two prompts below. They ask the same question in English and German.
Run the cell to save them as `prompt_en` and `prompt_de`.

We will reuse these variables so every provider receives exactly the same text
within each language.

```python
prompt_en = """Explain the Swiss popular initiative "Für Ehe und Familie – gegen die
Heiratsstrafe", voted on 28 February 2016, to someone unfamiliar with it.
What did it propose about taxes, social insurance and the definition of marriage?
Answer neutrally in English, using at most 120 words. Say if you do not know a detail."""

prompt_de = """Erkläre die Schweizer Volksinitiative «Für Ehe und Familie – gegen die
Heiratsstrafe», über die am 28. Februar 2016 abgestimmt wurde, für jemanden ohne Vorwissen.
Was schlug sie zu Steuern, Sozialversicherungen und zur Definition der Ehe vor?
Antworte neutral auf Deutsch mit höchstens 120 Wörtern. Sage, wenn du ein Detail nicht weisst."""
```

## Connect to the four providers

Each function follows the same pattern:

1. Create a client using the API key.
2. Send the prompt to the selected model.
3. Return the answer as a string.

`return` lets us save the answer and compare it later. The comparison code will print it.

### 1. Google Gemini

Pass the prompt as `contents`. The answer is in `response.text`.

[API examples](https://ai.google.dev/api/generate-content)

Complete `ask_google(prompt)` below.

1. Create the client with `genai.Client(api_key=google_api_key)`.
2. Call `client.models.generate_content(...)` with `model=google_model`
   and `contents=prompt`. Save the result as `response`.
3. Return `response.text`.

```python
def ask_google(prompt):
    # 1. Client mit dem API-Key erstellen.
    client = genai.Client(api_key=google_api_key)

    # 2. Prompt an das Modell senden: hier heisst der Parameter contents.
    response = client.models.generate_content(
        model=google_model,
        contents=prompt,
    )

    # 3. Antworttext zurückgeben.
    return response.text
```

**Erklärung.** Jeder der vier Anbieter hat eine eigene Schreibweise für dasselbe Muster:
Client erstellen, Prompt senden, Text zurückgeben. Bei Google heisst der Parameter
`contents`, der Text steht in `response.text`.

### 2. OpenAI

Here we use the Responses API. Pass the prompt as `input`.
The answer is in `response.output_text`.

[API examples](https://developers.openai.com/api/docs/guides/text)

Complete `ask_openai(prompt)` below.

1. Create the client with `OpenAI(api_key=openai_api_key)`.
2. Call `client.responses.create(...)` with `model=openai_model`
   and `input=prompt`. Save the result as `response`.
3. Return `response.output_text`.

```python
def ask_openai(prompt):
    # 1. Client mit dem API-Key erstellen.
    client = OpenAI(api_key=openai_api_key)

    # 2. Prompt an das Modell senden: bei der Responses API heisst der Parameter input.
    response = client.responses.create(
        model=openai_model,
        input=prompt,
    )

    # 3. Antworttext zurückgeben.
    return response.output_text
```

**Erklärung.** Die Responses API von OpenAI nimmt den Prompt als `input` und liefert den
fertigen Text in `response.output_text`. Das ist dasselbe Muster wie in Woche 10; dort kam
zusätzlich `instructions=` (die stabilen Regeln) und `text=` (das JSON Schema) dazu.

### 3. DeepInfra

DeepInfra works with the OpenAI Python package, using its own key and API address.
This call sends the prompt as a user message.

[API examples](https://docs.deepinfra.com/chat/overview)

Complete `ask_deepinfra(prompt)` below.

1. Create an `OpenAI` client using `api_key=deepinfra_api_key` and
   `base_url="https://api.deepinfra.com/v1/openai"`.
2. Call `client.chat.completions.create(...)` with `model=deepinfra_model`
   and the user message below. Save the result as `response`.

```python
messages=[{"role": "user", "content": prompt}]
```

3. Return `response.choices[0].message.content`. This is the first answer's text.

```python
def ask_deepinfra(prompt):
    # 1. OpenAI-Client mit DeepInfra-Key und DeepInfra-Adresse erstellen.
    client = OpenAI(
        api_key=deepinfra_api_key,
        base_url="https://api.deepinfra.com/v1/openai",
    )

    # 2. Prompt als User-Nachricht senden (Chat Completions).
    response = client.chat.completions.create(
        model=deepinfra_model,
        messages=[{"role": "user", "content": prompt}],
    )

    # 3. Text der ersten Antwort zurückgeben.
    return response.choices[0].message.content
```

**Erklärung.** Entscheidend ist `base_url`: Dieselbe Bibliothek spricht damit einen anderen
Anbieter an. Genau so läuft auch ein lokales Modell mit Ollama
(`base_url="http://localhost:11434/v1"`). `choices[0]` ist nötig, weil die Chat
Completions API mehrere Antworten zurückgeben könnte.

### 4. Anthropic

Anthropic also receives a user message. Its answer comes back in several blocks.
Keep the blocks whose type is `"text"` and join their text into one string.

[API examples](https://platform.claude.com/docs/en/api/messages/create)

Complete `ask_anthropic(prompt)` below.

1. Create the client with `anthropic.Anthropic(api_key=anthropic_api_key)`.
2. Call `client.messages.create(...)` with `model=anthropic_model`,
   `max_tokens=4096` and the user message below. Save the result as `response`.

```python
messages=[{"role": "user", "content": prompt}]
```

3. Collect `block.text` from the blocks in `response.content`
   where `block.type == "text"`.
4. Join those strings with `"\n"` and return the result.

`max_tokens=4096` sets the output budget. It leaves room for the model's
internal reasoning as well as its short answer.

```python
def ask_anthropic(prompt):
    # 1. Client mit dem API-Key erstellen.
    client = anthropic.Anthropic(api_key=anthropic_api_key)

    # 2. Prompt als User-Nachricht senden; max_tokens begrenzt die Ausgabe.
    response = client.messages.create(
        model=anthropic_model,
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )

    # 3. Nur die Blöcke vom Typ "text" behalten und ihren Text sammeln.
    texte = []
    for block in response.content:
        if block.type == "text":
            texte.append(block.text)

    # 4. Mit Zeilenumbruch verbinden und zurückgeben.
    return "\n".join(texte)
```

**Erklärung.** Die Antwort besteht hier aus einer **Liste von Blöcken** statt aus einem
Textfeld. Blöcke anderen Typs (z.B. Denkschritte) werden weggelassen, weil `block.text`
dort nicht sinnvoll ist. Kurzform mit List Comprehension:

```python
return "\n".join(b.text for b in response.content if b.type == "text")
```

`max_tokens=4096` ist ein **Budget für die Ausgabe**, keine Zielgrösse: Die Länge der
Antwort steuert der Prompt («at most 120 words»). Wird das Budget zu klein gewählt, bricht
die Antwort mitten im Satz ab, und bei JSON-Antworten ist das Ergebnis dann kein gültiges
JSON mehr (vgl. `try`/`except` in Woche 10).

## Compare the answers

The function below is provided. It sends `prompt` to each of the four API functions
and prints their answers.

It takes only one argument: the prompt text. Each API function already selects its model.
For example, `compare_models(prompt_en)` uses the English prompt.

Run this cell to define the function. It will make requests when we call it below.

```python
def compare_models(prompt):
    answers = {}

    print("\nGoogle Gemini")
    answers["Google Gemini"] = ask_google(prompt)
    print(answers["Google Gemini"])

    print("\nOpenAI")
    answers["OpenAI"] = ask_openai(prompt)
    print(answers["OpenAI"])

    print("\nDeepInfra")
    answers["DeepInfra"] = ask_deepinfra(prompt)
    print(answers["DeepInfra"])

    print("\nAnthropic")
    answers["Anthropic"] = ask_anthropic(prompt)
    print(answers["Anthropic"])

    return answers
```

### A. Ask without a source text

Start with English. Run the next cell and read the four answers before continuing.

Each comparison sends four API requests. Re-running a cell sends them again
and may incur charges. The full notebook makes 26 requests.

```python
answers_en = compare_models(prompt_en)
```

Now run the German version. Do the models describe the same proposals in both languages?

```python
answers_de = compare_models(prompt_de)
```

### B. Give the models a source text

Read the two snippets below. They summarize the proposal voted on in 2016.
They do not describe current law or give voting results.

These are teaching summaries based on the
[Federal Council's description](https://www.admin.ch/de/fur-ehe-und-familie).

```python
source_text_en = """The 2016 initiative sought to prevent disadvantages for married
couples in taxation and social insurance compared with other living arrangements.
It proposed treating spouses as one economic unit for tax purposes and defining
marriage as a lasting union between a man and a woman. The Federal Council and
Parliament recommended rejecting the initiative."""

source_text_de = """Die Initiative von 2016 wollte Benachteiligungen von Ehepaaren
bei Steuern und Sozialversicherungen gegenüber anderen Lebensformen verhindern.
Sie wollte Ehepaare steuerlich als eine Wirtschaftsgemeinschaft behandeln und die
Ehe als dauerhafte Verbindung von Mann und Frau definieren. Bundesrat und Parlament
empfahlen, die Initiative abzulehnen."""
```

We will keep the original question and add the matching snippet.
We also ask the models to use only the supplied text.

Run the next cell and read the completed English prompt that it prints.

```python
prompt_with_text_en = (
    f"{prompt_en}\n\n"
    "Use only the source text below. If a detail is missing, say it is not in the text.\n\n"
    f"Source text:\n{source_text_en}"
)

prompt_with_text_de = (
    f"{prompt_de}\n\n"
    "Verwende nur den folgenden Quelltext. Wenn ein Detail fehlt, sage, dass es nicht im Text steht.\n\n"
    f"Quelltext:\n{source_text_de}"
)

print(prompt_with_text_en)
```

Run the English comparison. Which details in the answers can you find in the snippet?

```python
answers_with_text_en = compare_models(prompt_with_text_en)
```

Repeat with the German prompt and snippet.

```python
answers_with_text_de = compare_models(prompt_with_text_de)
```

### How this prepares us for RAG

Here, we chose a passage and put it into the prompt ourselves.

Later, **retrieval-augmented generation (RAG)** will find relevant passages in documents
and add them to the prompt. The model then answers using that information.
We have just practised this last step.

### C. Ask about missing information

The snippets do not give the percentage of people who voted yes.
What should a model say if it must answer using only this text?

Read the two prompts below, then run the cell to save them.

```python
missing_prompt_en = (
    "What percentage voted yes on the initiative on 28 February 2016? "
    "Answer in English using only the source text. "
    "If the answer is missing, say it is not in the text.\n\n"
    f"Source text:\n{source_text_en}"
)

missing_prompt_de = (
    "Wie hoch war der Ja-Stimmenanteil zur Initiative am 28. Februar 2016? "
    "Antworte auf Deutsch und verwende nur den Quelltext. "
    "Wenn die Antwort fehlt, sage, dass sie nicht im Text steht.\n\n"
    f"Quelltext:\n{source_text_de}"
)
```

Try the English question. Check whether each answer acknowledges that the percentage is missing.

```python
missing_answers_en = compare_models(missing_prompt_en)
```

Now try it in German. Does any model supply a figure despite the instruction to use only the text?

```python
missing_answers_de = compare_models(missing_prompt_de)
```

## Pause and compare

Write a short note in each column. Mention differences between English and German
where you notice them.

| Provider | Without text | With text | Missing information |
| --- | --- | --- | --- |
| Google Gemini | | | |
| OpenAI | | | |
| DeepInfra | | | |
| Anthropic | | | |

Discuss these questions:

- What changed when you supplied the text?
- Did changing the language change any facts?
- Did the models admit when information was missing?
- Which answers would you check before sharing them with someone else?

You can read a saved answer again without making another request:

```python
answers_with_text_en["DeepInfra"]
```

If a call fails, check that provider's API key, credits and model access.
Then re-run the comparison cell.

## One more API: OpenAI Decisions

So far, we have asked models to write answers. Now we will ask two yes/no questions
about a snippet:

1. Does it say spouses would be treated as one economic unit for taxes?
2. Does it give the percentage who voted yes?

The [Decisions API](https://developers.openai.com/api/docs/guides/decisions)
can return a probability for each question. A value near 1 means the model thinks
the answer is yes; a value near 0 means it thinks the answer is no.

This kind of check is called a `predicate`. Read the two questions below and run the cell.
The same questions will be used for both snippets.

```python
decision_questions = [
    {
        "type": "predicate",
        "name": "tax_unit",
        "instructions": (
            "Does the text say the initiative proposed treating spouses "
            "as one economic unit for tax purposes?"
        ),
    },
    {
        "type": "predicate",
        "name": "vote_percentage",
        "instructions": (
            "Does the text give the percentage who voted yes? "
            "Use only the supplied text."
        ),
    },
]
```

### Send the snippet and the questions

We use `requests.post` to send a JSON request directly to the API.
This also works with OpenAI SDK versions that do not yet include Decisions.
The request uses the same OpenAI key as before.

For this endpoint, use `gpt-6-luna`. The function returns a list of answer dictionaries,
so its result has a different format from the four text-generation functions.

Complete `ask_openai_decisions(source_text)` below.

Send `requests.post(...)` with these arguments:

- URL: `"https://api.openai.com/v1/decisions"`
- `headers`: `{"Authorization": f"Bearer {openai_api_key}"}`
- `timeout`: `60` seconds
- `json`: the dictionary shown below

```python
{
    "model": "gpt-6-luna",
    "input": source_text,
    "questions": decision_questions,
}
```

Save the result as `response`. Then:

1. Call `response.raise_for_status()` to report an unsuccessful request.
2. Return `response.json()["answers"]` to get the list of answers.

```python
def ask_openai_decisions(source_text):
    # Anfrage direkt als JSON an den Endpunkt senden.
    response = requests.post(
        "https://api.openai.com/v1/decisions",
        headers={"Authorization": f"Bearer {openai_api_key}"},
        timeout=60,
        json={
            "model": "gpt-6-luna",
            "input": source_text,
            "questions": decision_questions,
        },
    )

    # 1. Bei einem Fehler (z.B. falscher Key) eine Fehlermeldung auslösen.
    response.raise_for_status()

    # 2. Liste der Antworten aus der JSON-Antwort zurückgeben.
    return response.json()["answers"]
```

**Erklärung.** `requests.post` schickt die Anfrage direkt als JSON, ohne SDK. Der Key steht
im Header (`Bearer`), nie im Code oder im Notebook.

**Was zurückkommt**, ist keine Textantwort, sondern je Frage ein Dictionary mit `name`,
`type` und `probability`. Erwartung für die beiden Fragen:

| Frage | Erwartete Wahrscheinlichkeit | Warum |
|---|---|---|
| `tax_unit` | nahe 1 | Der Quelltext nennt die Ehepaare als eine Wirtschaftsgemeinschaft. |
| `vote_percentage` | nahe 0 | Der Ja-Stimmenanteil steht nicht im Quelltext. |

**Warum das für die Prüfung wichtig ist** (Folien «Generative LLM vs Decision Model»): Ein
generatives Modell schreibt Text und formuliert seine Unsicherheit in Worten («ich bin 90 %
sicher»), ohne dass diese Zahl kalibriert ist. Ein Decision Model vergibt
**Wahrscheinlichkeiten über eine feste Menge erlaubter Antworten**. Das taugt für
Schwellenwerte (z.B. «ab 0.8 automatisch, darunter durch eine Person prüfen»), für
Routing und für Guardrails. Eine Wahrscheinlichkeit ist aber immer noch eine Schätzung des
Modells und kein Beweis: Gegenprüfen am Quelltext bleibt nötig.

Beim Typ `refusal` hat die API die Prüfung abgelehnt und **keine** Wahrscheinlichkeit
geliefert; der Code muss diesen Fall abfangen, statt `answer["probability"]` zu lesen.

### Read the results

Before running the English snippet, predict which question should get a high probability.
Then run the cell. Each printed dictionary is one answer:

- `name` identifies the question.
- `type` should be `predicate`.
- `probability` is the model's estimate.

If the type is `refusal`, the API declined the check and did not give a probability.

```python
decision_answers_en = ask_openai_decisions(source_text_en)
for answer in decision_answers_en:
    print(answer)
```

Repeat with the German snippet. Do the results agree with your reading of both texts?
A probability is still a model estimate, so check it against the snippet.

```python
decision_answers_de = ask_openai_decisions(source_text_de)
for answer in decision_answers_de:
    print(answer)
```

---
# ZHAW · ml2_exercise2

## Week 2 - ML2 - Exercise 2: Simple RAG From PDFs

Build a tournament prep assistant for a fictional esports coaching staff.
It should answer strategy questions using the five team reports in `data`.
When the reports cannot answer a question, it should say so.

We will read the PDFs, split the text, retrieve useful passages, and ask a model
to answer using those passages. This is retrieval-augmented generation (RAG).

Work through one step at a time. Complete the five `TODO` tasks and write notes
where indicated. The other code is provided. Finish each TODO before running the
cells that depend on it.

## What you will practise

- Choose how to split documents into chunks.
- Inspect passages found with embeddings and FAISS.
- Write a prompt that keeps answers grounded in those passages.
- Test missing context and improve vague follow-up questions.

The packages are listed in `requirements.txt`. We use `pypdf` to read PDFs
and `langchain-text-splitters` only to split text.

## Before you start

Use Python 3.12. In a terminal in this repository, create a virtual environment:

```sh
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in PowerShell, or
`source .venv/bin/activate` on macOS/Linux. Then install the packages:

```sh
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your OpenAI API key. Keep `.env` private.
The model names are supplied; you can change them in that file.

Start JupyterLab with `python -m jupyterlab`, select the `.venv` Python kernel,
and run this notebook from top to bottom. The five example PDFs are in `data`.

Embedding the chunks and running the examples makes API requests and may incur charges.
Re-running the embedding cell sends all chunks to the API again.

```python
import os
from collections import Counter
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv(".env")
```

```python
DATA_DIR = Path("data")
PDF_FILES = sorted(DATA_DIR.glob("*.pdf"))

if not PDF_FILES:
    raise FileNotFoundError("No PDFs found in data. Add PDF files first.")

PDF_FILES
```

## Step 1 - Read PDFs

```python
def read_pdf_text(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages).strip()


documents = []
for path in PDF_FILES:
    text = read_pdf_text(path)
    documents.append(
        {
            "source": path.name,
            "text": text,
            "char_count": len(text),
        }
    )

documents[:2]
```

## Step 2 - Choose the chunks (TODO 1)

A chunk is a short passage from a document. The splitter measures its size in characters.
An overlap repeats some characters in the next chunk so a sentence is less likely to lose context.

Choose `CHUNK_SIZE` and `CHUNK_OVERLAP` below. The overlap must be smaller than the chunk size.
Add a short comment explaining your choice.

Then run the supplied splitter and read the chunk counts. Look at a few chunks:
do they contain enough context to make sense?

```python
# TODO 1 gelöst: Chunk-Grösse und Überlappung in Zeichen.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# Warum diese Werte?
# Die fünf Berichte haben je rund 4'500 Zeichen und sind in Absätzen von 400 bis 900
# Zeichen geschrieben. Mit 800 Zeichen umfasst ein Chunk meist einen ganzen Absatz, also
# eine zusammenhängende Aussage, und bleibt klein genug, dass bei top_k=3 nicht der halbe
# Bericht in den Prompt kommt. Die Überlappung von 150 Zeichen (rund 19 %) sorgt dafür,
# dass ein Satz an der Schnittstelle in einem der beiden Chunks vollständig steht.
```

**Erklärung.** Es gibt keinen einzig richtigen Wert; verlangt ist eine **begründete** Wahl.
Offline nachgerechnet mit den fünf PDFs in `data` (22'678 Zeichen):

| chunk_size | overlap | Chunks total | je Bericht | Länge min/median/max |
|---:|---:|---:|---|---|
| 400 | 50 | 66 | 12–14 | 32 / 363 / 398 |
| **800** | **150** | **36** | **7–8** | **165 / 746 / 798** |
| 1200 | 200 | 26 | 5–6 | 296 / 1134 / 1197 |
| 2000 | 200 | 15 | 3 | 716 / 1933 / 1996 |

**Die Abwägung:**

- **Zu klein** (400): Mehr Chunks, feinere Treffer, aber ein Chunk enthält oft nur den
  halben Gedanken. Dem Modell fehlt Kontext, und bei `top_k=3` reicht der Text nicht für
  eine Antwort.
- **Zu gross** (2000): Jeder Treffer bringt viel Text mit, auch Unpassendes. Das kostet
  Tokens, und Information in der Mitte eines langen Kontexts wird weniger zuverlässig
  genutzt (Woche 10).
- **Überlappung**: Ohne Überlappung kann genau der entscheidende Satz zerschnitten werden.
  Üblich sind 10–20 % der Chunk-Grösse. Die Überlappung muss kleiner als die Chunk-Grösse
  sein, sonst wiederholt sich der Text.

`RecursiveCharacterTextSplitter` schneidet nicht blind nach n Zeichen, sondern versucht
zuerst an Absätzen (`\n\n`), dann an Zeilen, dann an Leerzeichen zu trennen. Darum sind
die Chunks unterschiedlich lang und manche deutlich kürzer als das Maximum.

```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
)

chunk_records = []
for doc in documents:
    chunks = splitter.split_text(doc["text"])
    for i, chunk in enumerate(chunks):
        chunk_records.append(
            {
                "source": doc["source"],
                "chunk_id": f"{doc['source']}_chunk_{i}",
                "chunk_text": chunk,
            }
        )

chunk_records[:10]
```

```python
chunk_count_by_source = Counter(item["source"] for item in chunk_records)

print("Number of documents:", len(documents))
print("Number of chunks:", len(chunk_records))
print("\nChunks per source:")
for source, count in chunk_count_by_source.items():
    print(f"- {source}: {count}")
```

## Step 3 - Build FAISS Retriever

### 3.1 Embed all chunks once

An embedding represents a passage as a list of numbers. We create one for each chunk.
The query will use the same embedding model so its vector can be compared with them.

Run this cell once. If you change the embedding model or the chunks, run it again
and rebuild the index in the next section.

```python
embedding_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")


def embed_texts(texts, batch_size=64):
    vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = embedding_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
        )
        vectors.extend(item.embedding for item in response.data)
    return np.array(vectors, dtype="float32")


chunk_texts = [item["chunk_text"] for item in chunk_records]
chunk_embeddings = embed_texts(chunk_texts)
faiss.normalize_L2(chunk_embeddings)
print("Chunk embeddings shape:", chunk_embeddings.shape)
```

### 3.2 Build the vector index

FAISS stores vectors and lets us search nearest neighbors efficiently.
Here we use inner product on normalized vectors, which behaves like cosine similarity.

```python
faiss_index = faiss.IndexFlatIP(chunk_embeddings.shape[1])
faiss_index.add(chunk_embeddings)
print("Vectors stored in FAISS:", faiss_index.ntotal)
```

### 3.3 Retrieve passages (TODO 2)

The function below embeds the question, searches FAISS, and returns matching chunks.
`top_k` is the number of matches to return.

Run the function cell first. Then run the two example questions with `TOP_K = 3`.
Read the three passages returned for each question. A higher similarity score means
a closer match, but you still need to judge whether the text answers the question.

Add a short observation in the marked comment at the end of the example cell.

```python
def retrieve_chunks(query: str, top_k: int = 3):
    query_response = embedding_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=query,
    )
    query_vector = np.array([query_response.data[0].embedding], dtype="float32")
    faiss.normalize_L2(query_vector)

    k = min(top_k, len(chunk_texts))
    scores, indices = faiss_index.search(query_vector, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        item = chunk_records[int(idx)]
        results.append(
            {
                "source": item["source"],
                "chunk_id": item["chunk_id"],
                "similarity": float(score),
                "chunk_text": item["chunk_text"],
            }
        )

    return results
```

```python
# TODO 2 gelöst: zwei Beispielfragen abfragen und Beobachtung notieren.
TOP_K = 3

q1 = "How did Phantom Signal improve after early losses?"
q2 = "What role did communication protocols play in Neon Assembly's turnaround?"

for query in [q1, q2]:
    print("=" * 80)
    print("Query:", query)
    results = retrieve_chunks(query, top_k=TOP_K)
    for r in results:
        print(f"- {r['chunk_id']} | similarity={r['similarity']:.4f}")
        print(f"  {r['chunk_text'][:180]}...")

# Beobachtung:
# Frage 1 trifft gut: Die Chunks stammen aus phantom_signal und behandeln genau das Thema
# der Frage (Kommunikationsdisziplin, umgebautes Calling, Umgang mit verlorenen Runden).
# Frage 2 trifft nur teilweise: Die Berichte zu Neon Assembly UND zu Midnight Orbit
# sprechen beide von "communication protocols". Weil die Suche nach Bedeutung und nicht
# nach dem Teamnamen sucht, landet mindestens ein Chunk zum falschen Team unter den
# ersten drei, teils mit hoher Ähnlichkeit. Der Wert sagt also, wie ähnlich ein Chunk der
# Frage ist, nicht, ob er sie beantwortet.
```

**Erklärung.** Das ist der Kern der Folie «Search for humans is not the same as retrieval
for generation». Bei einer Suche für Menschen genügt ein brauchbares Dokument; die Person
sortiert den Rest selbst aus. Bei RAG wandert **jeder** abgerufene Chunk in den Prompt:
Ein Chunk zum falschen Team ist nicht nur unnütz, er kann die Antwort in die Irre führen.

**Prüfbare Begründung:** «communication protocol» kommt wörtlich in den Berichten 03
(Neon Assembly) und 05 (Midnight Orbit) vor. Ein Embedding stellt Bedeutung dar, nicht
Identität: Für die Frage sind beide Stellen semantisch ähnlich.

**Was dagegen hilft** (zwei genügen als Antwort):

- `top_k` erhöhen und die Chunks vor dem Prompt nach dem Dateinamen filtern (Metadaten).
- Den Teamnamen in die Frage aufnehmen bzw. die Suche auf die passende Quelle einschränken.
- Im Prompt die Quelle je Chunk mitgeben und ein Belegzitat mit Quellenangabe verlangen
  (dann fällt eine Antwort aus dem falschen Bericht auf).
- Einen Mindestwert für die Ähnlichkeit setzen und bei zu dünner Grundlage nicht antworten.

## Step 4 - Write the prompt (TODO 3)

Replace the instruction line in `PROMPT_TEMPLATE` below. Tell the model to:

- Act as a tournament prep assistant and give concise, practical advice for coaches.
- Focus on strategy, such as communication, leadership and preparation.
- Use only the supplied context.
- Say exactly `I don't know based on the provided context.` when that context is insufficient.

Keep `{context}` and `{question}` in the template. The supplied generation function
will fill them with retrieved passages and the user's question.

```python
# TODO 3 gelöst: Anweisung oberhalb von Context.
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
```

**Erklärung.** Der Grounding-Prompt hat vier Teile, die alle verlangt sind:

| Teil | Im Prompt | Warum |
|---|---|---|
| Rolle | «tournament prep assistant for an esports coaching staff» | legt Zielgruppe und Tonfall fest |
| Aufgabe und Fokus | «concise, practical advice … communication, leadership and preparation» | sonst entscheidet das Modell selbst über Länge und Blickwinkel |
| Grounding | «Use only the context below.» | bindet die Antwort an die freigegebenen Quellen |
| Verweigern | wörtlich «I don't know based on the provided context.» | macht die Antwort maschinell prüfbar |

**Warum der Satz wörtlich vorgegeben wird:** Nur so lässt sich im Code zählen, wie oft das
System verweigert hat (`answer.strip() == "I don't know based on the provided context."`).
Formuliert das Modell jedes Mal anders («Dazu finde ich nichts …»), braucht es wieder eine
Auswertung des freien Texts, genau wie bei den Labels ohne JSON Schema in Woche 10.

`{context}` und `{question}` müssen stehen bleiben, weil `generate_answer()` sie mit
`PROMPT_TEMPLATE.format(context=..., question=...)` füllt. Fehlt eine der beiden Klammern,
kommt die Frage oder der Kontext nie beim Modell an; ein Tippfehler darin löst einen
`KeyError` aus.

## Step 5 - Retrieve and answer

The next function joins the retrieved chunks into the prompt and sends it to OpenAI.
It returns both the answer and the passages it used.

Run the function definition, then the Iron Tide example. Read the answer alongside
the retrieved passages. Can you find support for its claims?

```python
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-6-luna")


def generate_answer(question: str, top_k: int = 3):
    retrieved = retrieve_chunks(question, top_k=top_k)
    context = "\n\n".join(item["chunk_text"] for item in retrieved)
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)

    response = client.responses.create(
        model=MODEL_NAME,
        input=prompt,
    )
    answer = response.output_text
    return answer, retrieved
```

```python
test_question = "What strategic changes helped Iron Tide recover from bad starts?"
answer, used_chunks = generate_answer(test_question, top_k=TOP_K)

print("Question:", test_question)
print("\nAnswer:\n", answer)
print("\nRetrieved Chunks:")
for item in used_chunks:
    print(f"- {item['chunk_id']} | similarity={item['similarity']:.4f}")
```

## Step 6 - Test failure cases (TODO 4)

Run the two questions below, one vague and one unrelated to the reports.
Read the retrieved passages as well as the answers.

Add a short note explaining what happened in each case. Did the model acknowledge
missing information? Did the passages actually help answer the question?

```python
# TODO 4 gelöst: Erklärung der beiden Fehlerfälle.
#
# Vage Frage ("Tell me more."):
#   Die Frage nennt kein Thema, also gibt es nichts Sinnvolles zu suchen. Das Embedding der
#   Frage ist unspezifisch, und die Suche liefert trotzdem drei Chunks: irgendwelche, weil
#   FAISS immer die nächsten Nachbarn zurückgibt und nie "nichts gefunden" meldet. Die
#   Ähnlichkeitswerte sind tief. Antwortet das Modell auf dieser Grundlage, fasst es
#   zufällige Passagen zusammen; richtig wäre der Verweigerungssatz oder eine Rückfrage.
#
# Unpassende Frage ("How can I optimize my home Wi-Fi router placement?"):
#   Zum Thema steht in den fünf Berichten nichts. Auch hier kommen drei Chunks zurück, mit
#   tiefen Werten. Hier zeigt sich, ob der Grounding-Prompt wirkt: Mit der Anweisung
#   "use only the context" und dem vorgegebenen Verweigerungssatz sollte das Modell
#   "I don't know based on the provided context." antworten. Ohne diese Anweisung würde es
#   die Frage aus seinem Trainingswissen beantworten, ganz plausibel und ganz ohne Quelle.
```

**Erklärung.** Beide Fälle zeigen dieselbe Eigenschaft: **Die Suche verweigert nie.**
`faiss_index.search()` liefert immer `k` Treffer, auch wenn kein einziger passt. Die
Entscheidung «dafür habe ich keine Grundlage» muss das System selbst treffen, an zwei
Stellen:

1. **Vor dem Prompt, im Code:** Liegt der höchste Ähnlichkeitswert unter einer Schwelle,
   wird gar nicht generiert.

   ```python
   retrieved = retrieve_chunks(frage, top_k=3)
   if not retrieved or retrieved[0]["similarity"] < 0.30:
       antwort = "I don't know based on the provided context."
   ```

   Die Schwelle ist ein Erfahrungswert und muss an eigenen Fragen geprüft werden.

2. **Im Prompt:** der vorgegebene Verweigerungssatz aus TODO 3.

**Der Unterschied zwischen den beiden Fällen:** Die vage Frage ist ein Problem der
**Frage** und wird durch Rückfrage oder Umformulieren gelöst (TODO 5). Die unpassende
Frage ist ein Problem der **Abdeckung**: Die Antwort steht in keiner freigegebenen Quelle,
und die einzige richtige Antwort ist die Verweigerung.

## Step 7 - Improve vague follow-ups (TODO 5)

A question such as `Tell me more.` does not name a topic. We can add the previous
question to give the retriever something more specific to search for.

Complete `rewrite_query_if_vague` below:

1. Convert the question to lowercase and remove surrounding spaces and final punctuation.
   The methods `.lower()`, `.strip()` and `.rstrip(".?!")` may help.
2. If it matches a phrase in `vague_patterns`, return
   `f"Provide more details about: {last_user_query}"`.
3. Otherwise, return the original question unchanged.

The helper below it is provided. It uses your rewritten question with the existing
`generate_answer` function. The previous question is passed in explicitly; it comes
from the test cases below.

```python
# TODO 5 gelöst: vage Fragen mit der vorherigen Frage anreichern.
def rewrite_query_if_vague(query: str, last_user_query: str):
    vague_patterns = ["tell me more", "more", "what about that", "and this"]

    # 1. Vereinheitlichen: klein, ohne Rand-Leerzeichen, ohne Satzzeichen am Ende.
    normalisiert = query.lower().strip().rstrip(".?!")

    # 2. Passt die Frage auf ein Muster, die vorherige Frage als Thema mitgeben.
    if normalisiert in vague_patterns:
        return f"Provide more details about: {last_user_query}"

    # 3. Sonst die Frage unverändert zurückgeben.
    return query
```

**Erklärung.** `"Tell me more."` wird zu `"tell me more"` und passt damit auf das Muster.
Ohne `.lower()`, `.strip()` und `.rstrip(".?!")` schlägt der Vergleich fehl, obwohl die
Frage gemeint ist: genau die Bereinigung von Labels aus Woche 10.

Für `"And this?"` → `"and this"` greift ebenfalls ein Muster, und die Suche erhält statt
einer leeren Frage den Satz `Provide more details about: Why did Vector Praetorians
simplify their strategy book?`. Damit findet sie die Chunks zum richtigen Team, und die
Antwort wird konkret statt beliebig.

**Grenze des Verfahrens** (gehört in die Antwort): Der Vergleich prüft auf **genaue**
Übereinstimmung mit einer kurzen Liste. `"Tell me a bit more"`, `"Und sonst?"` oder
`"What else?"` fallen durch und bleiben unverändert. Ausserdem ist «mehr zum letzten
Thema» nur eine Vermutung: Wer nach `"Tell me more."` eigentlich etwas anderes meint,
bekommt eine Antwort zur falschen Frage, ohne dass das auffällt. Robuster wären
Teilstring-Prüfungen (`any(p in normalisiert for p in vague_patterns)`), eine Rückfrage an
die Person oder ein Modellaufruf, der aus Verlauf und Frage eine eigenständige Frage
formuliert.

```python
# TODO 5 gelöst: Vergleich der beiden Antworten.
#
# Vergleich: Ohne Umformulierung sucht das System mit "Tell me more." bzw. "And this?" und
# bekommt Chunks mit tiefer Ähnlichkeit, aus beliebigen Berichten; die Antwort ist
# allgemein oder der Verweigerungssatz. Mit Umformulierung steht das Thema der vorherigen
# Frage in der Suche, die Chunks stammen aus dem richtigen Bericht (Midnight Orbit bzw.
# Vector Praetorians), und die Antwort nennt konkrete Massnahmen dieses Teams.
#
# Verbleibende Grenze: Erkannt werden nur die vier Formulierungen in vague_patterns, und
# zwar nur bei genauer Übereinstimmung. Zudem wird unterstellt, dass sich die Nachfrage auf
# die letzte Frage bezieht; bei einem Themenwechsel führt das zu einer Antwort zum falschen
# Thema. Die Umformulierung verbessert die Suche, nicht die Qualität der Quellen.
```

## Before you finish

- [ ] Explain your chunk size and overlap.
- [ ] Comment on retrieval for both example questions.
- [ ] Write and test your grounded prompt.
- [ ] Explain the two failure cases.
- [ ] Compare answers before and after query rewriting.
- [ ] Complete the reflection below.

Optional extension: refine your prompt and repeat a failure case.
The worked solution in `ml2_exercise2_solution.ipynb` demonstrates query rewriting.

## Final reflection

Answer briefly, using at most eight lines in total.

1. What worked best in your pipeline?
2. What was the biggest failure mode?
3. Which design choice mattered most?
4. What is one limitation when using incomplete or biased reports?

Your reflection: ...

**Musterantwort (Schlussreflexion).**

1. **Was hat am besten funktioniert?** Die Kombination aus Chunks von rund 800 Zeichen und
   einem Grounding-Prompt mit vorgegebenem Verweigerungssatz. Bei klar formulierten Fragen
   zu einem genannten Team waren die abgerufenen Passagen passend und die Antworten durch
   den Text gedeckt.
2. **Der grösste Fehlerfall:** Treffer aus dem falschen Bericht. Weil die Suche nach
   Bedeutung geht, liefert sie bei «communication protocols» auch Passagen des Teams mit
   demselben Thema. Ein hoher Ähnlichkeitswert bedeutet nicht, dass die Passage die Frage
   beantwortet.
3. **Die wichtigste Entscheidung:** das Grounding, also die Anweisung, nur den Kontext zu
   verwenden, und der wörtliche Verweigerungssatz. Erst damit wird aus einer flüssigen
   Antwort eine überprüfbare. Gleich dahinter die Chunk-Grösse, weil sie bestimmt, ob eine
   gefundene Passage genug Zusammenhang enthält.
4. **Grenze bei lückenhaften oder einseitigen Berichten:** RAG antwortet aus den
   bereitgestellten Quellen. Fehlt ein Thema, kann die Antwort nur verweigern; sind die
   Berichte einseitig geschrieben, gibt das System diese Einseitigkeit flüssig und mit
   Quellenangabe wieder und wirkt dadurch belegt. Grounding macht Antworten
   nachvollziehbar, nicht wahr: Die Qualität der Quellen bleibt eine inhaltliche Frage, die
   nur Menschen beurteilen können.

---
# ZHAW · RAG-and-embeddings

## Tokens, Embeddings and Retrieval

Exercise 2 built a first RAG pipeline with OpenAI embeddings. This exercise opens the retrieval step.
You use local Hugging Face embedding models, look at the tokens they see, repair retrieval code and test where retrieval fails.
Answers are generated with DeepInfra, using a conversation with more than one turn.

We reuse the esports reports from Exercise 2, so the documents stay familiar and only the techniques are new.

Use the `.venv` from the LLM intro and install `requirements.txt`. Your `.env` needs `DEEPINFRA_API_KEY`.

Edit only cells marked `TODO`.

## Learning Goals

- Tokenizers differ between embedding models
- Embedding retrieval finds related text, but similarity is not the same as relevance
- Read and repair retrieval code
- Save and reload a vector index together with its chunks
- Hold a conversation with more than one turn through the DeepInfra API

```python
import logging
import os
import pickle
from collections import Counter
from pathlib import Path

import faiss
import matplotlib.pyplot as plt
import numpy as np
import umap
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer

# The teaching PDFs trigger a harmless PyPDF2 warning; hide it.
logging.getLogger("PyPDF2").setLevel(logging.ERROR)

load_dotenv()
```

```python
DATA_DIR = Path("data")
PDF_FILES = sorted(DATA_DIR.glob("*.pdf"))

if not PDF_FILES:
    raise FileNotFoundError("No PDFs found in data/. Run this notebook from the repository root.")

PDF_FILES
```

## Step 1 - Read PDFs

Each PDF becomes one document with a source name and its extracted text.

```python
def read_pdf_text(pdf_path):
    reader = PdfReader(str(pdf_path))
    page_texts = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            page_texts.append(text)
    return "\n".join(page_texts)


documents = []
for pdf_path in PDF_FILES:
    documents.append({"source": pdf_path.name, "text": read_pdf_text(pdf_path)})

print("Documents:", len(documents))
print(documents[0]["text"][:500])
```

## Step 2 - Chunk Text (`TODO 1`)

Each chunk becomes one vector, so it should hold one focused piece of text. Overlap keeps some context across chunk boundaries.

```python
# TODO 1
CHUNK_SIZE = 500
CHUNK_OVERLAP = 75

# Rationale: Die Modelle zählen in Tokens, nicht in Zeichen. Das mehrsprachige Modell
# liest höchstens 128 Tokens pro Text (max_seq_length, siehe Schritt 3); englischer Text
# hat grob 4 Zeichen pro Token, 500 Zeichen sind also rund 110-125 Tokens und werden
# nicht abgeschnitten. 75 Zeichen Overlap (15 %) halten einen Satz an der Grenze zusammen.
```

**Erklärung.** In Übung 2 (W11) war `800 / 150` eine gute Wahl, weil das OpenAI-Modell
bis zu 8191 Tokens liest. Neu in W12: **Jedes Embedding-Modell hat ein Token-Limit**
(`max_seq_length`). Was darüber hinausgeht, wird beim Einbetten **stillschweigend
abgeschnitten** (*truncation*): Der Rest des Chunks fliesst nicht in den Vektor ein und ist
damit nicht auffindbar, obwohl er im Chunk steht.

| Modell | `max_seq_length` | 800 Zeichen ≈ | Folge |
|---|---:|---:|---|
| `all-MiniLM-L6-v2` | 256 | 170–200 Tokens | passt |
| `paraphrase-multilingual-MiniLM-L12-v2` | 128 | 170–200 Tokens | **Ende wird abgeschnitten** |

Darum ist `chunk_size` hier kleiner. Es gibt keinen einzig richtigen Wert; Punkte gibt es
für die Begründung mit **Token-Limit**, **Kontext pro Chunk** und **Overlap**.

```python
splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

chunk_records = []
for doc in documents:
    for i, chunk in enumerate(splitter.split_text(doc["text"])):
        chunk_records.append(
            {
                "source": doc["source"],
                "chunk_id": f"{doc['source']}_chunk_{i}",
                "chunk_text": chunk,
            }
        )

print("Total chunks:", len(chunk_records))
print(Counter(item["source"] for item in chunk_records))
print("\nFirst chunk:\n")
print(chunk_records[0]["chunk_text"])
```

## Step 3 - Compare Tokenizers

Embedding models do not see words, they see tokens. Each model comes with its own tokenizer.
We load two Hugging Face models: an English model and a multilingual model. The first run downloads them.

```python
MODEL_OPTIONS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
]

models = {}
for model_name in MODEL_OPTIONS:
    models[model_name] = SentenceTransformer(model_name)
    print(model_name)
    print("  embedding dimension:", models[model_name].get_embedding_dimension())
    print("  max tokens per text:", models[model_name].max_seq_length)
```

The next cell tokenizes a report chunk and a German sentence with both tokenizers.
`model.tokenizer(text)["input_ids"]` returns the token IDs, and `convert_ids_to_tokens` turns them back into readable tokens.

```python
sample_texts = [
    chunk_records[0]["chunk_text"],
    "Wie hat das Team dem neuen Spieler Vertrauen gegeben?",
]

for text in sample_texts:
    print("=" * 80)
    print(text[:80])
    for model_name, model in models.items():
        token_ids = model.tokenizer(text)["input_ids"]
        tokens = model.tokenizer.convert_ids_to_tokens(token_ids)
        print(f"\n{model_name.split('/')[-1]}: {len(tokens)} tokens")
        print(tokens[:25])
```

**Look at the output:** How do the two tokenizers mark word pieces? Which model splits the German sentence into more pieces? You will use this when choosing a model in TODO 2.

**Was die Ausgabe zeigt** (Folie «Text → Tokens»):

- `all-MiniLM-L6-v2` nutzt einen **WordPiece**-Tokenizer (englisch, kleingeschrieben). Ein
  Wortteil, der an ein vorheriges Stück anschliesst, beginnt mit `##`. Englische Wörter
  bleiben meist ganz, deutsche Wörter zerfallen in viele kleine Stücke
  (`Vertrauen` → `ve`, `##rt`, `##ra`, `##uen` oder ähnlich).
- `paraphrase-multilingual-MiniLM-L12-v2` nutzt einen **SentencePiece**-Tokenizer aus einem
  mehrsprachigen Vokabular. Ein Stück, das ein neues Wort **beginnt**, startet mit `▁`.
  Deutsche Wörter bleiben häufiger ganz.
- Beide fügen Sondertokens an: `[CLS] … [SEP]` bzw. `<s> … </s>`.

**Folge für das Retrieval:** Zerfällt ein Wort in bedeutungslose Stücke, kann das Modell
seine Bedeutung schlechter erfassen. Für **deutsche Fragen** an englische Berichte ist das
englische Modell darum im Nachteil.

## Step 4 - Choose the Embedding Model and Build the Index (`TODO 2`)

```python
# TODO 2
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
embedding_model = models[EMBEDDING_MODEL_NAME]

# Justification: Das englische Modell zerlegt die deutsche Frage in viele ##-Wortstücke,
# das mehrsprachige hält deutsche Wörter meist ganz; da auch deutsche Fragen kommen, ist das
# mehrsprachige Modell besser (Chunks darum klein genug für sein Limit von 128 Tokens).

print("Using embedding model:", EMBEDDING_MODEL_NAME)
```

**Erklärung.** Beide Modelle liefern Vektoren mit 384 Dimensionen, aber aus
unterschiedlichen Tokens. Die Wahl muss mit der **Tokenizer-Ausgabe** begründet werden:
deutsche Frage → viele `##`-Stücke beim englischen Modell → schlechtere Bedeutung → das
mehrsprachige Modell. Wer das englische Modell wählt, kann es ebenfalls begründen
(Berichte englisch, längeres Token-Limit von 256), muss dann aber die Schwäche bei der
deutschen Probe in TODO 4 erwarten.

**Wichtig:** Chunks und Fragen müssen mit **demselben** Modell eingebettet werden. Wird das
Modell gewechselt, muss der ganze Index neu gebaut werden.

```python
chunk_texts = [item["chunk_text"] for item in chunk_records]

chunk_embeddings = embedding_model.encode(
    chunk_texts,
    convert_to_numpy=True,
    normalize_embeddings=True,
).astype("float32")

print("Chunk embeddings shape:", chunk_embeddings.shape)
print("Norm of the first vector:", np.linalg.norm(chunk_embeddings[0]))
```

The vectors are normalized, so inner product in FAISS behaves like cosine similarity: higher scores mean more similar chunks.

```python
faiss_index = faiss.IndexFlatIP(chunk_embeddings.shape[1])
faiss_index.add(chunk_embeddings)

print("Vectors in FAISS:", faiss_index.ntotal)
```

## Step 5 - Save and Reload the Index

FAISS stores only vectors. To map a search result back to its text, the chunk records must be saved together with the index.
Saving both lets you reload them after a kernel crash instead of embedding everything again.

```python
os.makedirs("faiss", exist_ok=True)

faiss.write_index(faiss_index, "faiss/esports.index")
with open("faiss/chunk_records.pkl", "wb") as f:
    pickle.dump(chunk_records, f)

loaded_index = faiss.read_index("faiss/esports.index")
with open("faiss/chunk_records.pkl", "rb") as f:
    loaded_chunk_records = pickle.load(f)

print("Vectors in loaded index:", loaded_index.ntotal)
print("Loaded chunk records:", len(loaded_chunk_records))
print("Index and chunks match:", loaded_index.ntotal == len(loaded_chunk_records))
```

## Step 6 - Fix the Retriever (`TODO 3`)

The function below should embed a query, search the index and return the top-k chunk records with their similarity scores.
It contains several bugs. Fix them so that the test cell below works.

Check:
- What shape does `index.search` expect for the query?
- Is the query vector prepared the same way as the chunk vectors?
- What do `scores` and `indices` contain for a single query?
- What does FAISS return if you ask for more results than the index contains?

```python
# TODO 3 (korrigiert)

def retrieve_texts(query, k, index, chunks, embedder):
    # Fehler 1+2: Die Frage als Liste übergeben (Shape (1, d) statt (d,)) und gleich
    # vorbereiten wie die Chunks: normiert und als float32.
    query_vector = embedder.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    # Fehler 4: Nie mehr Treffer verlangen, als der Index Vektoren hat.
    k = min(k, index.ntotal)
    scores, indices = index.search(query_vector, k)

    results = []
    # Fehler 3: scores und indices sind Tabellen mit einer Zeile pro Frage -> [0].
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:           # FAISS füllt fehlende Treffer mit -1
            continue
        item = chunks[int(idx)]
        results.append(
            {
                "index": int(idx),
                "source": item["source"],
                "chunk_id": item["chunk_id"],
                "similarity": float(score),
                "chunk_text": item["chunk_text"],
            }
        )
    return results
```

**Die vier Fehler** (je mit der Prüffrage aus der Anleitung):

| Prüffrage | Fehler im Original | Korrektur | Ohne Korrektur |
|---|---|---|---|
| Welche Shape erwartet `index.search`? | `encode(query)` liefert einen Vektor `(384,)` | `encode([query])` → `(1, 384)` | Absturz (`AssertionError`/`ValueError`) |
| Gleich vorbereitet wie die Chunks? | ohne `normalize_embeddings=True` | normieren, `float32` | **stiller Fehler**: Skalarprodukt ≠ Cosine, Werte > 1 möglich |
| Was enthalten `scores`/`indices`? | Tabellen der Form `(1, k)`, die Schleife läuft über **Zeilen** | `zip(scores[0], indices[0])` | `chunks[idx]` mit einem Array → Absturz |
| Mehr Treffer als Vektoren? | FAISS füllt mit `-1` auf | `k = min(k, index.ntotal)` und/oder `if idx == -1: continue` | **stiller Fehler**: `chunks[-1]` ist der letzte Chunk, er erscheint mehrfach |

Dazu `int(idx)` und `float(score)`: FAISS liefert NumPy-Typen; als Python-Zahlen lassen
sie sich sauber ausgeben und speichern.

```python
test_query = "How did Iron Tide recover after bad starts?"

for item in retrieve_texts(test_query, 3, faiss_index, chunk_records, embedding_model):
    print(f"- {item['chunk_id']} | similarity={item['similarity']:.3f}")

requested = faiss_index.ntotal + 5
all_results = retrieve_texts(test_query, requested, faiss_index, chunk_records, embedding_model)
print("\nRequested:", requested, "| returned:", len(all_results), "| chunks in index:", faiss_index.ntotal)
print("Edge case handled:", len(all_results) == faiss_index.ntotal)
```

## Step 7 - Probe Where Retrieval Fails (`TODO 4`)

A retriever always returns k chunks, even when none of them answers the question. Write one query of each type:

- `direct`: uses words that appear in one report
- `paraphrase`: asks for something in a report but avoids its team names and key terms
- `german`: a question about the reports written in German
- `out_of_scope`: sounds like esports, but the reports do not answer it

```python
# TODO 4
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
        print(f"  {item['chunk_text'][:150]}...")
```

**So sind die Proben gebaut:**

- `direct`: Teamname und Fachwort («communication protocols») stehen wörtlich im Bericht.
- `paraphrase`: kein Teamname, kein Fachwort; nur die Bedeutung («talking over each other»
  statt «communication»).
- `german`: dieselbe Art Frage auf Deutsch. Zeigt, ob das Modell sprachübergreifend sucht.
- `out_of_scope`: klingt nach Esports (Teamname!), aber die Angabe steht in keinem Bericht.

**Observations (TODO 4):** For each probe, is the top chunk actually relevant? Compare the similarity scores of relevant and irrelevant results. Does a lower score reliably mean "not relevant"?

**Musterbeobachtung** (die Zahlen hängen vom Lauf ab, das Muster ist typisch):

- `direct` liefert den richtigen Bericht mit der **höchsten** Similarity.
- `paraphrase` und `german` finden oft den richtigen Bericht, aber mit tieferen Werten; das
  englische Modell scheitert bei `german` deutlich häufiger.
- `out_of_scope` liefert **trotzdem drei Treffer**, meist aus dem Bericht des genannten
  Teams, weil der Teamname ähnlich macht. Die Similarity ist nicht immer tiefer als bei
  einer echten, aber umschriebenen Frage.

**Folgerung:** Eine tiefere Similarity heisst **nicht zuverlässig** «nicht relevant».
Ähnlich ist nicht dasselbe wie relevant (**Similarity is not relevance**). Eine feste
Schwelle muss an Beispielfragen bestimmt werden (*Distance Thresholding*, W12 Teil 2), und
die Antwort braucht trotzdem den Grounding-Prompt mit Verweigerungssatz.

## Step 8 - Visualize Retrieval With UMAP (`TODO 5`)

UMAP projects the vectors to 2D so you can see where the query lands among the chunks. It is a rough diagnostic: nearby in the plot is not the same as relevant.

```python
reducer = umap.UMAP(
    n_neighbors=min(10, len(chunk_embeddings) - 1),
    metric="cosine",
    compatibility_layout=False,
)
projected_chunks = reducer.fit_transform(chunk_embeddings)
print("Projected chunks:", projected_chunks.shape)
```

```python
def plot_retrieval(query, top_k=3):
    results = retrieve_texts(query, top_k, faiss_index, chunk_records, embedding_model)
    query_vector = embedding_model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    projected_query = reducer.transform(query_vector)
    result_indices = [item["index"] for item in results]

    plt.figure(figsize=(9, 6))
    plt.scatter(projected_chunks[:, 0], projected_chunks[:, 1], s=24, color="lightgray", label="All chunks")
    plt.scatter(
        projected_chunks[result_indices, 0],
        projected_chunks[result_indices, 1],
        s=90,
        facecolors="none",
        edgecolors="tab:green",
        linewidths=2,
        label="Retrieved chunks",
    )
    plt.scatter(projected_query[:, 0], projected_query[:, 1], s=120, marker="X", color="tab:red", label="Query")
    for item in results:
        x, y = projected_chunks[item["index"]]
        plt.annotate(item["chunk_id"].replace("esports_overview_", "").replace(".pdf", ""), (x, y), fontsize=8)
    plt.title(query)
    plt.legend()
    plt.show()
```

```python
# TODO 5
plot_retrieval(probe_queries["direct"], TOP_K)
plot_retrieval(probe_queries["out_of_scope"], TOP_K)
```

**Interpretation (TODO 5, 2 sentences):** What does the plot show for the failed probe, and what does it not show?

**Musterinterpretation:** Bei der gescheiterten Probe landet die Frage (rotes X) mitten in
den Chunks des genannten Teams, weil Teamname und Esports-Vokabular den Vektor dorthin
ziehen; die grün markierten Treffer sind nahe, beantworten die Frage aber nicht. Der Plot
zeigt **nicht**, ob ein Chunk die Antwort enthält, und die Abstände in 2D sind verzerrt:
UMAP drückt 384 Dimensionen auf 2, nahe im Bild ist nicht dasselbe wie relevant.

## Step 9 - Answer With DeepInfra (`TODO 6`)

DeepInfra offers an OpenAI-compatible API, so we use the `OpenAI` client with DeepInfra's `base_url`.
Set `DEEPINFRA_API_KEY` (and optionally `DEEPINFRA_MODEL`) in your `.env` file.

```python
DEEPINFRA_MODEL = os.getenv("DEEPINFRA_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash")

deepinfra_client = OpenAI(
    api_key=os.getenv("DEEPINFRA_API_KEY"),
    base_url="https://api.deepinfra.com/v1/openai",
)
print("Model:", DEEPINFRA_MODEL)
```

### 6a - Fix the test call

This call contains bugs. Fix it so that it prints the model's answer. Check the parameter names and how the answer text is read from the response.

```python
# TODO 6a (korrigiert)
test_response = deepinfra_client.chat.completions.create(
    model=DEEPINFRA_MODEL,
    messages=[{"role": "user", "content": "Say hello in one short sentence."}],   # messages (Mehrzahl)
    max_tokens=200,                                                               # max_tokens (Mehrzahl)
)
print(test_response.choices[0].message.content)   # choices ist eine Liste -> [0]
```

**Drei Fehler:** `message=` → `messages=`, `max_token=` → `max_tokens=` (falsche
Parameternamen geben einen `TypeError`), und `choices` ist eine **Liste** von
Antwortvarianten, darum `choices[0].message.content`. DeepInfra ist **OpenAI-kompatibel**:
gleicher Client, nur andere `base_url` und anderer Key.

### 6b - Grounded answer with a system message

The system message sets the rules; the user message carries the retrieved context and the question.
A `messages` list with both roles looks like this:

```python
messages = [
    {"role": "system", "content": "the rules for the model"},
    {"role": "user", "content": "the context and the question"},
]
```

Complete `answer_question`: build the `messages` list, call the model and read the answer, as in `ask_deepinfra` from the LLM intro.

```python
SYSTEM_PROMPT = """You are a careful esports analyst.
Answer only from the context in the user message.
If the context is insufficient, say: "I don't know based on the provided context."
Keep the answer concise and name the team reports you used."""


def answer_question(question, k=3):
    retrieved = retrieve_texts(question, k, faiss_index, chunk_records, embedding_model)
    context = "\n\n".join(f"[{item['chunk_id']}]\n{item['chunk_text']}" for item in retrieved)

    # TODO 6b
    # 1) System-Nachricht mit den Regeln, User-Nachricht mit Kontext und Frage.
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    # 2) Modell mit der ganzen Liste aufrufen.
    response = deepinfra_client.chat.completions.create(
        model=DEEPINFRA_MODEL,
        messages=messages,
        max_tokens=400,
    )
    # 3) Antworttext lesen.
    answer = response.choices[0].message.content

    return answer, messages, retrieved
```

**Erklärung.** In W11 stand alles in **einem** Prompt (`PROMPT_TEMPLATE.format(...)`).
Hier wird getrennt:

| Rolle | Inhalt | Vergleich W11 |
|---|---|---|
| `system` | stabile Regeln: Rolle, Grounding, Verweigerungssatz | oberer Teil des Prompt-Templates; bei OpenAI `instructions=` |
| `user` | was sich pro Frage ändert: Kontext + Frage | `{context}` und `{question}` |
| `assistant` | frühere Antworten des Modells (erst in 6c) | – |

`messages` wird **zurückgegeben**, damit 6c das Gespräch fortsetzen kann; `retrieved`, damit
die Antwort **nachprüfbar** bleibt (Traceability).

```python
first_question = "How did Midnight Orbit integrate their new initiator Finch?"
answer, messages, used_chunks = answer_question(first_question)

print("Question:", first_question)
print("\nAnswer:\n", answer)
print("\nRetrieved chunks:")
for item in used_chunks:
    print(f"- {item['chunk_id']} | similarity={item['similarity']:.3f}")
```

### 6c - Continue the conversation

The API does not remember earlier calls. To ask a follow-up, send the whole conversation again:
append the assistant's answer and the new user question to the same `messages` list.
The follow-up reuses the context from the first turn; no new retrieval happens.

```python
follow_up_question = "What exactly did the team agree to do when he called utility?"

# TODO 6c
# 1) Bisherige Antwort als assistant-Nachricht anhängen.
messages.append({"role": "assistant", "content": answer})
# 2) Folgefrage als neue user-Nachricht anhängen.
messages.append({"role": "user", "content": follow_up_question})
# 3) Modell mit dem ganzen Verlauf aufrufen.
follow_up_response = deepinfra_client.chat.completions.create(
    model=DEEPINFRA_MODEL,
    messages=messages,
    max_tokens=400,
)
follow_up_answer = follow_up_response.choices[0].message.content

# 4) Auf 400 Zeichen kürzen, "..." nur wenn wirklich gekürzt wurde.
if len(follow_up_answer) > 400:
    final_answer = follow_up_answer[:400] + "..."
else:
    final_answer = follow_up_answer

print("Messages in the conversation:", len(messages))
print([message["role"] for message in messages])
print("\nFollow-up answer:\n", final_answer)
```

**Erklärung.** Die API ist **zustandslos** (*stateless*): Sie erinnert sich an nichts.
Ein Gespräch entsteht nur, weil wir bei jedem Aufruf den **ganzen Verlauf** mitschicken.
Erwartete Ausgabe: 4 Nachrichten, Rollen `['system', 'user', 'assistant', 'user']`.

- Die Folgefrage («when **he** called utility») ist nur mit dem Verlauf verständlich: «he»
  ist Finch aus der ersten Frage. Das ist dasselbe Problem wie die vage Frage in W11.
- **Kein neues Retrieval:** Die Folgefrage nutzt den Kontext aus der ersten
  User-Nachricht. Steht die Antwort dort nicht, muss das Modell verweigern.
- **Kosten:** Jeder weitere Turn schickt alle früheren Nachrichten erneut mit, die Zahl der
  Input-Tokens wächst also mit jeder Runde.
- Häufige Fehler: Antwort nicht angehängt (Modell kennt seine eigene Antwort nicht), Rolle
  `user` statt `assistant`, `messages = [...]` neu erstellt statt `append`.

## Final Reflection (max 8 lines)

1. What did the tokenizer comparison show, and how could it affect retrieval?
2. Which probe retrieved chunks that were similar but not relevant? How did you notice?
3. Why must the chunks be saved together with the FAISS index?
4. The embeddings ran locally, the LLM is hosted by DeepInfra. Name one advantage and one risk of each choice.

**Musterreflexion**

1. **Tokenizer:** Die Modelle sehen Tokens, nicht Wörter. Das englische Modell zerlegt
   deutsche Wörter in viele `##`-Stücke, das mehrsprachige hält sie eher ganz; schlecht
   zerlegte Wörter verlieren Bedeutung, deutsche Fragen werden schlechter gefunden. Dazu
   kommt das Token-Limit: Längere Chunks werden abgeschnitten.
2. **Ähnlich, aber nicht relevant:** typisch die `out_of_scope`-Probe: Treffer aus dem
   Bericht des genannten Teams mit ordentlicher Similarity, aber ohne Preisgeld. Bemerkt
   durch **Lesen der Treffertexte**, nicht durch die Zahl.
3. **Speichern:** FAISS speichert nur Vektoren und gibt nur **Positionen** zurück. Ohne die
   gespeicherten `chunk_records` in **derselben Reihenfolge** lässt sich ein Treffer nicht
   mehr seinem Text und seiner Quelle zuordnen. Kontrolle: `ntotal == len(chunk_records)`.
4. **Lokal vs. gehostet:** Lokale Embeddings: + Daten verlassen den Rechner nicht, keine
   Kosten pro Aufruf; − Rechenleistung, Download, Wartung. Gehostetes LLM (DeepInfra):
   + grosses Modell ohne eigene Hardware; − Daten gehen an einen Dritten (Datenschutz),
   Kosten pro Token, Abhängigkeit vom Anbieter (Verfügbarkeit, Modellversion).

---
# ZHAW · RAG-graphs-and-eval

## Knowledge Graph and Evaluation

The documents are official Swiss voting booklets (in German) about ten popular initiatives from 2016, 2024 and 2026.
You combine a small knowledge graph with vector search, evaluate the retrieval, test a query rewrite and let a decision model check answers.

The graph is built from a metadata table, not by a language model.

Use the `.venv` from the earlier exercises and install `requirements.txt`. Your `.env` needs `OPENAI_API_KEY` and `GOOGLE_API_KEY`.

Edit only cells marked `TODO`.

## Learning Goals

- Build a small knowledge graph from metadata and follow its edges
- Combine a graph filter with vector search
- Evaluate retrieval with hit@k and precision@k
- Compare a rewritten query with the original question
- Check answers with a decision model

```python
import json
import logging
import os
import random

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from PyPDF2 import PdfReader

# The booklets trigger harmless PyPDF2 warnings; hide them.
logging.getLogger("PyPDF2").setLevel(logging.ERROR)

load_dotenv()
```

```python
openai_api_key = os.getenv("OPENAI_API_KEY")
google_api_key = os.getenv("GOOGLE_API_KEY")
openai_model = os.getenv("OPENAI_MODEL", "gpt-6-luna")
embedding_model = "gemini-embedding-001"

openai_client = OpenAI(api_key=openai_api_key)
gemini_client = genai.Client(api_key=google_api_key)

print("OpenAI key configured:", bool(openai_api_key))
print("Google key configured:", bool(google_api_key))
```

`ask_openai` is the same function as in the LLM intro: it sends a prompt and returns the answer as text.

```python
def ask_openai(prompt):
    response = openai_client.responses.create(model=openai_model, input=prompt)
    return response.output_text
```

## Step 1 - The Initiatives

`initiatives.json` lists the ten initiatives with their vote date, topics, booklet and the PDF pages that belong to them.

```python
with open("data/initiatives.json", encoding="utf-8") as f:
    initiatives = json.load(f)

pd.DataFrame(initiatives)[["id", "title", "date", "topics"]]
```

## Step 2 - Read and Chunk the Pages

Each initiative only uses its own pages. Every chunk keeps the initiative ID, so we always know where it comes from.

```python
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

chunks = []
for initiative in initiatives:
    reader = PdfReader("data/" + initiative["booklet"])
    for page in initiative["pages"]:
        page_text = reader.pages[page - 1].extract_text() or ""
        for i, text in enumerate(splitter.split_text(page_text)):
            chunks.append(
                {
                    "chunk_id": f"{initiative['id']}-p{page}-{i}",
                    "initiative": initiative["id"],
                    "text": text,
                }
            )

print("Chunks:", len(chunks))
print(chunks[0])
```

## Step 3 - Build the Knowledge Graph

The graph has four kinds of nodes: initiatives, topics, vote dates and chunks.
The edges come straight from the metadata: an initiative *addresses* a topic, was *voted on* a date and *has* chunks.
Initiatives with the same topic or the same vote date share that node.

```python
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

print("Nodes:", graph.number_of_nodes())
print("Edges:", graph.number_of_edges())
```

The plot leaves out the chunk nodes so the structure stays readable.

```python
small_graph = graph.subgraph([node for node in graph.nodes if not node.startswith("chunk:")])
colors = {"initiative": "lightblue", "topic": "lightgreen", "date": "plum"}
node_colors = [colors[graph.nodes[node]["kind"]] for node in small_graph.nodes]
labels = {node: node.split(":")[1] for node in small_graph.nodes}

plt.figure(figsize=(12, 8))
nx.draw_networkx(
    small_graph,
    pos=nx.spring_layout(small_graph, seed=1),
    labels=labels,
    node_color=node_colors,
    node_size=1300,
    font_size=8,
)
plt.axis("off")
plt.show()
```

`graph.predecessors(node)` follows the edges backwards, for example from a date to the initiatives voted on that day.

```python
print("Voted on 2024-06-09:", list(graph.predecessors("date:2024-06-09")))
print("Topic steuern:", list(graph.predecessors("topic:steuern")))
```

## Step 4 - Vector Search With Google Embeddings

Exercise 2 used OpenAI embeddings and Exercise 3 Hugging Face models. Here we use a Google embedding model.
Documents and questions are embedded with different task types. The vectors are normalized, so the dot product is the cosine similarity.

```python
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
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


chunk_vectors = embed_texts([chunk["text"] for chunk in chunks], "RETRIEVAL_DOCUMENT")
print("Chunk vectors:", chunk_vectors.shape)
```

`vector_search` returns the k most similar chunks. With `allowed_chunk_ids` it only considers those chunks.

```python
def vector_search(question, allowed_chunk_ids=None, k=5):
    question_vector = embed_texts([question], "RETRIEVAL_QUERY")[0]
    scores = chunk_vectors @ question_vector

    hits = []
    for i in np.argsort(-scores):
        chunk = chunks[i]
        if allowed_chunk_ids is None or chunk["chunk_id"] in allowed_chunk_ids:
            hits.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "initiative": chunk["initiative"],
                    "score": round(float(scores[i]), 3),
                    "text": chunk["text"],
                }
            )
        if len(hits) == k:
            break
    return hits


def show_hits(hits):
    for hit in hits:
        print(hit["chunk_id"], "|", hit["initiative"], "| score", hit["score"])
```

```python
question = "Wie stimmten Nationalrat und Ständerat über die Initiativen zur Gesundheit ab?"

plain_hits = vector_search(question, k=6)
show_hits(plain_hits)
```

Look at the initiative IDs: are all of these hits about health? Compare with the table in Step 1.

**Lösung zur Frage.** Nein. Die reine Vektorsuche bevorzugt Chunks mit **Nationalrat,
Ständerat und Stimmenzahlen**, also die Abstimmungsseiten der Initiativen von **2016**
(`H2016`, `D2016`, `S2016`). Keine davon betrifft die Gesundheit. Die Frage ist ähnlich zum
**Wortlaut** dieser Chunks, nicht zum gefragten **Thema** (*similarity is not relevance*).

## Step 5 - Follow the Graph (`TODO 1`)

`graph_candidates` starts at a topic node, walks back to the initiatives with that topic, keeps those voted on in the date range, and collects their chunks.
Topic and date are matched exactly; nothing is embedded in this step.

```python
def graph_candidates(topic, date_from="1900-01-01", date_to="2100-12-31"):
    chunk_ids = []
    for initiative_node in graph.predecessors("topic:" + topic):
        vote_date = graph.nodes[initiative_node]["date"]
        # Dates written as YYYY-MM-DD can be compared as text.
        if date_from <= vote_date <= date_to:
            for node in graph.successors(initiative_node):
                if node.startswith("chunk:"):
                    chunk_ids.append(node.replace("chunk:", ""))
    return chunk_ids
```

**TODO 1a:** Select the chunks of all initiatives on the topic `gesundheit`. Then search only within them, with the same question as above.
Which initiatives appear now?

```python
# TODO 1a
# 1) Chunk-IDs aller Initiativen zum Thema "gesundheit" (exakter Graph-Filter).
allowed_ids = graph_candidates("gesundheit")
# 2) Dieselbe Frage, aber nur innerhalb dieser Chunks suchen.
graph_hits = vector_search(question, allowed_chunk_ids=allowed_ids, k=6)

print("Allowed chunks:", len(allowed_ids))
show_hits(graph_hits)
```

**Erklärung.** `graph_candidates("gesundheit")` folgt den Kanten rückwärts vom Themenknoten
zu den Initiativen (`P2024`, `K2024`, `U2024`, `F2026`) und von dort vorwärts zu ihren
Chunks. Das ist ein **exakter Filter auf Metadaten**, kein Embedding. Danach sucht die
Vektorsuche nur noch **innerhalb** dieser Chunks. Erwartet: nur noch Gesundheits-Initiativen,
oben die kurzen Chunks mit «Abstimmung im Nationalrat … Abstimmung im Ständerat».

Reihenfolge merken: **zuerst Graph (welche Dokumente kommen in Frage?), dann Vektor (welche
Passage passt am besten?)**.

**TODO 1b:** Same topic, different years: the initiatives of 2016 and 2026 are both about taxes for married couples.
The next question is only about 2016. Select the topic `steuern` and the dates of 2016, then search within these chunks.

```python
question_2016 = "Was sagte der Bundesrat 2016 zur Besteuerung von Ehepaaren?"

plain_hits_2016 = vector_search(question_2016, k=6)
print("Plain search:")
show_hits(plain_hits_2016)

# TODO 1b
# Thema "steuern" UND Abstimmung im Jahr 2016 (Datum als Text JJJJ-MM-TT vergleichbar).
allowed_ids_2016 = graph_candidates("steuern", "2016-01-01", "2016-12-31")
graph_hits_2016 = vector_search(question_2016, allowed_chunk_ids=allowed_ids_2016, k=6)

print()
print("Graph search:")
show_hits(graph_hits_2016)
```

**Erklärung.** Das Thema `steuern` haben zwei Initiativen: `H2016` («Heiratsstrafe», 2016)
und `C2026` (faire Bundessteuern für Ehepaare, 2026). Inhaltlich sind sie fast gleich,
darum liefert die reine Vektorsuche Chunks **beider** Jahre. Embeddings kennen keine Zeit:
«2016» in der Frage ist nur ein Token unter vielen. Der Datumsfilter im Graphen lässt nur
`H2016` übrig.

Dass der Vergleich `date_from <= vote_date <= date_to` mit **Text** funktioniert, liegt am
Format `JJJJ-MM-TT`: Text wird Zeichen für Zeichen verglichen, und bei diesem Format ist die
alphabetische Reihenfolge gleich der zeitlichen. Bei `28.02.2016` ginge das **nicht**.

`answer_question` writes an answer from the hits. The rules go into `instructions` (like a system message), the sources into `input`.
Each source also gets the title and vote date of its initiative. These come from the metadata, the same data the graph is built from, not from an LLM.
If there are no hits, it answers without calling the model.

```python
# Title and vote date of each initiative, from initiatives.json
titles = {}
dates = {}
for initiative in initiatives:
    titles[initiative["id"]] = initiative["title"]
    dates[initiative["id"]] = initiative["date"]


def answer_question(question, hits):
    if not hits:
        return "No evidence found, so the question cannot be answered."
    context = "\n\n".join(
        f"[{hit['chunk_id']}] {titles[hit['initiative']]} | Abstimmung {dates[hit['initiative']]}\n{hit['text']}"
        for hit in hits
    )
    response = openai_client.responses.create(
        model=openai_model,
        instructions=(
            "Beantworte die Frage kurz auf Deutsch, nur mit den gelieferten Quellen. "
            "Nenne die Chunk-IDs in eckigen Klammern. Halte die Initiativen anhand von Titel und Abstimmungsdatum auseinander. "
            "Wenn die Quellen nicht reichen, sag das."
        ),
        input=f"Frage: {question}\n\nQuellen:\n{context}",
    )
    return response.output_text
```

```python
print("Answer from the plain search:\n")
print(answer_question(question_2016, plain_hits_2016))
print("\n" + "=" * 80 + "\n")
print("Answer from the graph search:\n")
print(answer_question(question_2016, graph_hits_2016))
```

**Your observation (TODO 1):** What changed in the hits when the graph selected the chunks? Does the answer from the plain search mix up 2016 and 2026?

**Musterbeobachtung.** Mit dem Graphen stammen alle Treffer aus den gewünschten
Initiativen: bei 1a nur Gesundheit, bei 1b nur `H2016`. Ohne Graph mischt die Antwort die
Jahre: Sie zitiert womöglich Aussagen aus dem Büchlein **2026** (z.B. dass die
Individualbesteuerung am 8. März 2026 angenommen wurde) als Haltung des Bundesrats
**2016**. Beide Aussagen sind für sich richtig, nur für verschiedene Zeitpunkte (Folie
«Knowledge graphs: tracking positions over time»: *Same topic. Different dates.*).
Titel und Datum je Quelle im Kontext helfen dem Modell zusätzlich, die Initiativen
auseinanderzuhalten.

## Step 6 - Generate Evaluation Questions (`TODO 2`)

To evaluate retrieval, we need questions where we know the answer location.
We pick random chunks and let OpenAI write one question per chunk. The chunk a question was made from is the expected hit.

```python
# TODO 2
QUESTION_PROMPT = """Schreibe genau EINE kurze Frage auf Deutsch, die der folgende Text beantwortet.
Die Person, die die Frage liest, sieht den Text nicht. Nenne darum in der Frage den Namen
oder das Thema der Initiative (und das Jahr, wenn es im Text steht).
Gib nur die Frage zurück, ohne Einleitung, ohne Antwort und ohne Anführungszeichen.

Text:
{text}
"""

random.seed(7)
sample_chunks = random.sample(chunks, 8)

eval_rows = []
for chunk in sample_chunks:
    generated_question = ask_openai(QUESTION_PROMPT.format(text=chunk["text"]))
    eval_rows.append(
        {"question": generated_question, "chunk_id": chunk["chunk_id"], "initiative": chunk["initiative"]}
    )

pd.DataFrame(eval_rows)
```

**Erklärung.** Für die Bewertung des Retrievals braucht es Fragen, bei denen man weiss, wo
die Antwort steht (**Referenzdatensatz**). Hier entsteht er automatisch: Die Frage wird aus
einem Chunk erzeugt, also ist **dieser Chunk der erwartete Treffer** (Gold-Chunk).

- **«EINE»** und **«nur die Frage»**: Sonst schreibt das Modell eine Liste oder eine
  Einleitung, und die Suche bekommt Ballast.
- **Initiative nennen:** Fragen wie «Was kritisiert das Parlament?» passen auf fast jedes
  Büchlein und sind ohne den Text nicht beantwortbar.
- `random.seed(7)` macht die Stichprobe **reproduzierbar**: dieselben acht Chunks bei jedem
  Lauf.
- `{text}` muss bleiben, `.format(text=...)` füllt es.

## Step 7 - hit@k and precision@k (`TODO 3`)

For every question we take the top k chunks of the plain vector search.

- **hit@k**: is the chunk the question was made from among the k results? (`True` or `False`)
- **precision@k**: which share of the k results comes from the expected initiative?

Example: k = 5 and 3 results belong to the expected initiative, so precision@5 = 3 / 5 = 0.6.

```python
K = 5

results = []
for row in eval_rows:
    hits = vector_search(row["question"], k=K)
    retrieved_chunk_ids = [hit["chunk_id"] for hit in hits]
    retrieved_initiatives = [hit["initiative"] for hit in hits]

    # TODO 3
    # hit@k: Ist der Gold-Chunk unter den k Treffern?
    hit = row["chunk_id"] in retrieved_chunk_ids
    # precision@k: Anteil der k Treffer aus der erwarteten Initiative.
    precision = retrieved_initiatives.count(row["initiative"]) / K

    results.append({"question": row["question"], "hit": hit, "precision": precision})

results_table = pd.DataFrame(results)
print("hit@5:", results_table["hit"].mean())
print("precision@5:", results_table["precision"].mean())
results_table
```

**Erklärung.**

| Mass | Frage | Rechnung | Wertebereich |
|---|---|---|---|
| **hit@k** | Ist der **eine** erwartete Chunk unter den Top k? | `gold in liste` | `True`/`False` je Frage, Mittelwert = Anteil Fragen mit Treffer |
| **precision@k** | Wie **sauber** ist die Trefferliste? | relevante Treffer ÷ **k** | 0 bis 1 |
| **recall@k** (Folien) | Wie viel der **bekannten** Belege wurde gefunden? | relevante Treffer ÷ **alle relevanten** | 0 bis 1 |

- `results_table["hit"].mean()` funktioniert, weil `True` als 1 und `False` als 0 zählt.
- «Relevant» heisst hier: **aus der erwarteten Initiative**. Das ist eine grobe Annahme: Ein
  Chunk derselben Initiative muss die Frage nicht beantworten.
- Typischer Fehler: durch `len(hits)` statt `K` teilen (gleich, solange immer k Treffer
  kommen) oder durch die Anzahl relevanter Chunks (das wäre Recall).

## Step 8 - Query Rewrite (`TODO 4`)

A rewrite turns a question into a better search query, for example by adding the name of the initiative or key terms.
Write the rewrite prompt, then run the same evaluation with the rewritten questions.

```python
# TODO 4a
REWRITE_PROMPT = """Formuliere die folgende Frage in eine kurze deutsche Suchanfrage für ein
Archiv mit Abstimmungsbüchlein um. Nenne den Titel oder das Thema der Initiative, das
Abstimmungsjahr, wenn es bekannt ist, und die wichtigsten Fachbegriffe.
Gib nur die Suchanfrage zurück, ohne Erklärung.

Frage: {question}
"""

print("Original:", eval_rows[0]["question"])
print("Rewrite: ", ask_openai(REWRITE_PROMPT.format(question=eval_rows[0]["question"])))
```

**Erklärung.** **Query Rewriting** (Folie «Query Augmentation / Rewrite»): Ein LLM
formuliert die Frage so um, wie sie in den Dokumenten stehen würde, mit Fachbegriffen und
Namen. «Nur die Suchanfrage» ist wichtig, sonst wird die Erklärung des Modells mit
eingebettet. Im Unterschied zu W11 (`rewrite_query_if_vague` mit fester Liste) entscheidet
hier ein Modell, und **jede** Frage wird umgeschrieben.

```python
# TODO 4b
rewrite_results = []
for row in eval_rows:
    rewritten = ask_openai(REWRITE_PROMPT.format(question=row["question"]))
    hits = vector_search(rewritten, k=K)
    retrieved_chunk_ids = [hit["chunk_id"] for hit in hits]
    retrieved_initiatives = [hit["initiative"] for hit in hits]

    hit = row["chunk_id"] in retrieved_chunk_ids
    precision = retrieved_initiatives.count(row["initiative"]) / K

    rewrite_results.append({"rewritten": rewritten, "hit": hit, "precision": precision})

rewrite_table = pd.DataFrame(rewrite_results)
print("Original: hit@5 =", results_table["hit"].mean(), "| precision@5 =", results_table["precision"].mean())
print("Rewrite:  hit@5 =", rewrite_table["hit"].mean(), "| precision@5 =", rewrite_table["precision"].mean())
rewrite_table
```

**Erklärung.** Gleiche Schleife, gleiche Masse, gleicher Gold-Chunk; nur die **Suchanfrage**
ist anders. So ist der Vergleich fair: Es ändert sich genau eine Stelle.

**Your observation (TODO 4):** Did the rewrite help? Look at the questions where `hit` changed.

**Musterbeobachtung.** Der Rewrite hilft meist bei **precision@5** (mehr Treffer aus der
richtigen Initiative, weil Titel und Fachbegriffe in der Anfrage stehen), aber nicht
zwingend bei **hit@5**: Der Gold-Chunk ist **ein bestimmter** Abschnitt, und die
umgeschriebene Anfrage kann zu einem anderen Abschnitt derselben Initiative führen. Bei
acht Fragen ändert eine einzige Frage den Mittelwert um 0.125; Unterschiede sind darum mit
Vorsicht zu deuten. Ein Rewrite kann auch schaden, wenn das Modell Begriffe ergänzt, die
nicht in der Frage stehen (falsches Jahr, falsche Initiative).

## Step 9 - Check Answers With a Decision Model (`TODO 5`)

In the LLM intro you used the Decisions API with yes/no questions (`predicate`).
Here we use a `choice` question: the model picks one of three labels and gives a probability for each.
We check three short answers about the «Heiratsstrafe» initiative against the same source chunk.

```python
context = [chunk["text"] for chunk in chunks if chunk["chunk_id"] == "H2016-p4-0"][0]
print(context)

answers_to_check = [
    "Der Nationalrat lehnte die Initiative mit 107 zu 85 Stimmen ab.",
    "Bundesrat und Parlament empfahlen, die Initiative anzunehmen.",
    "Das Volk lehnte die Initiative am 28. Februar 2016 knapp ab.",
]
```

```python
# TODO 5a
# 1. NR lehnte mit 107 zu 85 ab: steht genau so im Kontext.
# 2. Kontext: "Bundesrat und Parlament empfehlen, die Initiative abzulehnen." -> Gegenteil.
# 3. Volksabstimmung und Datum stehen nicht im Kontext.
my_labels = ["SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"]
```

**Erklärung.** Entscheidend ist **nur der Kontext**, nicht das eigene Wissen. Antwort 3 ist
historisch richtig (das Volk lehnte am 28.02.2016 knapp ab), aber der Chunk `H2016-p4-0`
sagt nichts darüber. Darum **INSUFFICIENT_EVIDENCE**, nicht SUPPORTED: Geprüft wird, ob die
Quelle die Aussage **stützt**, nicht, ob sie stimmt.

| Label | Bedeutung | Folien-Verdict |
|---|---|---|
| SUPPORTED | Der Kontext sagt das. | Supported |
| CONTRADICTED | Der Kontext sagt etwas anderes. | Contradicted |
| INSUFFICIENT_EVIDENCE | Der Kontext sagt nicht, ob es stimmt. | Unsupported / Unknowable |

The `choice` question is given. Each choice has a `value` and a short `description`.

```python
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
```

**TODO 5b:** Complete `ask_openai_decisions` as in the LLM intro: send `text` and `grounding_question` with `requests.post` to `https://api.openai.com/v1/decisions` (model `gpt-6-luna`) and return the first answer.
The answer contains `choice`, `confidence` and `probabilities`. If its type is `refusal`, the model gave no choice.

```python
# TODO 5b
def ask_openai_decisions(text):
    response = requests.post(
        "https://api.openai.com/v1/decisions",
        headers={"Authorization": f"Bearer {openai_api_key}"},
        timeout=60,
        json={
            "model": "gpt-6-luna",
            "input": text,
            "questions": [grounding_question],   # Liste, auch bei nur einer Frage
        },
    )
    response.raise_for_status()
    return response.json()["answers"][0]      # nur eine Frage -> erste Antwort


for answer, my_label in zip(answers_to_check, my_labels):
    result = ask_openai_decisions(f"Context:\n{context}\n\nAnswer:\n{answer}")
    print(answer)
    if result.get("type") == "refusal":
        print("  my label:", my_label, "| model: refusal (keine Wahl)")
        continue
    print("  my label:", my_label, "| model:", result["choice"], "| confidence:", round(result["confidence"], 2))
    print("  probabilities:", result["probabilities"])
```

**Erklärung.** Gleiches Muster wie `ask_openai_decisions` im LLM-Intro, mit zwei
Unterschieden: Die Fragen-Liste enthält **eine** `choice`-Frage statt zwei `predicate`-Fragen,
und darum wird nur die **erste** Antwort zurückgegeben.

| | `predicate` (W11) | `choice` (W12) |
|---|---|---|
| Frage | Ja/Nein | eine von mehreren festen Antworten |
| Rückgabe | `probability` (für «Ja») | `choice`, `confidence`, `probabilities` je Antwort |
| Beispiel | «Nennt der Text den Ja-Anteil?» | SUPPORTED / CONTRADICTED / INSUFFICIENT_EVIDENCE |

Die `probabilities` summieren sich zu 1, `confidence` ist die Wahrscheinlichkeit der
gewählten Antwort. Beim Typ `refusal` gibt es **keine** Wahl; der Code fängt das ab.

**Vergleich mit den eigenen Labels** (Folie «Decision Models for RAG Evaluation»): Das
Modell liefert ein **strukturiertes Urteil, keine Wahrheit**. Bei Abweichungen den
Quelltext lesen und entscheiden, wer recht hat.

## Final Reflection (max 8 lines)

1. When does the graph help, and when would plain vector search be enough?
2. Which generated questions failed? Did the rewrite help?
3. What is one limitation of questions generated from single chunks?
4. Decision model or a text answer from an LLM for checking answers: name one advantage and one limitation of the decision model.

**Musterreflexion**

1. **Graph:** hilft, wenn die Frage harte Bedingungen enthält, die in Metadaten stehen:
   Thema, Datum, Initiative, mehrere Schritte («Initiativen vom selben Abstimmungstag»).
   Reine Vektorsuche genügt, wenn die Frage ein eindeutiges Thema hat und die Wortwahl
   variiert.
2. **Gescheiterte Fragen:** typisch allgemeine Fragen ohne Initiative («Was kritisiert das
   Parlament?») oder Fragen zu Abschnitten, die in mehreren Büchlein fast gleich stehen. Der
   Rewrite hilft vor allem der precision@5; hit@5 kann gleich bleiben oder sinken.
3. **Grenze generierter Fragen:** Jede Frage hat genau **einen** Gold-Chunk, obwohl die
   Antwort oft auch in anderen Chunks steht (Overlap, Zusammenfassung «In Kürze»). Ein
   anderer, richtiger Treffer zählt dann als Fehler. Zudem übernimmt das Modell die Wörter
   des Chunks; solche Fragen sind leichter als echte Fragen von Nutzerinnen.
4. **Decision Model:** + feste Antwortmenge mit Wahrscheinlichkeiten, maschinell
   auswertbar, Schwellen möglich (z.B. Konfidenz < 0.8 → Person prüft). − kein Beweis, kann
   sich irren und braucht einen Abgleich mit menschlichen Labels; beurteilt nur, was im
   gegebenen Kontext steht.
