"""Inhalt der AP02-Probeprüfung «Esports» (aus der ZHAW-Übung RAG-with-vector)."""

SETUP = '''
# Benötigte Bibliotheken importieren.
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Datenordner bestimmen.
DATA = Path.cwd() / "data"
if not (DATA / "chunks.csv").exists():
    DATA = Path.cwd() / "Probepruefungen" / "AP02_P1_Esports" / "data"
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
'''.strip()

HILFE = '''
_E = df_emb_chunks[DIMS].to_numpy()
_Q = df_emb_queries[DIMS].to_numpy()
_S = _Q @ _E.T
_max = {q: round(float(_S[i].max()), 4) for i, q in enumerate(df_emb_queries["query_id"])}
R = df_retrieval.set_index(["query_id", "rank"])
_g = df_queries.set_index("query_id")["gold_chunk_id"]
_r1 = R.loc[("Q1", 1)]
_r2 = R.loc[("Q1", 2)]
MIN_ANS = min(_max[q] for q in df_queries.loc[df_queries["typ"] == "answerable", "query_id"])
MAX_GAP = _max["Q6"]
'''


class Inhalt:
    def __init__(self):
        self.liste = []

    def md(self, t):
        self.liste.append({"art": "md", "md": t.strip()})

    def setup(self):
        self.liste.append({"art": "setup"})

    def aufgabe(self, id, md, ex=None, sol=None, ans=None, faulty=None, exp=True):
        e = {"art": "aufgabe", "id": id, "md": md.strip(), "exp": exp}
        for k, v in (("ex", ex), ("sol", sol), ("faulty", faulty)):
            if v is not None:
                e[k] = v
        if ans is not None:
            e["ans"] = ans.strip()
        self.liste.append(e)


I = Inhalt()

I.md("""
# Arbeitspaket (AP) 2: Retrieval Augmented Generation — Probeprüfung «Esports»{{ZUSATZ}}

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
""")

I.md("""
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
""")
I.md("## Setup (vorgegeben, nicht bewertet)")
I.setup()
I.md("""
---
**Ab hier beginnt die bewertete Prüfung — 40 Punkte.** Alle Aufgaben und Teilaufgaben sind unabhängig voneinander
lösbar. Verändere die geladenen DataFrames nicht; arbeite mit Kopien (`.copy()`). In Teil B schreibst du die
korrigierte Fassung in die Codezelle, in Teil C ergänzt du die Stellen mit `# TODO`.

---
## Teil A – Konzeptfragen (12 Punkte)
""")

I.aufgabe("A1", """
### A1 (4 Punkte)

Auf die Frage `Q6` «How much prize money did Iron Tide win in 2026?» antwortet Variante `A_no_grounding`:

> Iron Tide won about 250'000 US dollars in prize money in 2026.

In keinem der fünf Berichte steht ein Preisgeld. Die Antwort klingt trotzdem präzise und sicher.

a) Erkläre, warum das Modell eine Zahl nennt, statt zu sagen, dass es die Angabe nicht kennt. Nenne zwei Gründe.
(2 Punkte)

b) Nenne zwei Massnahmen, mit denen das System bei dieser Frage richtig reagiert, und sage je, an welcher Stelle sie
greifen. (2 Punkte)
""", ans="""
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
""")

I.aufgabe("A2", """
### A2 (4 Punkte)

Für `Q1` «How did Phantom Signal improve after early losses?» liefert die Suche:

| Rang | chunk_id | source | similarity |
|---|---|---|---|
| 1 | `{{=_r1["chunk_id"]}}` | `{{=_r1["source"]}}` | {{=_r1["similarity"]}} |
| 2 | `{{=_r2["chunk_id"]}}` | `{{=_r2["source"]}}` | {{=_r2["similarity"]}} |

Der Gold-Chunk ist `{{=_g["Q1"]}}`, also der Treffer auf Rang 2.

a) Wie kommt es, dass ein Chunk aus dem Bericht eines **anderen Teams** auf Rang 1 landet? Hat die Suche versagt?
(2 Punkte)

b) Nenne zwei Massnahmen, die verhindern, dass daraus eine falsche Antwort wird. (2 Punkte)
""", ans="""
a) Ein Embedding stellt **Bedeutung** dar, nicht Identität. Alle fünf Berichte behandeln dieselben Themen
(Kommunikation, Niederlagen, Prozessumbau) in derselben Sprache, darum sind ihre Chunks einander sehr ähnlich. Der
Teamname ist nur ein kleiner Teil des Vektors und kommt in vielen Chunks gar nicht vor. Der Abstand zwischen Rang 1
und Rang 2 beträgt hier nur
{{=round(float(_r1["similarity"]) - float(_r2["similarity"]), 4)}}.

Die Suche hat nicht versagt: Der richtige Chunk **ist** unter den Treffern (Rang 2), bei `top_k = 3` also im
Prompt. Sie ordnet nur nach Ähnlichkeit, und das ist nicht dasselbe wie «beantwortet die Frage».

b) Zwei Massnahmen (zwei genügen): die `source` bzw. `chunk_id` je Chunk in den Kontext schreiben und im Prompt
verlangen, die Quelle zur Aussage zu nennen; die Treffer vor dem Prompt nach Dateiname filtern, wenn die Frage ein
Team nennt (Metadatenfilter); `top_k` erhöhen, damit der richtige Chunk sicher dabei ist; ein wörtliches
Belegzitat verlangen und prüfen, aus welchem Chunk es stammt.
""")

I.aufgabe("A3", """
### A3 (4 Punkte)

Ein Kollege schlägt vor: *«Wir verweigern einfach immer dann, wenn die höchste Ähnlichkeit unter einer Schwelle
liegt. Das spart uns den ganzen Prompt-Aufwand.»* In den Daten sieht es so aus:

| Frage | typ | höchste similarity |
|---|---|---|
| `Q1` | answerable | {{=_max["Q1"]}} |
| `Q6` | gap (Preisgeld steht nirgends) | {{=_max["Q6"]}} |
| `Q7` | vague («Tell me more.») | {{=_max["Q7"]}} |
| `Q8` | out_of_scope (WLAN-Router) | {{=_max["Q8"]}} |

a) Funktioniert der Vorschlag mit diesen Daten? Begründe mit den Zahlen. (2 Punkte)

b) Was folgt daraus für den Aufbau des Systems? (2 Punkte)
""", ans="""
a) Nein. Die Lücken-Frage `Q6` hat mit {{=_max["Q6"]}} eine **höhere** Ähnlichkeit als die beantwortbare Frage `Q1`
mit {{=_max["Q1"]}}. Jede Schwelle, die `Q6` abweist, weist auch `Q1` ab; jede Schwelle, die `Q1` durchlässt, lässt
auch `Q6` durch. Der Grund: `Q6` fragt nach einem Team, über das es Berichte gibt («Iron Tide»), nur steht die
**gesuchte Angabe** nicht darin. Die Ähnlichkeit misst das Thema, nicht das Vorhandensein der Antwort.

b) Die Verweigerung muss im **Prompt** stehen (nur den Kontext verwenden, sonst wörtlich der vorgegebene Satz) und
nach der Antwort **geprüft** werden (Belegzitat mit `in` prüfen, Zahlen der Antwort gegen den Kontext prüfen). Eine
Schwelle ist höchstens eine zusätzliche Absicherung für offensichtlich themenfremde Fragen wie `Q8`
({{=_max["Q8"]}}); sie ersetzt das Grounding nicht und muss an eigenen Fragen bestimmt werden.
""")

I.md("---\n## Teil B – Fehleranalyse (16 Punkte)")

I.aufgabe("B1", """
### B1 (8 Punkte)

Die Suche soll ausgewertet werden. Jeder der beiden Codeausschnitte enthält **genau einen Fehler**. Schreibe die
korrigierte Fassung in die Codezelle und begründe in einem Satz.

**a) Chunks je Bericht (3 Punkte):** Der Code soll ausgeben, wie viele Chunks aus jedem der fünf Berichte stammen.

{{A}}

**b) Die drei ähnlichsten Chunks (3 Punkte):** Der Code soll die drei **ähnlichsten** Chunks zur Frage `Q3` ausgeben.

{{B}}

**c) (2 Punkte)** Woran hättest du in b) auch ohne Blick auf den Code gemerkt, dass das Ergebnis nicht stimmt?
""", faulty={"A": '''
# B1 a) Chunks je Bericht zählen.
from collections import Counter

anzahl_B1 = Counter(zeile["chunk_id"] for _, zeile in df_chunks.iterrows())

print("Berichte:", df_chunks["source"].nunique())
print("Chunks total:", len(df_chunks))
for name, n in sorted(anzahl_B1.items())[:5]:
    print(f"  {name}: {n}")
''', "B": '''
# B1 b) Ähnlichkeit zu allen Chunks berechnen.
E_B1 = df_emb_chunks[DIMS].to_numpy()
q3_B1 = df_emb_queries.loc[df_emb_queries["query_id"] == "Q3", DIMS].to_numpy()[0]
sim_B1 = E_B1 @ q3_B1

# Die drei ähnlichsten auswählen.
beste_B1 = np.argsort(sim_B1)[:3]

for i in beste_B1:
    print(df_emb_chunks.loc[i, "chunk_id"], round(float(sim_B1[i]), 4))
'''}, ex=['''
# B1 a) Chunks je Bericht zählen.
''', '''
# B1 b) Ähnlichkeit zu allen Chunks berechnen.

# Die drei ähnlichsten auswählen.
'''], sol=['''
# B1 a) Chunks je Bericht zählen: nach source gruppieren, nicht nach chunk_id.
anzahl_B1 = df_chunks["source"].value_counts().sort_index()

print("Berichte:", df_chunks["source"].nunique())
print("Chunks total:", len(df_chunks))
print(anzahl_B1.to_string())
''', '''
# B1 b) Ähnlichkeit zu allen Chunks berechnen.
E_B1 = df_emb_chunks[DIMS].to_numpy()
q3_B1 = df_emb_queries.loc[df_emb_queries["query_id"] == "Q3", DIMS].to_numpy()[0]
sim_B1 = E_B1 @ q3_B1

# Die drei ähnlichsten auswählen: Minus sortiert absteigend.
beste_B1 = np.argsort(-sim_B1)[:3]

for i in beste_B1:
    print(df_emb_chunks.loc[i, "chunk_id"], round(float(sim_B1[i]), 4))
'''], ans="""
**a)** Gezählt wird nach `chunk_id` statt nach `source`. Weil jede `chunk_id` nur einmal vorkommt, steht überall die
Zahl 1, und die Ausgabe zeigt Chunk-Namen statt Berichte. Richtig ist `df_chunks["source"].value_counts()` (oder
`Counter(df_chunks["source"])`). Erwartet werden fünf Zeilen mit je 7 bis 8 Chunks.

**b)** `np.argsort()` sortiert **aufsteigend**, also liefert `[:3]` die drei **unähnlichsten** Chunks. Mit `-sim_B1`
(oder `[::-1]`) wird absteigend sortiert.

**c)** Zwei Hinweise: Die Werte sind negativ bzw. nahe 0, während ein guter Treffer deutlich über 0 liegt. Und die
ausgegebenen Chunks stammen aus Berichten anderer Teams und haben nichts mit Iron Tide zu tun. Ein Blick auf den
Text eines Treffers hätte das sofort gezeigt.
""")

I.aufgabe("B2", """
### B2 (8 Punkte)

Der Prompt soll die Antwort an die abgerufenen Passagen binden. Jeder der beiden Codeausschnitte enthält **genau
einen fachlichen Fehler**. Schreibe die korrigierte Fassung in die Codezelle und begründe in einem Satz.

**a) Anweisung (3 Punkte)**

{{A}}

**b) Kontext (3 Punkte):** Der Kontext soll aus den **ersten drei** Treffern der Frage `Q2` entstehen.

{{B}}

**c) (2 Punkte)** Welche der beiden Fehler fällt in der Ausgabe des Systems eher auf, und warum?
""", faulty={"A": '''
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
''', "B": '''
# B2 b) Kontext für die Frage Q2 zusammensetzen.
kontext_B2 = "\\n\\n".join(df_chunks["chunk_text"])

print("Chunks im Kontext:", len(df_chunks))
print("Zeichen im Kontext:", len(kontext_B2))
'''}, ex=['''
# B2 a) Anweisung für den Turniervorbereitungs-Assistenten.
''', '''
# B2 b) Kontext für die Frage Q2 zusammensetzen.
'''], sol=['''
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
''', '''
# B2 b) Kontext für die Frage Q2 zusammensetzen: nur die ersten drei Treffer.
treffer_B2 = (df_retrieval[(df_retrieval["query_id"] == "Q2") & (df_retrieval["rank"] <= 3)]
              .merge(df_chunks, on="chunk_id"))
kontext_B2 = "\\n\\n".join(treffer_B2["chunk_text"])

print("Chunks im Kontext:", len(treffer_B2))
print("Zeichen im Kontext:", len(kontext_B2))
'''], ans="""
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
""")

I.md("---\n## Teil C – Python-Code ergänzen (12 Punkte)")

I.aufgabe("C1", """
### C1 (4 Punkte)

**a) Code ergänzen (3 Punkte):** Ergänze `retrieve(query_id, top_k=3)`. Die Funktion gibt einen DataFrame mit
`rank`, `chunk_id`, `source` und `similarity` der `top_k` ähnlichsten Chunks zurück, absteigend sortiert.

**b) Einordnen (1 Punkt):** Vergleiche deine Ausgabe für `Q5` mit `retrieval.csv`. Was sagt der `source` der ersten
drei Treffer über die Qualität der Suche bei dieser Frage?
""", ex='''
# Vorgegeben: Matrix und Zuordnung der Zeilen zu chunk_id.
E_C1 = df_emb_chunks[DIMS].to_numpy()
CHUNK_IDS = df_emb_chunks["chunk_id"].tolist()


def retrieve(query_id, top_k=3):
    # Vektor der Frage holen.
    q = df_emb_queries.loc[df_emb_queries["query_id"] == query_id, DIMS].to_numpy()[0]

    # Ähnlichkeit zu allen Chunks berechnen.
    sim = ...  # TODO

    # Tabelle bauen, absteigend sortieren, die besten top_k behalten, Rang vergeben.
    treffer = pd.DataFrame({"chunk_id": CHUNK_IDS, "similarity": sim.round(4)})
    treffer = ...  # TODO
    treffer.insert(0, "rank", range(1, len(treffer) + 1))
    return treffer.merge(df_chunks[["chunk_id", "source"]], on="chunk_id")


print(retrieve("Q5").to_string(index=False))

# Vorgegeben: Kontrolle gegen die mitgelieferte Datei.
erwartet = df_retrieval[df_retrieval["query_id"] == "Q5"].head(3)["chunk_id"].tolist()
print("\\nStimmt mit retrieval.csv überein:", retrieve("Q5")["chunk_id"].tolist() == erwartet)
''', sol='''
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
print("\\nStimmt mit retrieval.csv überein:", retrieve("Q5")["chunk_id"].tolist() == erwartet)
''', ans="""
a) `sim = E_C1 @ q` und `treffer.sort_values("similarity", ascending=False).head(top_k).reset_index(drop=True)`.
`reset_index(drop=True)` ist nötig, damit `insert(0, "rank", range(...))` zur Tabelle passt.

b) Die beiden ersten Treffer stammen aus dem Bericht zu Midnight Orbit, also aus der richtigen Quelle; der dritte
kommt aus einem anderen Bericht. Für diese Frage arbeitet die Suche gut: Die Antwort steht im Prompt. Dass ein
Treffer aus einem fremden Bericht mitkommt, ist der Normalfall und der Grund, warum der Prompt die Quelle verlangen
sollte.
""")

I.aufgabe("C2", """
### C2 (4 Punkte)

Das System soll zu jeder Antwort ein wörtliches Zitat aus dem Kontext liefern (`evidence`).

**a) Code ergänzen (3 Punkte):** Ergänze die Spalte `evidence_found`: `True`, wenn das Zitat wörtlich in einem der
drei abgerufenen Chunks vorkommt. Prüfe nur Antworten, die ein Zitat enthalten.

**b) Einordnen (1 Punkt):** Was folgt aus dem Vergleich der beiden Varianten? Und was beweist ein gefundenes Zitat
**nicht**?
""", ex='''
# Vorgegeben: Kontext je Frage aus den ersten drei Treffern.
texte = df_chunks.set_index("chunk_id")["chunk_text"]
kontexte = {}
for query_id in df_queries["query_id"]:
    ids = df_retrieval[(df_retrieval["query_id"] == query_id) & (df_retrieval["rank"] <= 3)]["chunk_id"]
    kontexte[query_id] = " ".join(texte.loc[ids])

# Nur Antworten mit Zitat prüfen.
d_C2 = df_answers[df_answers["evidence"].notna()].copy()

# Prüfen, ob das Zitat wörtlich im Kontext steht.
d_C2["evidence_found"] = ...  # TODO

# Vorgegeben: Auswertung je Variante.
print(d_C2.groupby("variante")["evidence_found"].agg(["count", "sum", "mean"]).round(3))
print("\\nNicht gefunden:")
print(d_C2.loc[~d_C2["evidence_found"], ["query_id", "variante", "evidence"]].to_string(index=False))
''', sol='''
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
print("\\nNicht gefunden:")
print(d_C2.loc[~d_C2["evidence_found"], ["query_id", "variante", "evidence"]].to_string(index=False))
''', ans="""
a) `d_C2.apply(lambda z: z["evidence"] in kontexte[z["query_id"]], axis=1)`. Die Richtung ist entscheidend: das
kurze Zitat **in** dem langen Kontext.

b) Variante `B_grounded` zitiert in allen sechs Fällen wörtlich, Variante `A_no_grounding` in keinem einzigen: Dort
sind die Zitate umformuliert oder frei erfunden («Neon Assembly allowed only 3 callouts per round»). Die Prüfung
kostet nichts und findet genau diese Fälle.

Ein gefundenes Zitat beweist **nicht**, dass die Antwort richtig ist: Es belegt nur, dass der Wortlaut irgendwo im
Kontext steht. Stammt es aus dem Bericht eines anderen Teams (vgl. A2), ist der Beleg echt und die Antwort falsch.
Darum gehört die `chunk_id` zum Beleg.
""")

I.aufgabe("C3", """
### C3 (4 Punkte)

**a) Code ergänzen (2 Punkte):** Gib den Anteil korrekter Antworten je `variante` aus (`no_source`, `with_source`)
und zusätzlich eine Kreuztabelle mit `provider` als Zeilen und `variante` als Spalten.

**b) Code ergänzen (1 Punkt):** Leite in `df_decisions` die Spalte `entscheid` ab: `"keine Antwort"` beim Typ
`refusal`, sonst `"ja"` ab einer Wahrscheinlichkeit von 0.5 und `"nein"` darunter.

**c) Einordnen (1 Punkt):** Welche Predicate-Prüfung ist unsicher? Lies den geprüften Chunk und sage, ob die
Unsicherheit berechtigt ist.
""", ex='''
# a) Anteil korrekt je Variante und Kreuztabelle.
print("a)")
print(...)  # TODO
print()
print(...)  # TODO

# b) Entscheid je Prüfung ableiten.
d_C3 = df_decisions.copy()
d_C3["entscheid"] = ...  # TODO
print("\\nb)")
print(d_C3[["name", "type", "probability", "entscheid"]].to_string(index=False))

# Vorgegeben für c): der geprüfte Chunk.
print("\\nc) geprüfter Chunk:", df_decisions["chunk_id"].iloc[0])
print(df_chunks.set_index("chunk_id").loc[df_decisions["chunk_id"].iloc[0], "chunk_text"][:600])
''', sol='''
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
print("\\nb)")
print(d_C3[["name", "type", "probability", "entscheid"]].to_string(index=False))

# Vorgegeben für c): der geprüfte Chunk.
print("\\nc) geprüfter Chunk:", df_decisions["chunk_id"].iloc[0])
print(df_chunks.set_index("chunk_id").loc[df_decisions["chunk_id"].iloc[0], "chunk_text"][:600])
''', ans="""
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
""")

I.md("""
---
## Selbstbewertung

Vergleiche erst nach dem Lösen mit der Musterlösung. Ziel: **mindestens 24 von 40**.

| Aufgabe | A1 | A2 | A3 | B1 | B2 | C1 | C2 | C3 | Total |
|---|---|---|---|---|---|---|---|---|---|
| Max. | 4 | 4 | 4 | 8 | 8 | 4 | 4 | 4 | 40 |
| Erreicht | | | | | | | | | |
""")
