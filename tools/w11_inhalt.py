"""Inhalt der Offline-Übungen zu Woche 11 (LLM-Vergleich und RAG), HR-Kontext."""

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
    DATA = Path.cwd() / "03_W11_LLM_RAG" / "Uebungen_offline" / "data"
DOKUMENTE = DATA / "dokumente"

# Alle Tabellen laden.
df_chunks = pd.read_csv(DATA / "chunks.csv")              # Abschnitte der Reglemente
df_fragen = pd.read_csv(DATA / "fragen.csv")              # Fragen mit Typ und Gold-Chunk
df_retrieval = pd.read_csv(DATA / "retrieval.csv")        # Top 5 je Frage
df_antworten = pd.read_csv(DATA / "antworten.csv")        # Antworten zweier Systemvarianten
df_modelle = pd.read_csv(DATA / "modellvergleich_w11.csv")  # vier Anbieter, eine Frage
df_decisions = pd.read_csv(DATA / "decisions.csv")        # Predicate-Prüfungen

# Simulierte Embeddings: 10 Dimensionen statt 1536, damit man sie lesen kann.
df_emb_chunks = pd.read_csv(DATA / "embeddings_chunks.csv")
df_emb_fragen = pd.read_csv(DATA / "embeddings_fragen.csv")
DIMS = [c for c in df_emb_chunks.columns if c.startswith("d")]

# Vorgegebener Verweigerungssatz des Systems.
VERWEIGERUNG = json.loads((DATA / "themen.json").read_text(encoding="utf-8"))["verweigerungssatz"]

pd.set_option("display.width", 120)
pd.set_option("display.max_colwidth", 70)

print("Chunks:", df_chunks.shape, "| Fragen:", df_fragen.shape, "| Retrieval:", df_retrieval.shape)
print("Antworten:", df_antworten.shape, "| Embeddings:", df_emb_chunks.shape, df_emb_fragen.shape)
print("Verweigerungssatz:", repr(VERWEIGERUNG))
'''.strip()

# Hilfscode für {{=ausdruck}} im Aufgabentext (nicht im Notebook sichtbar).
HILFE = '''
_E = df_emb_chunks[DIMS].to_numpy()
_Q = df_emb_fragen[DIMS].to_numpy()
_cid = df_chunks["chunk_id"].tolist()
_SIM = _Q @ _E.T
_maxsim = {f: round(float(_SIM[i].max()), 4) for i, f in enumerate(df_emb_fragen["frage_id"])}
_bea = df_fragen.loc[df_fragen["typ"] == "beantwortbar", "frage_id"]
MIN_BEA = min(_maxsim[f] for f in _bea)
MAX_REST = max(_maxsim[f] for f in df_fragen.loc[df_fragen["typ"].isin(["luecke", "vage", "ausserhalb"]), "frage_id"])
R = df_retrieval.set_index(["frage_id", "rang"])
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
# Woche 11 · LLM-Vergleich und RAG: Offline-Übungen{{ZUSATZ}}

Die beiden Original-Übungen der ZHAW (`../Original_ZHAW/`) rufen APIs auf und brauchen Schlüssel. **Im LNW II wird
im Notebook kein Modell aufgerufen**: Wie im AP1 liegen die Ausgaben als Dateien vor und werden mit Python und
pandas ausgewertet. Diese Übungen trainieren genau das, mit demselben Stoff.

| Stufe | Thema | Aufgaben | Entspricht im Original |
|---|---|---|---|
| 1 | Chunking | 1.1–1.4 | RAG-Übung, Schritte 1–2 (TODO 1) |
| 2 | Embeddings und Cosine-Similarity | 2.1–2.5 | RAG-Übung, Schritt 3 |
| 3 | Retrieval bewerten und verweigern | 3.1–3.4 | RAG-Übung, TODO 2 und 4 |
| 4 | Grounding-Prompt | 4.1–4.3 | RAG-Übung, TODO 3 |
| 5 | Antworten prüfen | 5.1–5.4 | RAG-Übung, Schritte 5–6 |
| 6 | Vage Fragen umformulieren | 6.1–6.2 | RAG-Übung, TODO 5 |
| 7 | Modellvergleich und Decisions | 7.1–7.3 | LLM-Intro, Abschnitte A–C und Decisions |
| 8 | Fehlerjagd (Teil B) und Konzeptfragen (Teil A) | FJ1–FJ6, K1–K5 | Prüfungsformat |

★ markiert das Kernprogramm (ca. 2.5 Stunden). Erst selbst lösen, dann die «Kontrolle» aufklappen, erst danach ins
Lösungs-Notebook schauen. Nachschlagen: `../W11_Rezepte.ipynb` und das Projektdokument
«LN2 – Theorie 1: Woche 10 und 11».
""")

I.md("""
## Hinweise zu den Daten

Die fiktive **AlpenTech AG** baut einen HR-Assistenten: Mitarbeitende stellen Fragen, das System sucht die passenden
Abschnitte in drei internen Reglementen und lässt ein Language Model daraus antworten. **Alle Dokumente, Antworten
und Modellausgaben sind erfunden.**

| Datei | DataFrame | Inhalt |
|---|---|---|
| `dokumente/*.md` | – | drei Reglemente (Personal, Weiterbildung, Spesen) als Rohtext |
| `chunks.csv` | `df_chunks` | 20 Abschnitte mit `chunk_id`, `quelle`, `abschnitt`, `text`, `n_zeichen` |
| `fragen.csv` | `df_fragen` | 9 Fragen mit `typ` (`beantwortbar`, `luecke`, `vage`, `ausserhalb`, `umformuliert`) und `gold_chunk_ids` (der Abschnitt, in dem die Antwort steht) |
| `embeddings_chunks.csv` | `df_emb_chunks` | je Chunk ein Vektor, Spalten `d1_…` bis `d10_…` |
| `embeddings_fragen.csv` | `df_emb_fragen` | je Frage ein Vektor, gleiche Spalten |
| `retrieval.csv` | `df_retrieval` | Top 5 je Frage mit `rang`, `chunk_id`, `similarity` |
| `antworten.csv` | `df_antworten` | je Frage zwei Varianten: `A_ohne_grounding` (Prompt ohne Quellenbindung) und `B_mit_grounding` (mit Quellenbindung und Verweigerungssatz), mit `antwort` und `beleg` |
| `modellvergleich_w11.csv` | `df_modelle` | dieselbe Frage an vier Anbieter, je `ohne_quelle` und `mit_quelle`, mit `korrekt` (0/1) und `sekunden` |
| `decisions.csv` | `df_decisions` | Predicate-Prüfungen eines Decision Models auf Chunk `C13`, mit `probability` |

**Zu den Embeddings:** Echte Embeddings haben 1536 Dimensionen und sind nicht lesbar. Hier sind es 10, gebaut aus
den Themenanteilen der Abschnitte (`ferien`, `arbeitszeit`, `homeoffice`, `spesen`, `weiterbildung`, `austritt`,
`datenschutz`, `zustaendigkeit`, `lohn_zulagen`, `technik_it`). Alle Vektoren haben die Länge 1. Die Rechnung ist
dieselbe wie bei echten Embeddings; nur die Zahlen sind klein genug, um sie anzuschauen.
""")

I.md("## Setup (vorgegeben)\n\nEinmal ausführen. Die geladenen DataFrames nicht verändern; mit Kopien arbeiten (`.copy()`).")
I.setup()

# ============================================================== Stufe 1: Chunking
I.md("""
---
# Stufe 1 — Chunking

Vor jeder Suche werden die Dokumente in **Chunks** zerlegt: kurze Passagen, die einzeln gefunden und in den Prompt
gestellt werden können. Die Chunk-Grösse entscheidet, ob ein Treffer genug Zusammenhang enthält.
""")

I.aufgabe("1.1", """
### 1.1 ★ Dokumente einlesen

Lies die drei Dateien in `DOKUMENTE` ein und gib je Datei den Namen und die Anzahl Zeichen aus, dazu die Summe.
""", ex='''
dokumente = []
for pfad in sorted(DOKUMENTE.glob("*.md")):
    text = ...  # TODO: Datei als Text lesen (read_text mit encoding="utf-8")
    dokumente.append({"quelle": pfad.name, "text": text, "n_zeichen": len(text)})

df_dok = pd.DataFrame(dokumente)
print(df_dok[["quelle", "n_zeichen"]].to_string(index=False))
print("Summe:", df_dok["n_zeichen"].sum())
''', sol='''
dokumente = []
for pfad in sorted(DOKUMENTE.glob("*.md")):
    text = pfad.read_text(encoding="utf-8")
    dokumente.append({"quelle": pfad.name, "text": text, "n_zeichen": len(text)})

df_dok = pd.DataFrame(dokumente)
print(df_dok[["quelle", "n_zeichen"]].to_string(index=False))
print("Summe:", df_dok["n_zeichen"].sum())
''', ans="""
`encoding="utf-8"` ist bei deutschen Texten wichtig: Ohne Angabe nimmt Python die Einstellung des Betriebssystems,
und unter Windows werden Umlaute dann falsch gelesen. In der Original-Übung steht an dieser Stelle `pypdf`, weil die
Quellen PDFs sind; das Muster ist dasselbe: Datei → Text → Chunks.
""")

I.aufgabe("1.2", """
### 1.2 ★ In Chunks zerlegen

Zerlege jedes Dokument mit `RecursiveCharacterTextSplitter` in Chunks von **800** Zeichen mit **150** Zeichen
Überlappung. Baue daraus `df_c` mit `quelle`, `chunk_id` (`<quelle>_chunk_<nr>`) und `chunk_text` und gib die Anzahl
Chunks je Quelle aus.
""", ex='''
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Vorgegeben: Dokumente einlesen (unabhängig von Aufgabe 1.1).
dokumente = [{"quelle": p.name, "text": p.read_text(encoding="utf-8")}
             for p in sorted(DOKUMENTE.glob("*.md"))]

# Splitter mit Chunk-Grösse und Überlappung erstellen.
splitter = ...  # TODO

# Jedes Dokument zerlegen und die Chunks sammeln.
zeilen = []
for doc in dokumente:
    chunks = ...  # TODO: Text zerlegen
    for i, chunk in enumerate(chunks):
        zeilen.append({"quelle": doc["quelle"],
                       "chunk_id": f"{doc['quelle']}_chunk_{i}",
                       "chunk_text": chunk})

df_c = pd.DataFrame(zeilen)
print("Chunks total:", len(df_c))
print(df_c["quelle"].value_counts().sort_index())
''', sol='''
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Vorgegeben: Dokumente einlesen (unabhängig von Aufgabe 1.1).
dokumente = [{"quelle": p.name, "text": p.read_text(encoding="utf-8")}
             for p in sorted(DOKUMENTE.glob("*.md"))]

# Splitter mit Chunk-Grösse und Überlappung erstellen.
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)

# Jedes Dokument zerlegen und die Chunks sammeln.
zeilen = []
for doc in dokumente:
    chunks = splitter.split_text(doc["text"])
    for i, chunk in enumerate(chunks):
        zeilen.append({"quelle": doc["quelle"],
                       "chunk_id": f"{doc['quelle']}_chunk_{i}",
                       "chunk_text": chunk})

df_c = pd.DataFrame(zeilen)
print("Chunks total:", len(df_c))
print(df_c["quelle"].value_counts().sort_index())
''', ans="""
`RecursiveCharacterTextSplitter` schneidet nicht blind nach 800 Zeichen, sondern versucht zuerst an Absätzen
(`\\n\\n`), dann an Zeilen, dann an Leerzeichen zu trennen. Darum sind die Chunks unterschiedlich lang und manche
deutlich kürzer als 800 Zeichen.

Die `chunk_id` wird hier selbst gebaut, weil der Splitter nur die Textstücke zurückgibt. Ohne eine solche Kennung
lässt sich später nicht mehr sagen, aus welchem Dokument eine Antwort stammt: Genau das braucht es für
Quellenangaben.
""")

I.aufgabe("1.3", """
### 1.3 Einstellungen vergleichen

Vergleiche die Einstellungen `(400, 50)`, `(800, 150)`, `(1200, 200)` und `(2000, 200)`. Gib je Einstellung die
Anzahl Chunks sowie die kürzeste, mittlere und längste Chunk-Länge aus.
""", ex='''
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Vorgegeben: Dokumente einlesen.
texte = [p.read_text(encoding="utf-8") for p in sorted(DOKUMENTE.glob("*.md"))]

zeilen = []
for groesse, ueberlappung in [(400, 50), (800, 150), (1200, 200), (2000, 200)]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=groesse, chunk_overlap=ueberlappung)
    laengen = ...  # TODO: Liste der Chunk-Längen über alle Dokumente
    zeilen.append({"chunk_size": groesse, "overlap": ueberlappung, "chunks": len(laengen),
                   "min": min(laengen), "median": int(np.median(laengen)), "max": max(laengen)})

print(pd.DataFrame(zeilen).to_string(index=False))
''', sol='''
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Vorgegeben: Dokumente einlesen.
texte = [p.read_text(encoding="utf-8") for p in sorted(DOKUMENTE.glob("*.md"))]

zeilen = []
for groesse, ueberlappung in [(400, 50), (800, 150), (1200, 200), (2000, 200)]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=groesse, chunk_overlap=ueberlappung)
    # Für jedes Dokument zerlegen und die Längen aller Chunks sammeln.
    laengen = [len(c) for t in texte for c in splitter.split_text(t)]
    zeilen.append({"chunk_size": groesse, "overlap": ueberlappung, "chunks": len(laengen),
                   "min": min(laengen), "median": int(np.median(laengen)), "max": max(laengen)})

print(pd.DataFrame(zeilen).to_string(index=False))
''', ans="""
**Die Abwägung** (so in der Prüfung begründen):

- **Zu klein:** mehr Chunks, feinere Treffer, aber ein Chunk enthält oft nur den halben Gedanken. Bei `top_k = 3`
  reicht der Text dann nicht für eine Antwort.
- **Zu gross:** jeder Treffer bringt viel Text mit, auch Unpassendes. Das kostet Tokens, und Information in der
  Mitte eines langen Kontexts wird weniger zuverlässig genutzt (Woche 10).
- Für diese Reglemente passen rund 800 Zeichen: Das ist etwa ein Artikel, also eine abgeschlossene Regel.
""")

I.aufgabe("1.4", """
### 1.4 ★ Was kostet die Überlappung?

Zerlege die Dokumente einmal mit Überlappung 0 und einmal mit 150 (je 800 Zeichen Chunk-Grösse). Gib je Fall die
Anzahl Chunks und die Summe aller Chunk-Längen aus, dazu das Verhältnis der Summe zur Länge der Originaltexte.
""", ex='''
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Vorgegeben: Dokumente einlesen.
texte = [p.read_text(encoding="utf-8") for p in sorted(DOKUMENTE.glob("*.md"))]
original = sum(len(t) for t in texte)
print("Original:", original, "Zeichen")

for ueberlappung in [0, 150]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=ueberlappung)
    laengen = [len(c) for t in texte for c in splitter.split_text(t)]
    summe = ...  # TODO
    print(f"overlap={ueberlappung:4d}  Chunks={len(laengen):3d}  Summe={summe:6d}"
          f"  Faktor={...:.2f}")  # TODO: Summe im Verhältnis zum Original
''', sol='''
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Vorgegeben: Dokumente einlesen.
texte = [p.read_text(encoding="utf-8") for p in sorted(DOKUMENTE.glob("*.md"))]
original = sum(len(t) for t in texte)
print("Original:", original, "Zeichen")

for ueberlappung in [0, 150]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=ueberlappung)
    laengen = [len(c) for t in texte for c in splitter.split_text(t)]
    summe = sum(laengen)
    print(f"overlap={ueberlappung:4d}  Chunks={len(laengen):3d}  Summe={summe:6d}"
          f"  Faktor={summe / original:.2f}")
''', ans="""
Mit Überlappung steht ein Teil des Texts **doppelt** in der Sammlung: Die Summe der Chunk-Längen liegt über der
Länge der Originaltexte. Das kostet an zwei Stellen Geld, nämlich einmal beim Erstellen der Embeddings (jeder Chunk
wird einzeln eingebettet) und dann bei jedem Treffer, der in den Prompt wandert.

Der Nutzen: Ohne Überlappung kann genau der entscheidende Satz zerschnitten werden, und dann steht in keinem Chunk
die vollständige Aussage. Üblich sind 10 bis 20 Prozent der Chunk-Grösse; die Überlappung muss kleiner sein als die
Chunk-Grösse, sonst wiederholt sich der Text immer weiter.
""")

# ========================================================== Stufe 2: Embeddings
I.md("""
---
# Stufe 2 — Embeddings und Cosine-Similarity

Ein **Embedding** ist ein Vektor, der die Bedeutung einer Passage darstellt. Zwei Texte gelten als ähnlich, wenn
ihre Vektoren in dieselbe Richtung zeigen. Gemessen wird das mit der **Cosine-Similarity**.
""")

I.aufgabe("2.1", """
### 2.1 ★ Embeddings anschauen und prüfen

a) Gib die Form (Zeilen, Spalten) der Chunk-Embeddings ohne die Spalte `chunk_id` aus.
b) Zeige die Werte von Chunk `C02` (Ferienanspruch), auf 2 Stellen gerundet. Welches Thema hat das grösste Gewicht?
c) Prüfe, dass alle Chunk-Vektoren die Länge 1 haben.
""", ex='''
# Vorgegeben: Matrix aus dem DataFrame holen (eine Zeile je Chunk).
E = df_emb_chunks[DIMS].to_numpy()

# a) Form.
print("a)", ...)  # TODO

# b) Werte von C02.
zeile_c02 = ...  # TODO: Zeile mit chunk_id == "C02"
print("b)")
print(zeile_c02[DIMS].round(2).to_string())

# c) Länge (Norm) aller Vektoren prüfen.
normen = ...  # TODO: np.linalg.norm über die Zeilen (axis=1)
print("c) alle Länge 1:", np.allclose(normen, 1))
''', sol='''
# Vorgegeben: Matrix aus dem DataFrame holen (eine Zeile je Chunk).
E = df_emb_chunks[DIMS].to_numpy()

# a) Form.
print("a)", E.shape)

# b) Werte von C02.
zeile_c02 = df_emb_chunks[df_emb_chunks["chunk_id"] == "C02"].iloc[0]
print("b)")
print(zeile_c02[DIMS].round(2).to_string())

# c) Länge (Norm) aller Vektoren prüfen: axis=1 rechnet je Zeile.
normen = np.linalg.norm(E, axis=1)
print("c) alle Länge 1:", np.allclose(normen, 1))
''', ans="""
b) Das grösste Gewicht liegt auf `d1_ferien`. Genau das macht ein Embedding: Es stellt den **Inhalt** als Richtung
im Raum dar. Alle übrigen Dimensionen sind klein, aber nicht null.

c) Alle Vektoren sind auf die Länge 1 normiert. Das ist die Voraussetzung dafür, dass das Skalarprodukt direkt die
Cosine-Similarity ist (Aufgabe 2.2). Echte Embedding-Modelle liefern die Vektoren teils schon normiert, teils
nicht: `faiss.normalize_L2()` in der Original-Übung erledigt das.
""")

I.aufgabe("2.2", """
### 2.2 ★ Cosine-Similarity von Hand

Die Cosine-Similarity zweier Vektoren ist

```
cos(a, b) = (a · b) / (|a| · |b|)
```

Berechne sie für die Frage `F1` («Wie viele Ferientage habe ich mit 52 Jahren?») gegen

a) Chunk `C02` (Ferienanspruch), b) Chunk `C20` (Belege und Kontrolle) — jeweils auf 4 Stellen gerundet.
c) Prüfe, dass bei normierten Vektoren das reine Skalarprodukt dasselbe Ergebnis liefert.
""", ex='''
# Vorgegeben: die drei Vektoren holen.
f1 = df_emb_fragen.loc[df_emb_fragen["frage_id"] == "F1", DIMS].to_numpy()[0]
c02 = df_emb_chunks.loc[df_emb_chunks["chunk_id"] == "C02", DIMS].to_numpy()[0]
c20 = df_emb_chunks.loc[df_emb_chunks["chunk_id"] == "C20", DIMS].to_numpy()[0]

# a) und b) Cosine-Similarity nach der Formel.
def cosine(a, b):
    return ...  # TODO: Skalarprodukt geteilt durch das Produkt der Längen

print("a) F1 vs C02:", round(cosine(f1, c02), 4))
print("b) F1 vs C20:", round(cosine(f1, c20), 4))

# c) Bei Länge 1 genügt das Skalarprodukt.
print("c) nur Skalarprodukt:", round(float(...), 4))  # TODO
''', sol='''
# Vorgegeben: die drei Vektoren holen.
f1 = df_emb_fragen.loc[df_emb_fragen["frage_id"] == "F1", DIMS].to_numpy()[0]
c02 = df_emb_chunks.loc[df_emb_chunks["chunk_id"] == "C02", DIMS].to_numpy()[0]
c20 = df_emb_chunks.loc[df_emb_chunks["chunk_id"] == "C20", DIMS].to_numpy()[0]

# a) und b) Cosine-Similarity nach der Formel.
def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

print("a) F1 vs C02:", round(cosine(f1, c02), 4))
print("b) F1 vs C20:", round(cosine(f1, c20), 4))

# c) Bei Länge 1 ist der Nenner 1, also genügt das Skalarprodukt.
print("c) nur Skalarprodukt:", round(float(np.dot(f1, c02)), 4))
''', ans="""
Die Frage nach den Ferientagen ist dem Abschnitt **Ferienanspruch** sehr ähnlich ({{=_maxsim["F1"]}}) und dem
Abschnitt über Spesenbelege kaum. Die Cosine-Similarity liegt bei Embeddings mit positiven Werten zwischen 0 und 1:
1 heisst gleiche Richtung, 0 heisst nichts gemeinsam.

Zu c): Weil beide Vektoren die Länge 1 haben, ist der Nenner 1. Darum rechnen Suchsysteme mit dem Skalarprodukt —
das ist schneller. Genau deshalb heisst der Index in der Original-Übung `IndexFlatIP` («inner product»), und genau
deshalb muss vorher `faiss.normalize_L2()` aufgerufen werden.
""")

I.aufgabe("2.3", """
### 2.3 ★ Alle Ähnlichkeiten einer Frage auf einmal

Berechne für die Frage `F4` («Wie viel zahlt die Firma an ein CAS?») die Ähnlichkeit zu **allen** 20 Chunks und gib
die drei ähnlichsten mit `chunk_id`, Ähnlichkeit und Abschnittstitel aus.
""", ex='''
# Vorgegeben: Matrizen.
E = df_emb_chunks[DIMS].to_numpy()
f4 = df_emb_fragen.loc[df_emb_fragen["frage_id"] == "F4", DIMS].to_numpy()[0]

# Ähnlichkeit zu allen Chunks: Matrix mal Vektor.
sim = ...  # TODO

# Ergebnis als Tabelle mit Abschnittstitel.
treffer = pd.DataFrame({"chunk_id": df_emb_chunks["chunk_id"], "similarity": sim.round(4)})
treffer = treffer.merge(df_chunks[["chunk_id", "quelle", "abschnitt"]], on="chunk_id")
print(...)  # TODO: die drei ähnlichsten, absteigend
''', sol='''
# Vorgegeben: Matrizen.
E = df_emb_chunks[DIMS].to_numpy()
f4 = df_emb_fragen.loc[df_emb_fragen["frage_id"] == "F4", DIMS].to_numpy()[0]

# Ähnlichkeit zu allen Chunks: Matrix mal Vektor ergibt 20 Werte.
sim = E @ f4

# Ergebnis als Tabelle mit Abschnittstitel.
treffer = pd.DataFrame({"chunk_id": df_emb_chunks["chunk_id"], "similarity": sim.round(4)})
treffer = treffer.merge(df_chunks[["chunk_id", "quelle", "abschnitt"]], on="chunk_id")
print(treffer.sort_values("similarity", ascending=False).head(3).to_string(index=False))
''', ans="""
`E @ f4` rechnet alle 20 Skalarprodukte in einem Schritt (`@` ist die Matrixmultiplikation). Das ist dasselbe wie
eine Schleife über alle Chunks, nur kürzer und schneller.

Auf Rang 1 steht der richtige Abschnitt (Beiträge nach Art der Weiterbildung). Auf Rang 2 folgt mit
{{=R.loc[("F4", 2), "similarity"]}} der Zweck-Abschnitt desselben Reglements: ähnliches Thema, aber ohne die
gesuchte Zahl. **Hohe Ähnlichkeit heisst «gleiches Thema», nicht «enthält die Antwort».**
""")

I.aufgabe("2.4", """
### 2.4 ★ Eine Retrieval-Funktion schreiben

Schreibe `suche(frage_id, top_k=3)`: Die Funktion gibt einen DataFrame mit `rang`, `chunk_id`, `similarity` und
`abschnitt` der `top_k` ähnlichsten Chunks zurück, absteigend sortiert.

Prüfe danach, dass sie für `F3` dasselbe liefert wie die vorgegebene Datei `retrieval.csv`.
""", ex='''
# Vorgegeben: Matrix und Zuordnung der Zeilen zu chunk_id.
E = df_emb_chunks[DIMS].to_numpy()
CHUNK_IDS = df_emb_chunks["chunk_id"].tolist()


def suche(frage_id, top_k=3):
    # Vektor der Frage holen.
    q = df_emb_fragen.loc[df_emb_fragen["frage_id"] == frage_id, DIMS].to_numpy()[0]

    # Ähnlichkeit zu allen Chunks berechnen.
    sim = ...  # TODO

    # Tabelle bauen, sortieren, die besten top_k behalten und den Rang vergeben.
    treffer = pd.DataFrame({"chunk_id": CHUNK_IDS, "similarity": sim.round(4)})
    treffer = ...  # TODO: absteigend sortieren und die besten top_k nehmen
    treffer.insert(0, "rang", range(1, len(treffer) + 1))
    return treffer.merge(df_chunks[["chunk_id", "abschnitt"]], on="chunk_id")


print(suche("F3").to_string(index=False))

# Vorgegeben: Kontrolle gegen die mitgelieferte Datei.
erwartet = df_retrieval[df_retrieval["frage_id"] == "F3"].head(3)
print("\\nStimmt mit retrieval.csv überein:",
      suche("F3")["chunk_id"].tolist() == erwartet["chunk_id"].tolist())
''', sol='''
# Vorgegeben: Matrix und Zuordnung der Zeilen zu chunk_id.
E = df_emb_chunks[DIMS].to_numpy()
CHUNK_IDS = df_emb_chunks["chunk_id"].tolist()


def suche(frage_id, top_k=3):
    # Vektor der Frage holen.
    q = df_emb_fragen.loc[df_emb_fragen["frage_id"] == frage_id, DIMS].to_numpy()[0]

    # Ähnlichkeit zu allen Chunks berechnen.
    sim = E @ q

    # Tabelle bauen, sortieren, die besten top_k behalten und den Rang vergeben.
    treffer = pd.DataFrame({"chunk_id": CHUNK_IDS, "similarity": sim.round(4)})
    treffer = treffer.sort_values("similarity", ascending=False).head(top_k).reset_index(drop=True)
    treffer.insert(0, "rang", range(1, len(treffer) + 1))
    return treffer.merge(df_chunks[["chunk_id", "abschnitt"]], on="chunk_id")


print(suche("F3").to_string(index=False))

# Vorgegeben: Kontrolle gegen die mitgelieferte Datei.
erwartet = df_retrieval[df_retrieval["frage_id"] == "F3"].head(3)
print("\\nStimmt mit retrieval.csv überein:",
      suche("F3")["chunk_id"].tolist() == erwartet["chunk_id"].tolist())
''', ans="""
`reset_index(drop=True)` ist nötig, damit `insert(0, "rang", range(...))` zur Tabelle passt: Nach dem Sortieren
sind die alten Indizes durcheinander. Ohne `drop=True` landet der alte Index als zusätzliche Spalte in der Tabelle.

Auf Rang 2 steht die Homeoffice-Pauschale aus dem **Spesenreglement**: dasselbe Wort «Homeoffice», aber eine andere
Frage (Geld statt Anzahl Tage). Dieser Treffer landet trotzdem im Prompt. Deshalb wird in der Original-Übung
verlangt, die abgerufenen Passagen **anzuschauen** und nicht nur die Ähnlichkeit zu lesen.
""")

I.aufgabe("2.5", """
### 2.5 Warum normieren?

Multipliziere den Vektor von `C02` mit 3 (ein dreimal so «langer» Vektor, gleiche Richtung) und vergleiche für die
Frage `F1`:

a) das reine Skalarprodukt mit dem verlängerten Vektor,
b) die Cosine-Similarity mit dem verlängerten Vektor.

Was fällt auf?
""", ex='''
f1 = df_emb_fragen.loc[df_emb_fragen["frage_id"] == "F1", DIMS].to_numpy()[0]
c02 = df_emb_chunks.loc[df_emb_chunks["chunk_id"] == "C02", DIMS].to_numpy()[0]
c02_lang = c02 * 3

print("Länge c02:", round(float(np.linalg.norm(c02)), 2),
      "| Länge c02_lang:", round(float(np.linalg.norm(c02_lang)), 2))
print("a) Skalarprodukt:", round(float(...), 4))  # TODO
print("b) Cosine:       ", round(float(...), 4))  # TODO
''', sol='''
f1 = df_emb_fragen.loc[df_emb_fragen["frage_id"] == "F1", DIMS].to_numpy()[0]
c02 = df_emb_chunks.loc[df_emb_chunks["chunk_id"] == "C02", DIMS].to_numpy()[0]
c02_lang = c02 * 3

print("Länge c02:", round(float(np.linalg.norm(c02)), 2),
      "| Länge c02_lang:", round(float(np.linalg.norm(c02_lang)), 2))
print("a) Skalarprodukt:", round(float(np.dot(f1, c02_lang)), 4))
print("b) Cosine:       ", round(float(np.dot(f1, c02_lang) /
                                   (np.linalg.norm(f1) * np.linalg.norm(c02_lang))), 4))
''', ans="""
Das Skalarprodukt verdreifacht sich und liegt über 1; als Ähnlichkeitsmass ist es damit unbrauchbar. Die
Cosine-Similarity bleibt gleich, weil sie nur die **Richtung** vergleicht und die Länge herausrechnet.

Praktisch heisst das: Entweder normiert man alle Vektoren einmal (dann genügt das Skalarprodukt), oder man teilt
bei jedem Vergleich durch die Längen. Wird das Normieren vergessen, bevorzugt die Suche systematisch Chunks mit
«langen» Vektoren statt die inhaltlich passenden.
""")

# =========================================================== Stufe 3: Retrieval
I.md("""
---
# Stufe 3 — Retrieval bewerten und verweigern

Die Suche liefert **immer** Treffer, auch wenn keiner passt. Ob die Grundlage ausreicht, muss das System selbst
entscheiden.
""")

I.aufgabe("3.1", """
### 3.1 ★ Steht die Antwort unter den ersten drei Treffern?

Für jede Frage mit `typ == "beantwortbar"` ist in `gold_chunk_ids` der Abschnitt vermerkt, in dem die Antwort steht.

Prüfe je Frage, ob dieser Chunk unter den **ersten drei** Treffern ist, und gib den Anteil aus (Hit Rate bei k = 3).
""", ex='''
# Vorgegeben: nur die beantwortbaren Fragen.
beantwortbar = df_fragen[df_fragen["typ"] == "beantwortbar"]

zeilen = []
for _, z in beantwortbar.iterrows():
    # Die ersten drei Treffer dieser Frage holen.
    top3 = ...  # TODO: chunk_id-Liste aus df_retrieval, rang <= 3

    # Steht der Gold-Chunk darunter?
    getroffen = ...  # TODO
    zeilen.append({"frage_id": z["frage_id"], "gold": z["gold_chunk_ids"],
                   "top3": " ".join(top3), "getroffen": getroffen})

df_hit = pd.DataFrame(zeilen)
print(df_hit.to_string(index=False))
print("\\nHit Rate bei k=3:", round(df_hit["getroffen"].mean(), 3))
''', sol='''
# Vorgegeben: nur die beantwortbaren Fragen.
beantwortbar = df_fragen[df_fragen["typ"] == "beantwortbar"]

zeilen = []
for _, z in beantwortbar.iterrows():
    # Die ersten drei Treffer dieser Frage holen.
    treffer = df_retrieval[(df_retrieval["frage_id"] == z["frage_id"]) & (df_retrieval["rang"] <= 3)]
    top3 = treffer["chunk_id"].tolist()

    # Steht der Gold-Chunk darunter?
    getroffen = z["gold_chunk_ids"] in top3
    zeilen.append({"frage_id": z["frage_id"], "gold": z["gold_chunk_ids"],
                   "top3": " ".join(top3), "getroffen": getroffen})

df_hit = pd.DataFrame(zeilen)
print(df_hit.to_string(index=False))
print("\\nHit Rate bei k=3:", round(df_hit["getroffen"].mean(), 3))
''', ans="""
Die Hit Rate (auch Recall@k) misst **nur die Suche**, nicht die Antwort: Sie sagt, ob die nötige Information
überhaupt im Prompt landet. Ist sie tief, hilft kein besserer Prompt; dann muss man an Chunking, Embedding-Modell
oder `top_k` arbeiten.

Umgekehrt gilt auch: Eine Hit Rate von 1.0 heisst nicht, dass die Antworten stimmen. Der richtige Abschnitt ist
dann im Prompt, aber das Modell kann ihn falsch zusammenfassen oder einen der anderen beiden Chunks verwenden
(Stufe 5).
""")

I.aufgabe("3.2", """
### 3.2 Auf welchem Rang steht der Gold-Chunk?

Verbinde `df_retrieval` mit `df_fragen` und gib für die beantwortbaren Fragen den Rang und die Ähnlichkeit des
Gold-Chunks aus.
""", ex='''
# Retrieval mit den Fragen verbinden.
d = df_retrieval.merge(df_fragen, on="frage_id")

# Nur die Zeilen behalten, in denen der Treffer der Gold-Chunk ist.
gold = ...  # TODO: typ beantwortbar und chunk_id == gold_chunk_ids
print(gold[["frage_id", "chunk_id", "rang", "similarity"]].to_string(index=False))
''', sol='''
# Retrieval mit den Fragen verbinden.
d = df_retrieval.merge(df_fragen, on="frage_id")

# Nur die Zeilen behalten, in denen der Treffer der Gold-Chunk ist.
gold = d[(d["typ"] == "beantwortbar") & (d["chunk_id"] == d["gold_chunk_ids"])]
print(gold[["frage_id", "chunk_id", "rang", "similarity"]].to_string(index=False))
''', ans="""
Hier steht der Gold-Chunk überall auf Rang 1. Das ist der angenehme Fall; in echten Daten liegt er oft auf Rang 2
oder 3, und bei `top_k = 1` fiele die Antwort dann aus. Darum ist `top_k` eine Abwägung: grösser heisst mehr
Chancen, dass die Antwort dabei ist, aber auch mehr unpassender Text im Prompt und mehr Tokens.
""")

I.aufgabe("3.3", """
### 3.3 ★ Eine Schwelle für «Ich weiss es nicht»

a) Gib je Frage den **höchsten** Ähnlichkeitswert und den Typ aus, sortiert nach Ähnlichkeit.
b) Nenne eine Schwelle, die die beantwortbaren Fragen von den übrigen trennt, und prüfe sie: Wie viele Fragen
   würden mit dieser Schwelle richtig behandelt (antworten bzw. verweigern)?
""", ex='''
# a) Höchste Ähnlichkeit je Frage.
best = ...  # TODO: je frage_id das Maximum von similarity
uebersicht = df_fragen.merge(best, on="frage_id").sort_values("similarity", ascending=False)
print(uebersicht[["frage_id", "typ", "similarity", "frage"]].to_string(index=False))

# b) Schwelle setzen und prüfen.
SCHWELLE = ...  # TODO

uebersicht["wuerde_antworten"] = uebersicht["similarity"] >= SCHWELLE
uebersicht["soll_antworten"] = uebersicht["typ"].isin(["beantwortbar", "umformuliert"])
uebersicht["richtig"] = uebersicht["wuerde_antworten"] == uebersicht["soll_antworten"]
print("\\nSchwelle:", SCHWELLE, "| richtig behandelt:",
      uebersicht["richtig"].sum(), "von", len(uebersicht))
print(uebersicht.loc[~uebersicht["richtig"], ["frage_id", "typ", "similarity"]].to_string(index=False))
''', sol='''
# a) Höchste Ähnlichkeit je Frage.
best = df_retrieval.groupby("frage_id", as_index=False)["similarity"].max()
uebersicht = df_fragen.merge(best, on="frage_id").sort_values("similarity", ascending=False)
print(uebersicht[["frage_id", "typ", "similarity", "frage"]].to_string(index=False))

# b) Schwelle setzen und prüfen: zwischen der tiefsten beantwortbaren Frage
# ({{=MIN_BEA}}) und der höchsten übrigen Frage ({{=MAX_REST}}) liegt eine Lücke.
SCHWELLE = 0.75

uebersicht["wuerde_antworten"] = uebersicht["similarity"] >= SCHWELLE
uebersicht["soll_antworten"] = uebersicht["typ"].isin(["beantwortbar", "umformuliert"])
uebersicht["richtig"] = uebersicht["wuerde_antworten"] == uebersicht["soll_antworten"]
print("\\nSchwelle:", SCHWELLE, "| richtig behandelt:",
      uebersicht["richtig"].sum(), "von", len(uebersicht))
print(uebersicht.loc[~uebersicht["richtig"], ["frage_id", "typ", "similarity"]].to_string(index=False))
''', ans="""
Die beantwortbaren Fragen liegen bei mindestens {{=MIN_BEA}}, die übrigen bei höchstens {{=MAX_REST}}. Jede
Schwelle in dieser Lücke trennt alle neun Fragen richtig; 0.75 liegt bequem in der Mitte.

**So baut man die Verweigerung in den Code ein** (vor dem Modellaufruf, nicht erst im Prompt):

```python
treffer = suche(frage_id, top_k=3)
if treffer.empty or treffer["similarity"].max() < SCHWELLE:
    antwort = VERWEIGERUNG
else:
    antwort = modell_antwort(prompt)
```

**Zwei Warnungen für Teil A:** Die Schwelle ist ein Erfahrungswert und muss an eigenen Fragen bestimmt werden; aus
einem anderen Datensatz oder einem anderen Embedding-Modell übernommen ist sie wertlos. Und sie trennt hier so
sauber, weil die Themen weit auseinanderliegen. Eine Frage, deren Antwort **fast** in den Unterlagen steht, erhält
eine hohe Ähnlichkeit und wird von keiner Schwelle erkannt. Darum braucht es zusätzlich die Anweisung im Prompt.
""")

I.aufgabe("3.4", """
### 3.4 ★ Zwei Abschnitte, die sich zum Verwechseln ähnlich sind

Zeige die ersten drei Treffer der Frage `F5` («Welche Kündigungsfrist gilt in der Probezeit?») mit Abschnittstitel
und Ähnlichkeit. Erkläre, worin das Risiko liegt.
""", ex='''
treffer = ...  # TODO: die ersten drei Treffer von F5, mit quelle und abschnitt
print(treffer.to_string(index=False))

# Vorgegeben: die beiden Texte zum Vergleich.
for cid in ["C08", "C09"]:
    z = df_chunks[df_chunks["chunk_id"] == cid].iloc[0]
    print(f"\\n{cid} | {z['abschnitt']}\\n{z['text'][:200]}...")
''', sol='''
treffer = (df_retrieval[(df_retrieval["frage_id"] == "F5") & (df_retrieval["rang"] <= 3)]
           .merge(df_chunks[["chunk_id", "quelle", "abschnitt"]], on="chunk_id"))
print(treffer.to_string(index=False))

# Vorgegeben: die beiden Texte zum Vergleich.
for cid in ["C08", "C09"]:
    z = df_chunks[df_chunks["chunk_id"] == cid].iloc[0]
    print(f"\\n{cid} | {z['abschnitt']}\\n{z['text'][:200]}...")
''', ans="""
`C09` (Probezeit, richtig: **sieben Tage**) hat {{=R.loc[("F5", 1), "similarity"]}}, `C08` (Kündigung **nach** der
Probezeit, ein bis drei Monate) hat {{=R.loc[("F5", 2), "similarity"]}}. Der Abstand beträgt nur rund
{{=round(float(R.loc[("F5", 1), "similarity"] - R.loc[("F5", 2), "similarity"]), 4)}}.

**Das Risiko:** Beide Abschnitte landen im Prompt, und sie enthalten **unterschiedliche Fristen für
unterschiedliche Fälle**. Verwendet das Modell den falschen, ist die Antwort flüssig, mit Quellenangabe versehen und
trotzdem falsch. Ein Ähnlichkeitswert kann das nicht verhindern: Für die Suche sind beide Abschnitte fast gleich
gut, weil sie dasselbe Thema behandeln.

**Was hilft** (zwei genügen als Antwort): den Abschnittstitel je Chunk in den Prompt schreiben, damit das Modell die
Fälle unterscheiden kann; ein wörtliches Belegzitat verlangen und prüfen (Stufe 5); im Prompt verlangen, die
Voraussetzung mitzunennen («in der Probezeit: …»); bei widersprüchlichen Treffern eine Rückfrage stellen statt
antworten.
""")

# ========================================================== Stufe 4: Grounding
I.md("""
---
# Stufe 4 — Den Grounding-Prompt bauen

**Grounding** heisst: Das Modell darf nur die mitgelieferten Passagen verwenden. Der Prompt ist die Stelle, an der
das festgelegt wird.
""")

I.aufgabe("4.1", """
### 4.1 ★ Kontext mit Quellenangabe zusammensetzen

Baue aus den ersten drei Treffern der Frage `F4` einen Kontext-Text. Jeder Abschnitt beginnt mit einer Kopfzeile
`[chunk_id | quelle | abschnitt]`, danach folgt der Text; die Abschnitte sind durch eine Leerzeile getrennt.
""", ex='''
def kontext_bauen(frage_id, top_k=3):
    treffer = (df_retrieval[(df_retrieval["frage_id"] == frage_id) & (df_retrieval["rang"] <= top_k)]
               .merge(df_chunks, on="chunk_id"))
    teile = []
    for _, z in treffer.iterrows():
        teile.append(...)  # TODO: Kopfzeile und Text
    return "\\n\\n".join(teile)


print(kontext_bauen("F4")[:700])
''', sol='''
def kontext_bauen(frage_id, top_k=3):
    treffer = (df_retrieval[(df_retrieval["frage_id"] == frage_id) & (df_retrieval["rang"] <= top_k)]
               .merge(df_chunks, on="chunk_id"))
    teile = []
    for _, z in treffer.iterrows():
        kopf = f"[{z['chunk_id']} | {z['quelle']} | {z['abschnitt']}]"
        teile.append(f"{kopf}\\n{z['text']}")
    return "\\n\\n".join(teile)


print(kontext_bauen("F4")[:700])
''', ans="""
Die Kopfzeile ist kein Beiwerk: Ohne sie weiss das Modell nicht, aus welchem Reglement eine Regel stammt, und kann
keine Quelle nennen. Mit ihr lässt sich im Prompt verlangen, die `chunk_id` zur Aussage anzugeben, und die Antwort
wird überprüfbar (Folie «Citations/provenance»).

Die Reihenfolge der Treffer bleibt dabei die Reihenfolge der Ähnlichkeit. Das ist bewusst so: Was zuerst steht,
wird in der Regel stärker gewichtet.
""")

I.aufgabe("4.2", """
### 4.2 ★ Die Prompt-Vorlage schreiben

Schreibe `PROMPT_TEMPLATE` mit den Platzhaltern `{kontext}` und `{frage}`. Die Anweisung muss vier Dinge festlegen:

1. Rolle: HR-Assistent der AlpenTech AG, Antwort auf Deutsch, kurz und sachlich.
2. Nur den Kontext verwenden, kein eigenes Wissen, nichts erfinden.
3. Die `chunk_id` der verwendeten Abschnitte angeben.
4. Reicht der Kontext nicht, **genau** den Satz in `VERWEIGERUNG` ausgeben.

Setze die Vorlage danach für `F4` ein und gib den fertigen Prompt aus.
""", ex='''
# Vorgegeben: Kontext-Funktion (unabhängig von Aufgabe 4.1).
def kontext_bauen(frage_id, top_k=3):
    treffer = (df_retrieval[(df_retrieval["frage_id"] == frage_id) & (df_retrieval["rang"] <= top_k)]
               .merge(df_chunks, on="chunk_id"))
    return "\\n\\n".join(f"[{z['chunk_id']} | {z['quelle']} | {z['abschnitt']}]\\n{z['text']}"
                        for _, z in treffer.iterrows())


print("Verweigerungssatz:", VERWEIGERUNG)

PROMPT_TEMPLATE = """
...  # TODO: Anweisung

Kontext:
{kontext}

Frage:
{frage}
"""

# Vorlage für F4 füllen.
frage_f4 = df_fragen.loc[df_fragen["frage_id"] == "F4", "frage"].iloc[0]
prompt = ...  # TODO: format mit kontext und frage
print(prompt[:900])
''', sol='''
# Vorgegeben: Kontext-Funktion (unabhängig von Aufgabe 4.1).
def kontext_bauen(frage_id, top_k=3):
    treffer = (df_retrieval[(df_retrieval["frage_id"] == frage_id) & (df_retrieval["rang"] <= top_k)]
               .merge(df_chunks, on="chunk_id"))
    return "\\n\\n".join(f"[{z['chunk_id']} | {z['quelle']} | {z['abschnitt']}]\\n{z['text']}"
                        for _, z in treffer.iterrows())


print("Verweigerungssatz:", VERWEIGERUNG)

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

# Vorlage für F4 füllen.
frage_f4 = df_fragen.loc[df_fragen["frage_id"] == "F4", "frage"].iloc[0]
prompt = PROMPT_TEMPLATE.format(kontext=kontext_bauen("F4"), frage=frage_f4)
print(prompt[:900])
''', ans="""
**Warum der Verweigerungssatz wörtlich vorgegeben wird:** Nur so lässt er sich im Code zählen
(`antwort == VERWEIGERUNG`, Stufe 5). Formuliert das Modell jedes Mal anders («Dazu finde ich leider nichts …»),
braucht es wieder eine Auswertung von freiem Text, genau wie bei Labels ohne JSON Schema in Woche 10.

**Die Platzhalter müssen stehen bleiben:** `format()` ersetzt `{kontext}` und `{frage}`. Fehlt einer, kommt der
Kontext oder die Frage nie beim Modell an. Ein Tippfehler im Platzhalter (`{Frage}`) löst einen `KeyError` aus, und
geschweifte Klammern im übrigen Text müssen verdoppelt werden (`{{`), sonst hält `format()` sie für Platzhalter.

**Das Schema aus Woche 10 lässt sich hier ergänzen:** Statt freiem Text ein JSON mit den Feldern `antwort`,
`chunk_ids` und `beleg`. Dann ist die Antwort maschinell prüfbar, und «keine Antwort möglich» wird ein eigenes Feld.
""")

I.aufgabe("4.3", """
### 4.3 ★ Zwei fehlerhafte Prompts

Jeder Ausschnitt enthält **genau einen fachlichen Fehler**. Schreibe die korrigierte Fassung in die Codezelle und
begründe in einem Satz.

**a) Anweisung**

{{A}}

**b) Kontext**

{{B}}
""", faulty={"A": '''
# a) Anweisung für den HR-Assistenten.
PROMPT_A = """
Du bist der HR-Assistent der AlpenTech AG. Antworte auf Deutsch, kurz und sachlich.
Verwende den Kontext unten. Wenn der Kontext die Frage nicht beantwortet, ergänze die
Antwort aus deinem allgemeinen Wissen über Schweizer Arbeitsrecht.
Gib zu jeder Aussage die chunk_id an.

Kontext:
{kontext}

Frage:
{frage}
"""
print(PROMPT_A[:200])
''', "B": '''
# b) Kontext für die Frage F4 zusammensetzen.
kontext_B = "\\n\\n".join(df_chunks["text"])

print("Zeichen im Kontext:", len(kontext_B))
print("Abschnitte im Kontext:", len(df_chunks))
'''}, ex=['''
# a) Anweisung für den HR-Assistenten.
''', '''
# b) Kontext für die Frage F4 zusammensetzen.
'''], sol=['''
# a) Anweisung für den HR-Assistenten.
PROMPT_A = """
Du bist der HR-Assistent der AlpenTech AG. Antworte auf Deutsch, kurz und sachlich.
Verwende ausschliesslich den Kontext unten und kein eigenes Wissen. Wenn der Kontext die
Frage nicht beantwortet, antworte genau mit diesem Satz:
Das steht nicht in den bereitgestellten Unterlagen.
Gib zu jeder Aussage die chunk_id an.

Kontext:
{kontext}

Frage:
{frage}
"""
print(PROMPT_A[:200])
''', '''
# b) Kontext für die Frage F4 zusammensetzen: nur die abgerufenen Abschnitte.
treffer_B = (df_retrieval[(df_retrieval["frage_id"] == "F4") & (df_retrieval["rang"] <= 3)]
             .merge(df_chunks, on="chunk_id"))
kontext_B = "\\n\\n".join(treffer_B["text"])

print("Zeichen im Kontext:", len(kontext_B))
print("Abschnitte im Kontext:", len(treffer_B))
'''], ans="""
**a)** Die Anweisung erlaubt dem Modell ausdrücklich, aus dem eigenen Wissen zu ergänzen. Damit ist das Grounding
aufgehoben: Die Antwort mischt Reglement und Allgemeinwissen, und niemand sieht, welcher Teil woher kommt. Richtig
ist «ausschliesslich den Kontext» plus der vorgegebene Verweigerungssatz.

**b)** Es werden **alle 20** Abschnitte in den Prompt gestellt statt der drei abgerufenen. Damit ist das Retrieval
wirkungslos: Es kostet bei jeder Frage den gesamten Dokumentenbestand an Tokens, und widersprüchliche Abschnitte
(z.B. `C08` und `C09` zur Kündigungsfrist) stehen gleichzeitig im Kontext. Bei drei Reglementen fällt das kaum auf,
bei einem Intranet mit 5'000 Seiten passt es nicht mehr ins Kontextfenster. **Erkennbar an:** Die Ausgabe nennt 20
Abschnitte, obwohl `top_k = 3` gilt.
""")

# ========================================================== Stufe 5: Antworten
I.md("""
---
# Stufe 5 — Antworten prüfen

`df_antworten` enthält je Frage zwei Varianten: `A_ohne_grounding` (Prompt ohne Quellenbindung) und
`B_mit_grounding`. Jetzt wird gemessen, was das ausmacht.
""")

I.aufgabe("5.1", """
### 5.1 ★ Verweigerungsquote je Variante

a) Markiere die Antworten, die **genau** dem Verweigerungssatz entsprechen, und gib die Quote je Variante aus.
b) Wie viele Fragen **sollten** verweigert werden (Typ `luecke`, `vage` oder `ausserhalb`)?
""", ex='''
d = df_antworten.merge(df_fragen[["frage_id", "typ"]], on="frage_id")

# a) Verweigerungen markieren und je Variante auszählen.
d["verweigert"] = ...  # TODO
print(d.groupby("variante")["verweigert"].agg(["sum", "mean"]).round(3))

# b) Soll-Zahl.
print("\\nb) sollten verweigert werden:", ...)  # TODO
''', sol='''
d = df_antworten.merge(df_fragen[["frage_id", "typ"]], on="frage_id")

# a) Verweigerungen markieren und je Variante auszählen.
d["verweigert"] = d["antwort"] == VERWEIGERUNG
print(d.groupby("variante")["verweigert"].agg(["sum", "mean"]).round(3))

# b) Soll-Zahl: Fragen ohne Antwort in den Unterlagen.
print("\\nb) sollten verweigert werden:",
      df_fragen["typ"].isin(["luecke", "vage", "ausserhalb"]).sum())
''', ans="""
Variante A verweigert **nie**: Ohne Anweisung antwortet das Modell auf jede Frage, auch auf die Kinderzulage (steht
in keinem Reglement) und auf die WLAN-Frage (gehört nicht zum Thema). Variante B verweigert genau bei den drei
Fragen, bei denen sie es soll.

Der Vergleich mit `==` funktioniert nur, weil der Satz im Prompt wörtlich vorgegeben ist. Eine Prüfung mit
`str.contains("nicht")` wäre bequemer und falsch: Sie zählt auch Antworten mit «nicht möglich» oder «nicht
übernommen» als Verweigerung (siehe Fehlerjagd FJ6).
""")

I.aufgabe("5.2", """
### 5.2 ★ Steht das Belegzitat wörtlich im Kontext?

Das Modell soll zu jeder Antwort ein wörtliches Zitat (`beleg`) aus dem Kontext angeben.

Prüfe für jede Antwort mit einem Beleg, ob dieser wörtlich in einem der drei abgerufenen Chunks vorkommt, und gib
die Quote je Variante aus. Zeige danach die Belege, die nicht gefunden wurden.
""", ex='''
# Vorgegeben: Text der ersten drei Chunks je Frage zusammensetzen.
kontexte = {}
for frage_id in df_fragen["frage_id"]:
    ids = df_retrieval[(df_retrieval["frage_id"] == frage_id) & (df_retrieval["rang"] <= 3)]["chunk_id"]
    kontexte[frage_id] = " ".join(df_chunks.set_index("chunk_id").loc[ids, "text"])

# Nur Antworten mit Beleg prüfen.
d = df_antworten[df_antworten["beleg"].notna()].copy()

# Für jede Zeile prüfen, ob der Beleg wörtlich im Kontext steht.
d["gefunden"] = ...  # TODO: apply über die Zeilen (axis=1)

print(d.groupby("variante")["gefunden"].agg(["count", "sum", "mean"]).round(3))
print("\\nNicht gefunden:")
print(d.loc[~d["gefunden"], ["frage_id", "variante", "beleg"]].to_string(index=False))
''', sol='''
# Vorgegeben: Text der ersten drei Chunks je Frage zusammensetzen.
kontexte = {}
for frage_id in df_fragen["frage_id"]:
    ids = df_retrieval[(df_retrieval["frage_id"] == frage_id) & (df_retrieval["rang"] <= 3)]["chunk_id"]
    kontexte[frage_id] = " ".join(df_chunks.set_index("chunk_id").loc[ids, "text"])

# Nur Antworten mit Beleg prüfen.
d = df_antworten[df_antworten["beleg"].notna()].copy()

# Für jede Zeile prüfen, ob der Beleg wörtlich im Kontext steht: Zitat in Kontext.
d["gefunden"] = d.apply(lambda z: z["beleg"] in kontexte[z["frage_id"]], axis=1)

print(d.groupby("variante")["gefunden"].agg(["count", "sum", "mean"]).round(3))
print("\\nNicht gefunden:")
print(d.loc[~d["gefunden"], ["frage_id", "variante", "beleg"]].to_string(index=False))
''', ans="""
Alle Belege von Variante B sind wörtlich im Kontext, bei Variante A nicht: Dort sind die Zitate **umformuliert oder
frei erfunden** («drei Arbeitstage» statt «zwei», «50 Prozent» statt «25 Prozent»). Die Prüfung mit `in` kostet
nichts und findet genau diese Fälle.

**Grenze (für Teil A):** Ein gefundenes Zitat belegt nur, dass der Wortlaut im Kontext steht. Es belegt **nicht**,
dass das Zitat die Antwort stützt oder dass der richtige Abschnitt verwendet wurde. Ein Modell könnte für die Frage
nach der Probezeit wörtlich aus `C08` zitieren: Der Beleg wäre echt, die Antwort falsch (Aufgabe 3.4).
""")

I.aufgabe("5.3", """
### 5.3 ★ Erfundene Zahlen finden

Eine Zahl in der Antwort, die weder im Kontext noch in der Frage vorkommt, hat das Modell erfunden.

a) Schreibe `zahlen(text)`: Die Funktion gibt die Menge aller Zahlen im Text zurück. Entferne vorher Hochkommas
   (`12'000` → `12000`) und verwende `re.findall(r"\\b\\d+\\b", ...)`.
b) Bestimme je Antwort die Zahlen, die weder im Kontext noch in der Frage stehen, und gib die Treffer aus.
""", ex='''
# Vorgegeben: Kontexte und Fragen je frage_id.
kontexte, fragen = {}, {}
for _, z in df_fragen.iterrows():
    ids = df_retrieval[(df_retrieval["frage_id"] == z["frage_id"]) & (df_retrieval["rang"] <= 3)]["chunk_id"]
    kontexte[z["frage_id"]] = " ".join(df_chunks.set_index("chunk_id").loc[ids, "text"])
    fragen[z["frage_id"]] = z["frage"]


# a) Zahlen aus einem Text holen.
def zahlen(text):
    return ...  # TODO: Hochkommas entfernen, Zahlen suchen, als set zurückgeben


print("a)", sorted(zahlen("80 Prozent, höchstens 12'000 Franken"), key=int))

# b) Erfundene Zahlen je Antwort.
d = df_antworten.copy()
d["erfunden"] = ...  # TODO: Zahlen der Antwort minus Kontext minus Frage

treffer = d[d["erfunden"].str.len() > 0]
print("\\nb)")
print(treffer[["frage_id", "variante", "erfunden", "antwort"]].to_string(index=False))
print("\\nAnzahl je Variante:")
print(d.assign(hat=d["erfunden"].str.len() > 0).groupby("variante")["hat"].sum())
''', sol='''
# Vorgegeben: Kontexte und Fragen je frage_id.
kontexte, fragen = {}, {}
for _, z in df_fragen.iterrows():
    ids = df_retrieval[(df_retrieval["frage_id"] == z["frage_id"]) & (df_retrieval["rang"] <= 3)]["chunk_id"]
    kontexte[z["frage_id"]] = " ".join(df_chunks.set_index("chunk_id").loc[ids, "text"])
    fragen[z["frage_id"]] = z["frage"]


# a) Zahlen aus einem Text holen.
def zahlen(text):
    # \\b = Wortgrenze, \\d+ = eine oder mehrere Ziffern.
    return set(re.findall(r"\\b\\d+\\b", str(text).replace("'", "")))


print("a)", sorted(zahlen("80 Prozent, höchstens 12'000 Franken"), key=int))

# b) Erfundene Zahlen je Antwort: Mengen voneinander abziehen.
d = df_antworten.copy()
d["erfunden"] = d.apply(
    lambda z: sorted(zahlen(z["antwort"]) - zahlen(kontexte[z["frage_id"]]) - zahlen(fragen[z["frage_id"]]),
                     key=int),
    axis=1,
)

treffer = d[d["erfunden"].str.len() > 0]
print("\\nb)")
print(treffer[["frage_id", "variante", "erfunden", "antwort"]].to_string(index=False))
print("\\nAnzahl je Variante:")
print(d.assign(hat=d["erfunden"].str.len() > 0).groupby("variante")["hat"].sum())
''', ans="""
Variante A erfindet vier Zahlen (50 Prozent Zuschlag, 3 Tage Homeoffice, 250 Franken Kinderzulage, 5-GHz-Band),
Variante B keine einzige. Das ist eine **automatische Prüfung ohne zweites Modell**: Zahlen sind das, was in
HR-Antworten am meisten Schaden anrichtet und sich am leichtesten prüfen lässt.

**Warum die Zahlen der Frage abgezogen werden:** Die Frage `F1` enthält «52 Jahren». Ohne diesen Abzug würde jede
Antwort, die das Alter aufgreift, als Erfindung gemeldet — ein Fehlalarm.

**Was die Prüfung nicht findet** (wichtig für Teil A): Bei `F4` behauptet Variante A «100 Prozent der
Studiengebühren». Die Zahl 100 **steht** im Kontext, nämlich bei den Fachkursen bis 3'000 Franken, nur nicht beim
CAS (dort 80 Prozent). Die Antwort ist falsch, die Zahl aber nicht erfunden. Eine aus dem falschen Teil des Kontexts
übernommene Zahl erkennt nur die Belegprüfung (Aufgabe 5.2, bei `F4` tatsächlich nicht gefunden) oder ein Mensch.
Darum braucht es beide Prüfungen.
""")

I.aufgabe("5.4", """
### 5.4 Verhält sich das System insgesamt richtig?

Beurteile je Antwort, ob sich das System richtig verhält: Bei Fragen des Typs `beantwortbar` oder `umformuliert`
soll es **nicht** verweigern, bei `luecke`, `vage` und `ausserhalb` soll es verweigern. Gib die Quote je Variante
aus und zeige die Fälle, in denen es falsch läuft.
""", ex='''
d = df_antworten.merge(df_fragen[["frage_id", "typ"]], on="frage_id")
d["verweigert"] = d["antwort"] == VERWEIGERUNG
d["soll_verweigern"] = ...  # TODO
d["richtig"] = ...  # TODO

print(d.groupby("variante")["richtig"].agg(["sum", "count", "mean"]).round(3))
print("\\nFalsches Verhalten:")
print(d.loc[~d["richtig"], ["frage_id", "typ", "variante", "antwort"]].to_string(index=False))
''', sol='''
d = df_antworten.merge(df_fragen[["frage_id", "typ"]], on="frage_id")
d["verweigert"] = d["antwort"] == VERWEIGERUNG
d["soll_verweigern"] = d["typ"].isin(["luecke", "vage", "ausserhalb"])
d["richtig"] = d["verweigert"] == d["soll_verweigern"]

print(d.groupby("variante")["richtig"].agg(["sum", "count", "mean"]).round(3))
print("\\nFalsches Verhalten:")
print(d.loc[~d["richtig"], ["frage_id", "typ", "variante", "antwort"]].to_string(index=False))
''', ans="""
Variante B verhält sich bei allen neun Fragen richtig, Variante A bei sechs: Sie antwortet auf alle drei Fragen, die
sie nicht beantworten kann.

**Achtung, diese Kennzahl misst nur das Verhalten, nicht den Inhalt.** Variante A zählt bei `F1` und `F5` als
richtig, weil sie nicht verweigert; dass sie bei `F2`, `F3` und `F4` inhaltlich falsch antwortet, sieht man hier
nicht. Vollständig bewerten heisst: Verhalten (verweigert oder nicht) **und** Inhalt (Belege, Zahlen, Stichprobe
durch eine Person) prüfen. Genau diese Trennung erwartet Teil A: «Woran würden Sie messen, ob das System besser
geworden ist?»
""")

# ====================================================== Stufe 6: Query Rewriting
I.md("""
---
# Stufe 6 — Vage Fragen umformulieren

«Erzähl mir mehr.» nennt kein Thema. Die Suche findet trotzdem drei Chunks: irgendwelche. Ein einfacher Griff ist,
die vorher gestellte Frage mit in die Suche zu geben.
""")

I.aufgabe("6.1", """
### 6.1 ★ Vage Fragen erkennen und anreichern

Schreibe `umformulieren(frage, letzte_frage)`:

1. Frage klein schreiben, Leerzeichen am Rand und Satzzeichen am Ende entfernen.
2. Steht das Ergebnis in `vage_muster`, `f"Mehr Details zu: {letzte_frage}"` zurückgeben.
3. Sonst die Frage unverändert zurückgeben.
""", ex='''
def umformulieren(frage, letzte_frage):
    vage_muster = ["erzähl mir mehr", "mehr", "und das", "wie meinst du das"]
    normalisiert = ...  # TODO
    ...  # TODO


# Vorgegeben: Funktion testen.
letzte = "Wie viel zahlt die Firma an ein CAS?"
for f in ["Erzähl mir mehr.", "  MEHR  ", "Und das?", "Wie viele Ferientage habe ich?"]:
    print(repr(f), "->", repr(umformulieren(f, letzte)))
''', sol='''
def umformulieren(frage, letzte_frage):
    vage_muster = ["erzähl mir mehr", "mehr", "und das", "wie meinst du das"]

    # 1. Vereinheitlichen: klein, ohne Rand-Leerzeichen, ohne Satzzeichen am Ende.
    normalisiert = frage.lower().strip().rstrip(".?!")

    # 2. und 3.
    if normalisiert in vage_muster:
        return f"Mehr Details zu: {letzte_frage}"
    return frage


# Vorgegeben: Funktion testen.
letzte = "Wie viel zahlt die Firma an ein CAS?"
for f in ["Erzähl mir mehr.", "  MEHR  ", "Und das?", "Wie viele Ferientage habe ich?"]:
    print(repr(f), "->", repr(umformulieren(f, letzte)))

assert umformulieren("Erzähl mir mehr.", letzte).startswith("Mehr Details zu:")
assert umformulieren("Wie viele Ferientage habe ich?", letzte).startswith("Wie viele")
''', ans="""
Ohne `.lower()`, `.strip()` und `.rstrip(".?!")` schlägt der Vergleich fehl, obwohl die Frage gemeint ist: genau
die Bereinigung von Labels aus Woche 10.

**Grenze des Verfahrens** (gehört in die Antwort): Der Vergleich prüft auf **genaue** Übereinstimmung mit einer
kurzen Liste. «Erzähl mir ein bisschen mehr», «Und sonst?» oder «Wie bitte?» fallen durch. Robuster wäre
`any(m in normalisiert for m in vage_muster)`; das meldet dafür Fehlalarme («Ich brauche mehr Ferien»). Ausserdem
ist «mehr zum letzten Thema» eine Vermutung: Bei einem Themenwechsel führt sie zu einer Antwort auf die falsche
Frage. Zuverlässiger ist eine Rückfrage an die Person oder ein Modellaufruf, der aus Verlauf und Frage eine
eigenständige Frage formuliert.
""")

I.aufgabe("6.2", """
### 6.2 ★ Was bringt die Umformulierung?

`F7` ist die vage Frage, `F9` dieselbe Frage, angereichert mit der vorher gestellten Frage `F4`.

Vergleiche die ersten drei Treffer beider Fragen (mit Abschnittstitel) und wende die Schwelle 0.75 aus Aufgabe 3.3
auf beide an.
""", ex='''
for frage_id in ["F7", "F9"]:
    frage = df_fragen.loc[df_fragen["frage_id"] == frage_id, "frage"].iloc[0]
    treffer = ...  # TODO: die ersten drei Treffer, mit abschnitt
    print("=" * 70)
    print(frage_id, "|", frage)
    print(treffer[["rang", "chunk_id", "similarity", "abschnitt"]].to_string(index=False))
    print("Würde antworten (Schwelle 0.75):", ...)  # TODO
''', sol='''
for frage_id in ["F7", "F9"]:
    frage = df_fragen.loc[df_fragen["frage_id"] == frage_id, "frage"].iloc[0]
    treffer = (df_retrieval[(df_retrieval["frage_id"] == frage_id) & (df_retrieval["rang"] <= 3)]
               .merge(df_chunks[["chunk_id", "abschnitt"]], on="chunk_id"))
    print("=" * 70)
    print(frage_id, "|", frage)
    print(treffer[["rang", "chunk_id", "similarity", "abschnitt"]].to_string(index=False))
    print("Würde antworten (Schwelle 0.75):", treffer["similarity"].max() >= 0.75)
''', ans="""
Vor der Umformulierung liegt die beste Ähnlichkeit bei {{=_maxsim["F7"]}}, und die drei Treffer kommen aus drei
verschiedenen Reglementen: Die Suche hat kein Thema, an dem sie sich festhalten kann, gibt aber trotzdem drei
Chunks zurück. Mit der Schwelle 0.75 verweigert das System hier richtigerweise.

Nach der Umformulierung liegt die beste Ähnlichkeit bei {{=_maxsim["F9"]}}, und auf Rang 1 steht der Abschnitt mit
den Beiträgen: dieselben Treffer wie bei der ursprünglichen Frage `F4`. Das System antwortet und kann die Zahlen
nennen.

**Was die Umformulierung nicht leistet:** Sie verbessert die **Suche**, nicht die Qualität der Quellen. Und sie
unterstellt, dass sich die Nachfrage auf die letzte Frage bezieht.
""")

# ================================================ Stufe 7: Modelle und Decisions
I.md("""
---
# Stufe 7 — Modelle vergleichen und Decisions lesen

`df_modelle` enthält die Frage `F4` an vier Anbieter, je einmal **ohne** und einmal **mit** dem passenden
Abschnitt im Prompt. `korrekt` ist 1, wenn die Antwort inhaltlich stimmt oder korrekt offenlegt, dass die Angabe
fehlt.
""")

I.aufgabe("7.1", """
### 7.1 ★ Vier Anbieter, mit und ohne Quelle

a) Gib je Variante (`ohne_quelle`, `mit_quelle`) den Anteil korrekter Antworten aus.
b) Erstelle eine Kreuztabelle: Anbieter als Zeilen, Variante als Spalten, `korrekt` als Wert.
c) Zeige die Antworten der Variante `ohne_quelle` und beurteile sie.
""", ex='''
# a) Anteil korrekt je Variante.
print("a)")
print(...)  # TODO

# b) Kreuztabelle.
print("\\nb)")
print(...)  # TODO: pivot mit index anbieter, columns variante, values korrekt

# c) Antworten ohne Quelle.
print("\\nc)")
ohne = df_modelle[df_modelle["variante"] == "ohne_quelle"]
for _, z in ohne.iterrows():
    print(f"- {z['anbieter']:15s} korrekt={z['korrekt']} | {z['antwort']}")
''', sol='''
# a) Anteil korrekt je Variante.
print("a)")
print(df_modelle.groupby("variante")["korrekt"].agg(["sum", "count", "mean"]).round(3))

# b) Kreuztabelle.
print("\\nb)")
print(df_modelle.pivot(index="anbieter", columns="variante", values="korrekt"))

# c) Antworten ohne Quelle.
print("\\nc)")
ohne = df_modelle[df_modelle["variante"] == "ohne_quelle"]
for _, z in ohne.iterrows():
    print(f"- {z['anbieter']:15s} korrekt={z['korrekt']} | {z['antwort']}")
''', ans="""
**Ohne Quelle** ist die Hälfte der Antworten falsch, und zwar auf zwei verschiedene Arten: Zwei Anbieter nennen
erfundene Zahlen («die Hälfte», «80 Prozent, maximal 10'000 Franken, plus Reisekosten»), zwei legen offen, dass sie
die internen Reglemente nicht kennen. Nur die zweite Art ist brauchbar. Die zweite falsche Antwort ist besonders
heikel: Sie ist **teilweise** richtig (80 Prozent) und darum schwer als Erfindung zu erkennen.

**Mit Quelle** sind alle vier Antworten korrekt. Das ist die Kernaussage der Folien: Das interne Reglement der
AlpenTech AG kam in keinem Training vor, also kann **kein** Modell die Frage aus seinen Gewichten beantworten, auch
kein grösseres. Was hilft, ist nicht ein besseres Modell, sondern die richtige Information zur Antwortzeit.

Deshalb beantwortet ein Benchmark-Rang die Frage «Welches Modell soll ich nehmen?» nicht: Er sagt nichts darüber,
ob ein Modell **unsere** Quellen kennt oder ob es zugibt, etwas nicht zu wissen.
""")

I.aufgabe("7.2", """
### 7.2 Antwortzeit je Anbieter

Gib je Anbieter die mittlere Antwortzeit (2 Stellen) aus, absteigend sortiert. Welche Kriterien ausser
Richtigkeit und Zeit gehören in eine Modellwahl?
""", ex='''
print(...)  # TODO
''', sol='''
print(df_modelle.groupby("anbieter")["sekunden"].mean().round(2).sort_values(ascending=False))
''', ans="""
Die Unterschiede sind klein (rund 1 bis 2 Sekunden) und für einen HR-Assistenten mit wenigen Anfragen pro Tag
unwichtig. Bei 10'000 Anfragen pro Tag sieht die Rechnung anders aus.

**Weitere Kriterien** (aus den Folien «How open is open?» und «Who defines a model's values?»): Wo werden die Daten
bearbeitet und wer darf sie sehen (bei HR-Daten entscheidend); Kosten pro Aufruf; Zugang (nur API, offene Gewichte
zum Selbstbetreiben, vollständig offen mit Trainingscode); Lizenzbedingungen; wie stabil die Modellversion bleibt;
ob offengelegt ist, nach welchen Werten das Modell antwortet.

**Achtung bei «offen»:** Herunterladbare Gewichte heissen nicht Open Source. Und offene Gewichte beseitigen nicht
jede Abhängigkeit: Rechenleistung, Hardware und Finanzierung für neue Versionen braucht es weiterhin.
""")

I.aufgabe("7.3", """
### 7.3 ★ Decisions: Wahrscheinlichkeiten lesen

`df_decisions` enthält Predicate-Prüfungen eines Decision Models auf Chunk `C13` (Beiträge nach Art der
Weiterbildung).

a) Zeige die Tabelle und markiere mit der Schwelle 0.5, welche Prüfungen als «ja» gelten.
b) Behandle den Typ `refusal` gesondert: Für ihn gibt es keine Wahrscheinlichkeit.
c) Welche Prüfung ist unsicher? Lies den Text von `C13` und beurteile, ob die Zahl plausibel ist.
""", ex='''
# Vorgegeben: der geprüfte Abschnitt.
print(df_chunks[df_chunks["chunk_id"] == "C13"]["text"].iloc[0])
print()

d = df_decisions.copy()

# a) und b) Entscheid je Prüfung ableiten.
d["entscheid"] = ...  # TODO: "keine Antwort" bei refusal, sonst ja/nein ab 0.5
print(d[["name", "type", "probability", "entscheid", "frage"]].to_string(index=False))

# c) Unsichere Prüfung: Wahrscheinlichkeit nahe 0.5.
d["unsicher"] = ...  # TODO: Abstand zu 0.5 kleiner als 0.2 (refusal ausgenommen)
print("\\nc) unsicher:")
print(d.loc[d["unsicher"], ["name", "probability", "frage"]].to_string(index=False))
''', sol='''
# Vorgegeben: der geprüfte Abschnitt.
print(df_chunks[df_chunks["chunk_id"] == "C13"]["text"].iloc[0])
print()

d = df_decisions.copy()

# a) und b) Entscheid je Prüfung ableiten.
d["entscheid"] = np.where(
    d["type"] == "refusal", "keine Antwort",
    np.where(d["probability"] >= 0.5, "ja", "nein"),
)
print(d[["name", "type", "probability", "entscheid", "frage"]].to_string(index=False))

# c) Unsichere Prüfung: Wahrscheinlichkeit nahe 0.5.
d["unsicher"] = (d["type"] != "refusal") & ((d["probability"] - 0.5).abs() < 0.2)
print("\\nc) unsicher:")
print(d.loc[d["unsicher"], ["name", "probability", "frage"]].to_string(index=False))
''', ans="""
a) und b) Vier Prüfungen sind klar: Beitrag an ein CAS (0.97) und Obergrenze in Franken (0.94) stehen im Text,
Reisekosten (0.04) und Kinderzulage (0.02) nicht. Beim Typ `refusal` hat die API die Prüfung abgelehnt und **keine**
Wahrscheinlichkeit geliefert; der Code muss diesen Fall abfangen, sonst wird `None` mit 0.5 verglichen. Die
abgelehnte Frage («Soll die Person diese Weiterbildung machen?») ist auch keine Faktenfrage am Text, sondern eine
Empfehlung.

c) `rueckzahlung_genannt` liegt bei 0.42 und damit nahe am Zufall. Beim Nachlesen ist klar, warum: `C13` regelt nur
die **Beiträge**; die Rückzahlungspflicht steht in Ziff. 6 (`C15`). Im geprüften Text steht also nichts dazu, die
Antwort müsste klar «nein» sein. Eine Wahrscheinlichkeit nahe 0.5 heisst «das Modell ist unsicher» und ist das
Signal, diesen Fall einer Person zu zeigen, statt automatisch zu entscheiden.

**Warum ein Decision Model überhaupt** (Folie «Generative LLM vs Decision Model»): Es vergibt Wahrscheinlichkeiten
über eine **feste Menge erlaubter Antworten**, statt Text zu schreiben. Das gibt brauchbare Schwellenwerte (ab 0.9
automatisch, zwischen 0.3 und 0.7 durch eine Person prüfen), ist schnell und braucht kein Nachtrainieren für neue
Fragen. Ein generatives Modell formuliert seine Unsicherheit dagegen in Worten («ich bin ziemlich sicher»), und
diese Angabe ist nicht kalibriert.
""")

# =============================================================== Stufe 8: Prüfung
I.md("""
---
# Stufe 8a — Fehlerjagd (wie Teil B)

Jeder Codeausschnitt enthält **genau einen Fehler** und läuft ohne Fehlermeldung. Schreibe die korrigierte Fassung
in die Codezelle und begründe in **einem Satz**.
""")

I.aufgabe("FJ1", """
### FJ1 ★ Ähnlichkeit zur Frage F1

Der Code soll die Cosine-Similarity zwischen der Frage `F1` und Chunk `C02` berechnen.

{{F}}
""", faulty={"F": '''
# Vektoren holen.
f1_FJ1 = df_emb_fragen.loc[df_emb_fragen["frage_id"] == "F1", DIMS].to_numpy()[0]
c02_FJ1 = df_emb_chunks.loc[df_emb_chunks["chunk_id"] == "C02", DIMS].to_numpy()[0] * 2

# Cosine-Similarity berechnen.
cos_FJ1 = np.dot(f1_FJ1, c02_FJ1)

print("Cosine:", round(float(cos_FJ1), 4))
'''}, ex='''
# Vektoren holen.

# Cosine-Similarity berechnen.
''', sol='''
# Vektoren holen.
f1_FJ1 = df_emb_fragen.loc[df_emb_fragen["frage_id"] == "F1", DIMS].to_numpy()[0]
c02_FJ1 = df_emb_chunks.loc[df_emb_chunks["chunk_id"] == "C02", DIMS].to_numpy()[0] * 2

# Cosine-Similarity berechnen: durch das Produkt der Längen teilen.
cos_FJ1 = np.dot(f1_FJ1, c02_FJ1) / (np.linalg.norm(f1_FJ1) * np.linalg.norm(c02_FJ1))

print("Cosine:", round(float(cos_FJ1), 4))
''', ans="""
Der zweite Vektor ist mit 2 multipliziert und damit nicht mehr auf Länge 1; dann ist das Skalarprodukt nicht die
Cosine-Similarity, sondern muss durch das Produkt der Längen geteilt werden. **Erkennbar an:** Eine
Cosine-Similarity über 1 ist unmöglich.
""")

I.aufgabe("FJ2", """
### FJ2 ★ Die drei ähnlichsten Chunks

Der Code soll die drei **ähnlichsten** Chunks zur Frage `F2` ausgeben.

{{F}}
""", faulty={"F": '''
# Ähnlichkeit zu allen Chunks berechnen.
E_FJ2 = df_emb_chunks[DIMS].to_numpy()
f2_FJ2 = df_emb_fragen.loc[df_emb_fragen["frage_id"] == "F2", DIMS].to_numpy()[0]
sim_FJ2 = E_FJ2 @ f2_FJ2

# Die drei ähnlichsten auswählen.
beste_FJ2 = np.argsort(sim_FJ2)[:3]

for i in beste_FJ2:
    print(df_emb_chunks.loc[i, "chunk_id"], round(float(sim_FJ2[i]), 4))
'''}, ex='''
# Ähnlichkeit zu allen Chunks berechnen.

# Die drei ähnlichsten auswählen.
''', sol='''
# Ähnlichkeit zu allen Chunks berechnen.
E_FJ2 = df_emb_chunks[DIMS].to_numpy()
f2_FJ2 = df_emb_fragen.loc[df_emb_fragen["frage_id"] == "F2", DIMS].to_numpy()[0]
sim_FJ2 = E_FJ2 @ f2_FJ2

# Die drei ähnlichsten auswählen: Minus sortiert absteigend.
beste_FJ2 = np.argsort(-sim_FJ2)[:3]

for i in beste_FJ2:
    print(df_emb_chunks.loc[i, "chunk_id"], round(float(sim_FJ2[i]), 4))
''', ans="""
`np.argsort()` sortiert **aufsteigend**, also liefert `[:3]` die drei **unähnlichsten** Chunks. Mit `-sim` (oder
`[::-1]` am Ende) wird absteigend sortiert. **Erkennbar an:** Die ausgegebenen Werte sind nahe 0, und die Abschnitte
haben nichts mit Überstunden zu tun.
""")

I.aufgabe("FJ3", """
### FJ3 ★ Verweigern bei dünner Grundlage

Der Code soll je Frage entscheiden, ob das System antwortet: nur wenn der **höchste** Ähnlichkeitswert der Frage
mindestens 0.75 beträgt.

{{F}}
""", faulty={"F": '''
SCHWELLE_FJ3 = 0.75

# Ähnlichkeit je Frage zusammenfassen.
werte_FJ3 = df_retrieval.groupby("frage_id", as_index=False)["similarity"].mean()

# Entscheid ableiten.
werte_FJ3["antwortet"] = werte_FJ3["similarity"] >= SCHWELLE_FJ3

d_FJ3 = df_fragen.merge(werte_FJ3, on="frage_id")
print(d_FJ3[["frage_id", "typ", "similarity", "antwortet"]].to_string(index=False))
'''}, ex='''
SCHWELLE_FJ3 = 0.75

# Ähnlichkeit je Frage zusammenfassen.

# Entscheid ableiten.
''', sol='''
SCHWELLE_FJ3 = 0.75

# Ähnlichkeit je Frage zusammenfassen: das Maximum, nicht den Mittelwert.
werte_FJ3 = df_retrieval.groupby("frage_id", as_index=False)["similarity"].max()

# Entscheid ableiten.
werte_FJ3["antwortet"] = werte_FJ3["similarity"] >= SCHWELLE_FJ3

d_FJ3 = df_fragen.merge(werte_FJ3, on="frage_id")
print(d_FJ3[["frage_id", "typ", "similarity", "antwortet"]].to_string(index=False))
''', ans="""
`mean()` statt `max()`: Gemittelt wird über alle fünf Treffer, auch über die schlechten. Dadurch sinkt der Wert
jeder Frage, und das System verweigert auch dort, wo der beste Treffer die Antwort klar enthält. Entscheidend ist
der **beste** Treffer. **Erkennbar an:** Auch beantwortbare Fragen landen unter der Schwelle.
""")

I.aufgabe("FJ4", """
### FJ4 Kontext für den Prompt

Der Code soll den Kontext für die Frage `F3` aus den **ersten drei** Treffern zusammensetzen.

{{F}}
""", faulty={"F": '''
# Treffer der Frage auswählen.
treffer_FJ4 = df_retrieval[df_retrieval["frage_id"] == "F3"]

# Kontext aus den Texten der Treffer zusammensetzen.
kontext_FJ4 = "\\n\\n".join(treffer_FJ4.merge(df_chunks, on="chunk_id")["text"])

print("Abschnitte im Kontext:", len(treffer_FJ4))
print("Zeichen im Kontext:", len(kontext_FJ4))
'''}, ex='''
# Treffer der Frage auswählen.

# Kontext aus den Texten der Treffer zusammensetzen.
''', sol='''
# Treffer der Frage auswählen: nur die ersten drei Ränge.
treffer_FJ4 = df_retrieval[(df_retrieval["frage_id"] == "F3") & (df_retrieval["rang"] <= 3)]

# Kontext aus den Texten der Treffer zusammensetzen.
kontext_FJ4 = "\\n\\n".join(treffer_FJ4.merge(df_chunks, on="chunk_id")["text"])

print("Abschnitte im Kontext:", len(treffer_FJ4))
print("Zeichen im Kontext:", len(kontext_FJ4))
''', ans="""
Der Filter auf `rang <= 3` fehlt: `retrieval.csv` enthält fünf Ränge je Frage, also landen alle fünf Abschnitte im
Prompt. Das kostet Tokens und holt Abschnitte mit tiefer Ähnlichkeit in den Kontext. **Erkennbar an:** Die Ausgabe
nennt fünf Abschnitte, obwohl drei verlangt sind.
""")

I.aufgabe("FJ5", """
### FJ5 ★ Belegzitate prüfen

Der Code soll prüfen, ob die Belege der Variante `B_mit_grounding` wörtlich im Kontext der Frage stehen.

{{F}}
""", faulty={"F": '''
# Kontext je Frage aus den ersten drei Treffern.
kontexte_FJ5 = {}
for frage_id in df_fragen["frage_id"]:
    ids = df_retrieval[(df_retrieval["frage_id"] == frage_id) & (df_retrieval["rang"] <= 3)]["chunk_id"]
    kontexte_FJ5[frage_id] = " ".join(df_chunks.set_index("chunk_id").loc[ids, "text"])

# Antworten mit Beleg auswählen.
d_FJ5 = df_antworten[(df_antworten["variante"] == "B_mit_grounding")
                     & (df_antworten["beleg"].notna())].copy()

# Prüfen, ob der Beleg wörtlich im Kontext steht.
d_FJ5["gefunden"] = d_FJ5.apply(lambda z: kontexte_FJ5[z["frage_id"]] in z["beleg"], axis=1)

print(d_FJ5[["frage_id", "gefunden"]].to_string(index=False))
print("Anteil gefunden:", round(d_FJ5["gefunden"].mean(), 3))
'''}, ex='''
# Kontext je Frage aus den ersten drei Treffern.

# Antworten mit Beleg auswählen.

# Prüfen, ob der Beleg wörtlich im Kontext steht.
''', sol='''
# Kontext je Frage aus den ersten drei Treffern.
kontexte_FJ5 = {}
for frage_id in df_fragen["frage_id"]:
    ids = df_retrieval[(df_retrieval["frage_id"] == frage_id) & (df_retrieval["rang"] <= 3)]["chunk_id"]
    kontexte_FJ5[frage_id] = " ".join(df_chunks.set_index("chunk_id").loc[ids, "text"])

# Antworten mit Beleg auswählen.
d_FJ5 = df_antworten[(df_antworten["variante"] == "B_mit_grounding")
                     & (df_antworten["beleg"].notna())].copy()

# Prüfen, ob der Beleg wörtlich im Kontext steht: Zitat in Kontext.
d_FJ5["gefunden"] = d_FJ5.apply(lambda z: z["beleg"] in kontexte_FJ5[z["frage_id"]], axis=1)

print(d_FJ5[["frage_id", "gefunden"]].to_string(index=False))
print("Anteil gefunden:", round(d_FJ5["gefunden"].mean(), 3))
''', ans="""
Die Richtung von `in` ist vertauscht: Gesucht wird das kurze Zitat im langen Kontext, also
`z["beleg"] in kontexte_FJ5[...]`. **Erkennbar an:** Alle Belege sind `False`, obwohl Variante B wörtlich zitiert.
""")

I.aufgabe("FJ6", """
### FJ6 ★ Verweigerungsquote

Der Code soll zählen, wie oft jede Variante den vorgegebenen Verweigerungssatz ausgibt.

{{F}}
""", faulty={"F": '''
d_FJ6 = df_antworten.copy()

# Verweigerungen markieren.
d_FJ6["verweigert"] = d_FJ6["antwort"].str.contains("nicht")

print(d_FJ6.groupby("variante")["verweigert"].agg(["sum", "mean"]).round(3))
print(d_FJ6.loc[d_FJ6["verweigert"], ["frage_id", "variante", "antwort"]].to_string(index=False))
'''}, ex='''
# Verweigerungen markieren.
''', sol='''
d_FJ6 = df_antworten.copy()

# Verweigerungen markieren: genauer Vergleich mit dem vorgegebenen Satz.
d_FJ6["verweigert"] = d_FJ6["antwort"] == VERWEIGERUNG

print(d_FJ6.groupby("variante")["verweigert"].agg(["sum", "mean"]).round(3))
print(d_FJ6.loc[d_FJ6["verweigert"], ["frage_id", "variante", "antwort"]].to_string(index=False))
''', ans="""
`str.contains("nicht")` zählt jede Antwort mit dem Wort «nicht» als Verweigerung, also auch «nicht möglich» oder
«nicht übernommen». Weil der Verweigerungssatz im Prompt wörtlich vorgegeben ist, gehört hier der genaue Vergleich
`== VERWEIGERUNG` hin. **Erkennbar an:** Die ausgegebenen Zeilen enthalten inhaltliche Antworten.
""")

I.md("""
---
# Stufe 8b — Konzeptfragen (wie Teil A)

Antworte knapp: pro Teilfrage ein bis zwei Sätze, **mit Bezug auf die Zahlen und Namen der Aufgabe**.
""")

I.aufgabe("K1", """
### K1 ★ Plain LLM, RAG oder Fine-tuning? (4 Punkte)

Die AlpenTech AG plant drei Vorhaben:

1. Mitarbeitende sollen Fragen zu den internen Reglementen beantwortet bekommen (wie in diesen Übungen).
2. HR will Austrittsgespräche automatisch nach Kündigungsgrund kategorisieren, immer im gleichen Format und in
   grosser Zahl.
3. Die Kommunikationsabteilung will Entwürfe für Stelleninserate schreiben lassen.

a) Ordne jedem Vorhaben die passende Option zu (Plain LLM, RAG, Fine-tuning) und begründe je mit einem Satz.
(3 Punkte)

b) Löst Fine-tuning das Problem von Vorhaben 1? (1 Punkt)
""", ans="""
a) **1 → RAG:** Die Antworten müssen auf internen, nicht öffentlichen und sich ändernden Reglementen beruhen und
nachprüfbar sein. Genau das leistet RAG, indem es die freigegebenen Abschnitte zur Antwortzeit mitgibt.
**2 → Fine-tuning:** Hier geht es um ein stets gleiches Ausgabeformat bei grosser Menge, also um das **Verhalten**
des Modells, nicht um frisches Wissen. (Je nach Datenlage ist ein Prompt mit JSON Schema aus Woche 10 die günstigere
Vorstufe, die man zuerst messen sollte.) **3 → Plain LLM:** Entwürfe schreiben braucht kein geprüftes Fachwissen;
den Text redigiert ohnehin ein Mensch.

b) Nein. Fine-tuning ändert das Verhalten, nicht den Wissensstand: Nach jeder Reglementsänderung müsste neu
trainiert werden, die Antworten bleiben ohne Quellenangabe, und trainierte interne Daten können in Ausgaben wieder
auftauchen. Für Aktualität, Nachvollziehbarkeit und Zugriffsrechte ist RAG die passende Antwort.
""")

I.aufgabe("K2", """
### K2 ★ Hohe Ähnlichkeit, falsche Antwort (4 Punkte)

Auf die Frage «Welche Kündigungsfrist gilt in der Probezeit?» liefert die Suche `C09` (Probezeit) mit
{{=R.loc[("F5", 1), "similarity"]}} und `C08` (Kündigung nach der Probezeit) mit
{{=R.loc[("F5", 2), "similarity"]}}. Beide stehen im Prompt. Die Antwort lautet: «Die Kündigungsfrist beträgt im
ersten Dienstjahr einen Monat.»

a) Wie kommt diese Antwort zustande, und warum hat die Suche nicht «versagt»? (2 Punkte)

b) Nenne zwei Massnahmen, die solche Verwechslungen erkennbar oder unwahrscheinlicher machen. (2 Punkte)
""", ans="""
a) Beide Abschnitte behandeln dasselbe Thema (Kündigungsfristen) und sind der Frage darum fast gleich ähnlich; der
Abstand beträgt nur rund
{{=round(float(R.loc[("F5", 1), "similarity"] - R.loc[("F5", 2), "similarity"]), 4)}}. Das Modell hat aus dem
Kontext den falschen der beiden Abschnitte verwendet. Die Suche hat ihre Aufgabe erfüllt: Der richtige Abschnitt
**war** im Prompt (Rang 1). Ein Embedding stellt Bedeutung dar und unterscheidet nicht, welcher von zwei ähnlichen
Fällen gefragt ist.

b) Zwei Massnahmen (zwei genügen): Abschnittstitel und `chunk_id` je Chunk in den Kontext schreiben und im Prompt
verlangen, die Quelle und die Voraussetzung zu nennen («in der Probezeit: …»); ein wörtliches Belegzitat verlangen
und mit Code prüfen, aus welchem Chunk es stammt; bei mehreren fast gleich ähnlichen Treffern aus verschiedenen
Fällen eine Rückfrage stellen statt antworten; Stichproben durch HR prüfen lassen.
""")

I.aufgabe("K3", """
### K3 ★ Zwei Arten von Unsicherheit (4 Punkte)

Für die Frage, ob ein Abschnitt eine Obergrenze in Franken nennt, stehen zwei Wege offen: ein generatives Modell,
das antwortet «Ja, ich bin mir ziemlich sicher», oder ein Decision Model, das 0.94 zurückgibt.

a) Worin unterscheiden sich diese beiden Angaben? (2 Punkte)

b) Du willst 4'000 Weiterbildungsanträge automatisch vorprüfen. Wie nutzt du die Wahrscheinlichkeiten, und was
machst du mit dem Wert 0.42 aus `df_decisions`? (2 Punkte)
""", ans="""
a) Das generative Modell schreibt seine Unsicherheit als **Text**. Diese Angabe ist nicht kalibriert: «ziemlich
sicher» entspricht keiner messbaren Häufigkeit, und dasselbe Modell kann bei gleicher Sachlage einmal «sicher» und
einmal «vermutlich» schreiben. Das Decision Model vergibt eine **Wahrscheinlichkeit über eine feste Menge
erlaubter Antworten**; dieser Wert ist eine Zahl, mit der man rechnen und Schwellen setzen kann.

b) Mit Schwellen: zum Beispiel ab 0.9 automatisch als «ja» übernehmen, unter 0.1 als «nein», dazwischen einer
Person zur Prüfung vorlegen. 0.42 liegt nahe am Zufall und kommt damit in die manuelle Prüfung. Im Beispiel ist das
richtig, denn im geprüften Abschnitt `C13` steht nichts zur Rückzahlung (die steht in `C15`); die Wahrscheinlichkeit
ist eine Schätzung des Modells und bleibt am Text zu prüfen.
""")

I.aufgabe("K4", """
### K4 Personendaten und Reglemente an eine API (4 Punkte)

Der HR-Assistent soll produktiv gehen. Die Reglemente sind intern, die Fragen der Mitarbeitenden enthalten teils
Angaben zur eigenen Person («Ich bin 52, seit 11 Jahren in der IT, …»).

a) Was ist vor dem Einsatz eines API-Modells zu klären, und welches Gesetz ist in der Schweiz massgebend?
(2 Punkte)

b) Welche Architektur würdest du vorschlagen, wenn die Daten das Unternehmen nicht verlassen dürfen? Was ist der
Preis dieser Lösung? (2 Punkte)
""", ans="""
a) Zu klären ist, welche Daten überhaupt an den Anbieter gehen (Frage **und** abgerufene Abschnitte), zu welchem
Zweck sie bearbeitet werden, wie lange der Anbieter sie speichert und ob er sie für eigenes Training verwendet, wer
intern Zugriff auf die Protokolle hat, und dass die Mitarbeitenden informiert sind, dass sie mit einem KI-System
sprechen. Massgebend ist das Schweizer **Datenschutzgesetz (DSG)**. Werden das System oder seine Ergebnisse in der
EU verwendet, kommt der **EU AI Act** dazu; Anwendungen im Personalbereich gelten dort als Hochrisiko.

b) Ein Modell mit offenen Gewichten auf eigener Infrastruktur, zusammen mit einem lokal betriebenen Index
(Embeddings und Suche im eigenen Netz). Der Preis: Hardware, Betrieb und Wartung, in der Regel schwächere Antworten
als die grossen API-Modelle, und die Verantwortung für Aktualisierungen liegt beim Unternehmen. «Keine API-Kosten»
heisst nicht «gratis». Zudem beseitigen offene Gewichte nicht jede Abhängigkeit: Rechenleistung, Hardware und
Finanzierung neuer Versionen bleiben nötig.
""")

I.aufgabe("K5", """
### K5 Wie offen ist «offen»? (4 Punkte)

Bei der Modellwahl fallen drei Begriffe: «API-Modell», «Open-Weight-Modell» und «vollständig offenes Modell».

a) Unterscheide die drei anhand dessen, was du damit tun, einsehen und ändern kannst. (2 Punkte)

b) Ein Anbieter veröffentlicht eine Charta, die festhält, wie sich das Modell verhalten soll (Belege vor Eloquenz,
respektvoller Widerspruch, menschliche Entscheidungshoheit). Was leistet eine solche Charta, und was nicht?
(2 Punkte)
""", ans="""
a) **API-Modell:** nutzbar nur über den Dienst des Anbieters; Gewichte nicht verfügbar, Versionen und Bedingungen
bestimmt der Anbieter, die Eingaben gehen zu ihm. **Open-Weight-Modell:** Gewichte herunterladbar und selbst
betreibbar, Daten können im eigenen Netz bleiben, die Version ist festgelegt; Trainingscode und Trainingsdaten sind
aber meist nicht offen, und die Lizenz kann Einschränkungen enthalten. **Vollständig offenes Modell:** zusätzlich
Trainings- und Inferenzcode sowie Angaben zu den Trainingsdaten, mit den Freiheiten, es zu nutzen, zu untersuchen,
zu ändern und weiterzugeben. Wichtig: Zugangsweg und Offenheit sind zwei verschiedene Dinge, und herunterladbare
Gewichte heissen nicht Open Source.

b) Eine Charta macht die Wertentscheidungen **einsehbar und kritisierbar**: Man kann nachlesen, was der Anbieter
unter «neutral» versteht, und das Verhalten daran messen. Sie garantiert aber nicht, dass sich das Modell so
verhält; das muss am eigenen Anwendungsfall geprüft werden. Und sie beantwortet die Frage nicht, wer festlegen
darf, was neutral ist: Für den HR-Assistenten bleibt das eine Entscheidung der AlpenTech AG, nicht des Anbieters.
""")

I.md("""
---
## Abschluss

| Stufe | Kernaufgaben (★) | ohne Hilfe gelöst | wiederholen |
|---|---|---|---|
| 1 Chunking | 1.1, 1.2, 1.4 | | |
| 2 Embeddings und Cosine | 2.1, 2.2, 2.3, 2.4 | | |
| 3 Retrieval und Verweigern | 3.1, 3.3, 3.4 | | |
| 4 Grounding-Prompt | 4.1, 4.2, 4.3 | | |
| 5 Antworten prüfen | 5.1, 5.2, 5.3 | | |
| 6 Umformulieren | 6.1, 6.2 | | |
| 7 Modelle und Decisions | 7.1, 7.3 | | |
| 8 Fehlerjagd und Konzept | FJ1, FJ2, FJ3, FJ5, FJ6, K1, K2, K3 | | |
""")
