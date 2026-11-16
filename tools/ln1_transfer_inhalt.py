"""Inhalt von 00_LN1_Transfer: Aufgaben, Lösungen und Musterantworten.

Jede Aufgabe hat: id, md (Aufgabentext), ex (Code im Übungs-Notebook),
sol (Code im Lösungs-Notebook), optional ans (Musterantwort) und faulty
(fehlerhafter Code, dessen echte Ausgabe in den Aufgabentext eingesetzt wird).
"""

INHALT = []


def md(text):
    INHALT.append({"art": "md", "md": text.strip()})


def aufgabe(id, md, ex=None, sol=None, ans=None, faulty=None, exp=True):
    e = {"art": "aufgabe", "id": id, "md": md.strip(), "exp": exp}
    if ex is not None:
        e["ex"] = ex
    if sol is not None:
        e["sol"] = sol
    if ans is not None:
        e["ans"] = ans.strip()
    if faulty is not None:
        e["faulty"] = faulty
    INHALT.append(e)


SETUP = '''
# Benötigte Bibliotheken importieren.
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
)

# Den Datenordner vom aktuellen Arbeitsverzeichnis aus bestimmen.
DATA = Path.cwd() / "data"
if not DATA.exists():
    DATA = Path.cwd() / "00_LN1_Transfer" / "data"

# Alle Tabellen laden.
df = pd.read_csv(DATA / "kommentare.csv")
df_runs = pd.read_csv(DATA / "llm_runs.csv")
df_frei = pd.read_csv(DATA / "llm_freitext.csv")
df_ext = pd.read_csv(DATA / "llm_extraktion.csv")
df_modelle = pd.read_csv(DATA / "modellvergleich.csv")
df_fewshot = pd.read_csv(DATA / "fewshot.csv")
df_ann = pd.read_csv(DATA / "annotation.csv")

# Feste Werte: Prompt-Länge je Aufruf und Preise in USD pro 1 Million Tokens.
PROMPT_TOKENS = 185
PRICE_INPUT_PER_M = 0.10
PRICE_OUTPUT_PER_M = 0.50

# Zulässige Labels in fester Reihenfolge.
LABELS = ["positive", "negative", "mixed"]

# Umfang der Tabellen anzeigen.
for name, tabelle in [("df", df), ("df_runs", df_runs), ("df_frei", df_frei),
                      ("df_ext", df_ext), ("df_modelle", df_modelle),
                      ("df_fewshot", df_fewshot), ("df_ann", df_ann)]:
    print(f"{name:11s}", tabelle.shape)
'''.strip()

# =============================================================================
INHALT.append({"art": "titel", "md": """
# 00 · LN1-Transfer: Was du aus dem LN1 für das LN2 wieder brauchst{{ZUSATZ}}

Dieses Notebook wiederholt genau die Werkzeuge aus dem LN1, die im LN2 (Block III, Foundation Models) wieder
vorkommen. Im LN2 wird im Notebook **kein Modell aufgerufen**: Die Antworten eines Language Models liegen als
Dateien vor, und du wertest sie mit Python und pandas aus. Dafür brauchst du aus dem LN1:

| Stufe | Thema | Aus LN1 | Wozu im LN2 |
|---|---|---|---|
| 1 | Python-Bausteine: Text, Dictionary, JSON, `try`/`except` | Übungen 07, 08 | Antworten eines Modells sind JSON; Labels sind Text |
| 2 | pandas: `map`, vergleichen, `groupby`, `merge`, `pivot` | AP02 | Labels vergleichen, Durchläufe nebeneinander stellen |
| 3 | JSON → Tabelle, fehlende Werte | AP02 (reviews.json) | extrahierte Aspekte und Belegzitate prüfen |
| 4 | Regex | AP02 | Zahlen und Labels aus freiem Text holen, einfache Baseline |
| 5 | Rechnen mit Einheiten, Mittelwert und Median | AP01/AP02 | Tokens, Kosten, Antwortzeiten |
| 6 | Güte einer Klassifikation | AP03 | Accuracy, Confusion Matrix, Kappa, Test Set |
| 7 | Fehlerjagd | Teil B | wie Teil B im LN2 |
| 8 | Konzeptfragen | Teil A | wie Teil A im LN2 |

**So arbeitest du:** Aufgaben mit ★ sind das Kernprogramm (ca. 2.5 Stunden). Erst selbst lösen, dann die
«Kontrolle» aufklappen, erst danach ins Lösungs-Notebook schauen. Die Theorie dazu steht im Projektdokument
**«LN2 – Theorie 0: Transfer aus LN1»**, die Kapitelnummern dort entsprechen den Stufen hier.
"""})

md("""
## Hinweise zu den Daten

Die fiktive **AlpenTech AG** hat in der Mitarbeitendenumfrage 2026 Freitext-Kommentare gesammelt. HR möchte jeden
Kommentar automatisch nach seiner Stimmung einordnen: `positive`, `negative` oder `mixed` (deutliches Lob **und**
deutliche Kritik). **Alle Daten und Modellausgaben sind synthetisch (simuliert).**

| Datei | DataFrame | Inhalt |
|---|---|---|
| `kommentare.csv` | `df` | 240 Kommentare mit `kommentar_id`, `abteilung`, `datum`, `zufriedenheit` (Skala 1–5, von der Person angekreuzt), `text`, `n_tokens` (Anzahl Tokens des Texts), `gold_label` (korrektes Label für die Stimmung des **Texts**) und `datensatz` (`dev` oder `test`) |
| `llm_runs.csv` | `df_runs` | Labels von `gpt-6-luna` mit dem präzisen Prompt (JSON Schema). Jeder Kommentar wurde dreimal klassifiziert: `run` 1–3. Bei einigen Kommentaren kam keine Antwort zurück. |
| `llm_freitext.csv` | `df_frei` | Antworten eines einfachen Prompts **ohne** JSON Schema: freier Text in der Spalte `antwort` |
| `llm_extraktion.csv` | `df_ext` | 40 Kommentare: Antwort des Modells als JSON-Text (`antwort_json`) mit `sentiment`, `aspekte` (Liste mit `aspekt`, `polaritaet`, `beleg`) und `wartezeit_tage` |
| `modellvergleich.csv` | `df_modelle` | 60 Test-Kommentare, klassifiziert von `gpt-6-luna` und `qwen3:1.7b`: `label`, `sekunden`, `input_tokens`, `output_tokens` |
| `fewshot.csv` | `df_fewshot` | die 5 Kommentare, die als Few-Shot-Beispiele im Prompt stehen |
| `annotation.csv` | `df_ann` | 20 Kommentare, von zwei Personen unabhängig gelabelt (`person_a`, `person_b`) |

**Preise** (Annahme): USD 0.10 pro 1 Million Input-Tokens, USD 0.50 pro 1 Million Output-Tokens. Jeder Aufruf
enthält 185 Prompt-Tokens plus die Tokens des Kommentars.
""")

md("## Setup (vorgegeben)\n\nDiese Zelle einmal ausführen. Verändere die geladenen DataFrames nicht; arbeite mit Kopien (`df.copy()`).")
INHALT.append({"art": "setup"})

# =============================================================================
md("""
---
# Stufe 1 — Python-Bausteine: Text, Dictionary, JSON

Ein Language Model liefert Text. Meist ist es ein Label (`"negative"`) oder ein JSON-Objekt. Bevor pandas ins
Spiel kommt, musst du solche Texte prüfen, bereinigen und in Dictionaries umwandeln können.
""")

aufgabe("1.1", """
### 1.1 ★ Vorhersage: Kommt der Text wörtlich vor?

Mit `in` prüfst du, ob ein Text in einem anderen vorkommt. Im LN2 brauchst du das für Belegzitate.

Schreibe **zuerst** deine Vorhersage (`True`/`False`) für die fünf Ausgaben auf, führe dann die Zelle aus.
""", ex='''
text = "Mein Chef gibt kaum Feedback."

print("1:", "Feedback" in text)
print("2:", "feedback" in text)
print("3:", "feedback" in text.lower())
print("4:", "Chef  gibt" in text)       # zwei Leerzeichen
print("5:", text in "Feedback")
''', sol='''
text = "Mein Chef gibt kaum Feedback."

print("1:", "Feedback" in text)
print("2:", "feedback" in text)
print("3:", "feedback" in text.lower())
print("4:", "Chef  gibt" in text)       # zwei Leerzeichen
print("5:", text in "Feedback")
''', ans="""
1. `True`: Der Text kommt genau so vor.
2. `False`: `in` unterscheidet Gross- und Kleinschreibung.
3. `True`: Beide Seiten sind jetzt kleingeschrieben.
4. `False`: Auch ein zusätzliches Leerzeichen zählt. «Wörtlich» heisst Zeichen für Zeichen.
5. `False`: Die Richtung ist vertauscht. Links steht das **Gesuchte** (kurz), rechts der Text, **in dem** gesucht wird (lang).
""", exp=False)

aufgabe("1.2", """
### 1.2 ★ Ein Label bereinigen

Ohne JSON Schema schreibt ein Modell Labels uneinheitlich: `"Positive."`, `" negative"`, `"MIXED"`.

Schreibe die Funktion `bereinige(label)`. Sie entfernt Leerzeichen und Zeilenumbrüche am Rand, macht alles klein
und entfernt einen Punkt am Ende.
""", ex='''
def bereinige(label):
    sauber = ...  # TODO: Rand säubern, klein schreiben, Punkt am Ende entfernen.
    return sauber


# Vorgegeben: Funktion testen.
for roh in ["  Positive.\\n", " negative", "MIXED", "mixed."]:
    print(repr(roh), "->", repr(bereinige(roh)))
''', sol='''
def bereinige(label):
    # Rand säubern, klein schreiben, Punkt am Ende entfernen.
    sauber = label.strip().lower().rstrip(".")
    return sauber


# Vorgegeben: Funktion testen.
for roh in ["  Positive.\\n", " negative", "MIXED", "mixed."]:
    print(repr(roh), "->", repr(bereinige(roh)))

assert bereinige("  Positive.\\n") == "positive"
''')

aufgabe("1.3", """
### 1.3 ★ Eine JSON-Antwort lesen

`json.loads()` macht aus einem JSON-Text ein Python-Dictionary. Aus `null` wird `None`, aus `[...]` eine Liste.

Lies aus der Antwort: a) das `sentiment`, b) die Anzahl Aspekte, c) den Namen des **zweiten** Aspekts,
d) ob `wartezeit_tage` leer (`None`) ist.
""", ex='''
# Vorgegeben: Antwort des Modells als Text.
antwort_text = (
    '{"sentiment": "mixed", '
    '"aspekte": [{"aspekt": "Lohn", "polaritaet": "positive"}, '
    '{"aspekt": "Team", "polaritaet": "negative"}], '
    '"wartezeit_tage": null}'
)

# JSON-Text in ein Dictionary umwandeln.
antwort = ...  # TODO

# a) bis d) auslesen.
sentiment = ...  # TODO
anzahl_aspekte = ...  # TODO
zweiter_aspekt = ...  # TODO
ohne_wartezeit = ...  # TODO: True, wenn wartezeit_tage None ist.

print(sentiment, anzahl_aspekte, zweiter_aspekt, ohne_wartezeit)
''', sol='''
# Vorgegeben: Antwort des Modells als Text.
antwort_text = (
    '{"sentiment": "mixed", '
    '"aspekte": [{"aspekt": "Lohn", "polaritaet": "positive"}, '
    '{"aspekt": "Team", "polaritaet": "negative"}], '
    '"wartezeit_tage": null}'
)

# JSON-Text in ein Dictionary umwandeln.
antwort = json.loads(antwort_text)

# a) bis d) auslesen.
sentiment = antwort["sentiment"]
anzahl_aspekte = len(antwort["aspekte"])
zweiter_aspekt = antwort["aspekte"][1]["aspekt"]   # Index 1 = zweites Element
ohne_wartezeit = antwort["wartezeit_tage"] is None

print(sentiment, anzahl_aspekte, zweiter_aspekt, ohne_wartezeit)
assert (sentiment, anzahl_aspekte, zweiter_aspekt, ohne_wartezeit) == ("mixed", 2, "Team", True)
''')

aufgabe("1.4", """
### 1.4 Liste von Dictionaries auswerten

Die Aspekte einer Antwort sind eine **Liste von Dictionaries**.

a) Zähle mit einer Schleife und einem Dictionary, wie oft jede Polarität vorkommt.
b) Erstelle mit einer List Comprehension die Liste der Aspekte mit Polarität `negative`.
""", ex='''
# Vorgegeben: Aspekte aus mehreren Antworten.
aspekte = [
    {"aspekt": "Lohn", "polaritaet": "negative"},
    {"aspekt": "Team", "polaritaet": "positive"},
    {"aspekt": "Arbeitszeit", "polaritaet": "negative"},
    {"aspekt": "Homeoffice", "polaritaet": "positive"},
    {"aspekt": "Wartezeit", "polaritaet": "negative"},
]

# a) Polaritäten zählen.
zaehler = {}
for a in aspekte:
    ...  # TODO

# b) Namen der negativen Aspekte.
negative_aspekte = ...  # TODO

print(zaehler)
print(negative_aspekte)
''', sol='''
# Vorgegeben: Aspekte aus mehreren Antworten.
aspekte = [
    {"aspekt": "Lohn", "polaritaet": "negative"},
    {"aspekt": "Team", "polaritaet": "positive"},
    {"aspekt": "Arbeitszeit", "polaritaet": "negative"},
    {"aspekt": "Homeoffice", "polaritaet": "positive"},
    {"aspekt": "Wartezeit", "polaritaet": "negative"},
]

# a) Polaritäten zählen: get() liefert 0, wenn der Schlüssel noch fehlt.
zaehler = {}
for a in aspekte:
    p = a["polaritaet"]
    zaehler[p] = zaehler.get(p, 0) + 1

# b) Namen der negativen Aspekte.
negative_aspekte = [a["aspekt"] for a in aspekte if a["polaritaet"] == "negative"]

print(zaehler)
print(negative_aspekte)
assert zaehler == {"negative": 3, "positive": 2}
''')

aufgabe("1.5", """
### 1.5 ★ Ungültiges JSON abfangen

Bricht ein Modell die Antwort ab (z.B. wegen einer Obergrenze für Output-Tokens), ist der Text kein gültiges JSON
mehr. `json.loads()` löst dann einen `json.JSONDecodeError` aus, und ohne `try`/`except` stoppt das ganze Notebook.

Schreibe `parse_antwort(text)`: Die Funktion gibt das Dictionary zurück, bei ungültigem JSON `None`.
""", ex='''
def parse_antwort(text):
    ...  # TODO: try / except json.JSONDecodeError


# Vorgegeben: drei Antworten testen.
tests = [
    '{"sentiment": "negative"}',
    '{"sentiment": "mixed", "aspekte": [{"aspekt": "Lo',
    'Sorry, I cannot classify this comment.',
]
for t in tests:
    print(parse_antwort(t))
''', sol='''
def parse_antwort(text):
    # Gültiges JSON umwandeln, sonst None zurückgeben.
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


# Vorgegeben: drei Antworten testen.
tests = [
    '{"sentiment": "negative"}',
    '{"sentiment": "mixed", "aspekte": [{"aspekt": "Lo',
    'Sorry, I cannot classify this comment.',
]
for t in tests:
    print(parse_antwort(t))

assert parse_antwort(tests[1]) is None
''')

aufgabe("1.6", """
### 1.6 ★ Ein JSON Schema ist ein verschachteltes Dictionary

Ein JSON Schema legt fest, wie die Antwort aussehen muss. In Python ist es ein Dictionary in einem Dictionary.

a) Gib die zulässigen Labels aus (`enum`).
b) Das Label `mixed` fehlt. Ergänze es in einer **Kopie** der Liste und gib die neue Liste aus.
c) Schreibe `ist_gueltig(antwort)`: `True`, wenn das Feld `sentiment` vorhanden ist und sein Wert in `LABELS` steht.
""", ex='''
# Vorgegeben: JSON Schema mit einem Fehler (mixed fehlt).
schema = {
    "type": "object",
    "properties": {
        "sentiment": {"type": "string", "enum": ["positive", "negative"]}
    },
    "required": ["sentiment"],
    "additionalProperties": False,
}

# a) Zulässige Labels ausgeben.
erlaubt = ...  # TODO
print("a)", erlaubt)

# b) Liste um mixed ergänzen.
erlaubt_neu = ...  # TODO
print("b)", erlaubt_neu)


# c) Antwort prüfen.
def ist_gueltig(antwort):
    ...  # TODO


print("c)", ist_gueltig({"sentiment": "mixed"}),
      ist_gueltig({"sentiment": "neutral"}),
      ist_gueltig({"label": "positive"}))
''', sol='''
# Vorgegeben: JSON Schema mit einem Fehler (mixed fehlt).
schema = {
    "type": "object",
    "properties": {
        "sentiment": {"type": "string", "enum": ["positive", "negative"]}
    },
    "required": ["sentiment"],
    "additionalProperties": False,
}

# a) Zulässige Labels ausgeben: Schlüssel für Schlüssel nach innen gehen.
erlaubt = schema["properties"]["sentiment"]["enum"]
print("a)", erlaubt)

# b) Liste um mixed ergänzen (neue Liste, das Schema bleibt unverändert).
erlaubt_neu = erlaubt + ["mixed"]
print("b)", erlaubt_neu)


# c) Antwort prüfen: Feld vorhanden und Wert zulässig.
def ist_gueltig(antwort):
    return "sentiment" in antwort and antwort["sentiment"] in LABELS


print("c)", ist_gueltig({"sentiment": "mixed"}),
      ist_gueltig({"sentiment": "neutral"}),
      ist_gueltig({"label": "positive"}))
''')

# =============================================================================
md("""
---
# Stufe 2 — pandas: Labels vergleichen und Tabellen verbinden

Im LN2 liegen alle Labels als Spalten vor. Fast jede Code-Aufgabe ist eine Kombination aus: Spalte ableiten
(`map`), zwei Spalten vergleichen (`==` und `.mean()`), Tabellen verbinden (`merge`) und umformen (`pivot`).
""")

aufgabe("2.1", """
### 2.1 ★ Überblick über die Labels

a) Wie viele Kommentare gibt es je `gold_label`?
b) Wie gross ist der **Anteil** je Label (auf 3 Stellen gerundet)?
""", ex='''
# a) Anzahl je Label.
anzahl = ...  # TODO
print(anzahl)

# b) Anteil je Label.
anteil = ...  # TODO
print(anteil)
''', sol='''
# a) Anzahl je Label.
anzahl = df["gold_label"].value_counts()
print(anzahl)

# b) Anteil je Label: normalize=True teilt durch die Gesamtzahl.
anteil = df["gold_label"].value_counts(normalize=True).round(3)
print(anteil)
''')

aufgabe("2.2", """
### 2.2 ★ Aus der Skala ein Label ableiten (`map`)

Die Zufriedenheit (1–5) soll in ein einfaches Label übersetzt werden: 1–2 `negative`, 3 `mixed`, 4–5 `positive`.

Erstelle in der Kopie `df2` die Spalte `skala_label` und zähle die Labels.
""", ex='''
# Vorgegeben: mit einer Kopie arbeiten.
df2 = df.copy()

# Skala in ein Label übersetzen.
df2["skala_label"] = ...  # TODO

print(df2["skala_label"].value_counts())
''', sol='''
# Vorgegeben: mit einer Kopie arbeiten.
df2 = df.copy()

# Skala in ein Label übersetzen: map() schlägt jeden Wert im Dictionary nach.
df2["skala_label"] = df2["zufriedenheit"].map(
    {1: "negative", 2: "negative", 3: "mixed", 4: "positive", 5: "positive"}
)

print(df2["skala_label"].value_counts())
assert df2["skala_label"].isna().sum() == 0
''')

aufgabe("2.3", """
### 2.3 ★ Zwei Label-Spalten vergleichen

a) Bei welchem **Anteil** der Kommentare stimmen `skala_label` und `gold_label` überein (3 Stellen)?
b) Bei **wie vielen** Kommentaren stimmen sie nicht überein?
c) Zeige `kommentar_id`, `zufriedenheit` und `text` der Kommentare mit Zufriedenheit 5 und `gold_label` `negative`.
   Was fällt dir an den Texten auf?
""", ex='''
# Vorgegeben: df2 mit skala_label (unabhängig von Aufgabe 2.2).
df2 = df.copy()
df2["skala_label"] = df2["zufriedenheit"].map(
    {1: "negative", 2: "negative", 3: "mixed", 4: "positive", 5: "positive"}
)

# a) und b) Übereinstimmung berechnen.
gleich = ...  # TODO: True/False je Kommentar
print("Anteil gleich:", ...)   # TODO
print("Anzahl ungleich:", ...)  # TODO

# c) Zufriedenheit 5, aber negativer Text.
auffaellig = ...  # TODO
print(auffaellig.to_string(index=False))
''', sol='''
# Vorgegeben: df2 mit skala_label (unabhängig von Aufgabe 2.2).
df2 = df.copy()
df2["skala_label"] = df2["zufriedenheit"].map(
    {1: "negative", 2: "negative", 3: "mixed", 4: "positive", 5: "positive"}
)

# a) und b) Übereinstimmung: der Mittelwert von True/False ist der Anteil True.
gleich = df2["skala_label"] == df2["gold_label"]
print("Anteil gleich:", round(gleich.mean(), 3))
print("Anzahl ungleich:", (~gleich).sum())

# c) Zufriedenheit 5, aber negativer Text: zwei Bedingungen mit & und Klammern.
auffaellig = df2.loc[
    (df2["zufriedenheit"] == 5) & (df2["gold_label"] == "negative"),
    ["kommentar_id", "zufriedenheit", "text"],
]
print(auffaellig.to_string(index=False))
''', ans="""
c) Die Texte sind **ironisch**: Die Person kreuzt 5 an, der Text ist aber eine Beschwerde. Die Skala ist eine
Gesamtnote der Person, das Gold Label beschreibt den Text. Darum taugt die Skala nicht als Referenz für die
Stimmung des Texts.
""")

aufgabe("2.4", """
### 2.4 Kommentare nach einem Stichwort filtern

a) Wie viele Kommentare erwähnen den Lohn (Stichwort `lohn`, Gross-/Kleinschreibung egal)?
b) Wie verteilen sich diese Kommentare auf die Gold Labels?
""", ex='''
# a) Kommentare mit dem Stichwort.
mit_lohn = ...  # TODO: gefilterter DataFrame
print("Anzahl:", len(mit_lohn))

# b) Verteilung der Gold Labels.
print(...)  # TODO
''', sol='''
# a) Kommentare mit dem Stichwort: case=False ignoriert Gross-/Kleinschreibung.
mit_lohn = df[df["text"].str.contains("lohn", case=False)]
print("Anzahl:", len(mit_lohn))

# b) Verteilung der Gold Labels.
print(mit_lohn["gold_label"].value_counts())
''')

aufgabe("2.5", """
### 2.5 Anteil negativer Kommentare je Abteilung (`groupby`)

Berechne je Abteilung die Anzahl Kommentare und den Anteil mit `gold_label` `negative` (3 Stellen). Sortiere
absteigend nach dem Anteil.
""", ex='''
# Vorgegeben: Kopie mit einer Hilfsspalte True/False.
df2 = df.copy()
df2["ist_negativ"] = df2["gold_label"] == "negative"

# Je Abteilung zählen und Anteil berechnen.
je_abteilung = ...  # TODO

print(je_abteilung)
''', sol='''
# Vorgegeben: Kopie mit einer Hilfsspalte True/False.
df2 = df.copy()
df2["ist_negativ"] = df2["gold_label"] == "negative"

# Je Abteilung zählen und Anteil berechnen: mean() von True/False ist der Anteil.
je_abteilung = (
    df2.groupby("abteilung")["ist_negativ"]
    .agg(anzahl="count", anteil_negativ="mean")
    .round(3)
    .sort_values("anteil_negativ", ascending=False)
)

print(je_abteilung)
''')

aufgabe("2.6", """
### 2.6 ★ Tabellen verbinden: Geht ein Kommentar verloren? (`merge`)

Verbinde alle Kommentare mit den Labels des **ersten Durchlaufs** (`run == 1`).

a) Wie viele Zeilen hat das Ergebnis mit `how="inner"`, wie viele mit `how="left"`?
b) Welche Kommentare haben keine Antwort des Modells erhalten? Gib ihre IDs aus.
""", ex='''
# Vorgegeben: nur der erste Durchlauf.
run1 = df_runs[df_runs["run"] == 1][["kommentar_id", "label"]]

# a) Zwei Arten zu verbinden.
innen = ...  # TODO
links = ...  # TODO
print("inner:", len(innen), "| left:", len(links))

# b) Kommentare ohne Antwort.
ohne_antwort = ...  # TODO: Liste der IDs
print(ohne_antwort)
''', sol='''
# Vorgegeben: nur der erste Durchlauf.
run1 = df_runs[df_runs["run"] == 1][["kommentar_id", "label"]]

# a) inner behält nur Kommentare mit Partner, left behält alle Kommentare.
innen = df.merge(run1, on="kommentar_id", how="inner")
links = df.merge(run1, on="kommentar_id", how="left")
print("inner:", len(innen), "| left:", len(links))

# b) Kommentare ohne Antwort: nach dem left-Merge ist label dort leer (NaN).
ohne_antwort = links.loc[links["label"].isna(), "kommentar_id"].tolist()
print(ohne_antwort)
assert len(links) == len(df)
''', ans="""
`merge()` ohne `how` ist ein Inner Join: Kommentare ohne Partner verschwinden **ohne Fehlermeldung**. Prüfe nach
jedem Merge die Anzahl Zeilen. Für die Auswertung heisst das: Eine Accuracy nach einem Inner Join gilt nur für die
beantworteten Kommentare.
""")

aufgabe("2.7", """
### 2.7 ★ Durchläufe nebeneinander stellen (`pivot`) und Konsistenz messen

`df_runs` hat eine Zeile je Kommentar **und** Durchlauf (langes Format).

a) Stelle die drei Durchläufe nebeneinander: eine Zeile je Kommentar, eine Spalte je `run`.
b) Bei welchem Anteil der Kommentare wechselt das Label zwischen den Durchläufen (3 Stellen)?
c) Bestimme je Kommentar das häufigste Label (Mehrheitsentscheid) und zähle diese Labels.
""", ex='''
# a) Durchläufe nebeneinander anordnen.
runs_breit = ...  # TODO
print(runs_breit.head(3))

# b) Kommentare mit wechselndem Label markieren.
wechselt = ...  # TODO
print("Anteil mit wechselndem Label:", round(wechselt.mean(), 3))

# c) Häufigstes Label je Zeile.
mehrheit = ...  # TODO
print(mehrheit.value_counts())
''', sol='''
# a) Durchläufe nebeneinander anordnen: index = Zeilen, columns = neue Spalten, values = Inhalt.
runs_breit = df_runs.pivot(index="kommentar_id", columns="run", values="label")
print(runs_breit.head(3))

# b) Verschiedene Labels je Zeile zählen (axis=1); mehr als eines heisst: das Label wechselt.
wechselt = runs_breit.nunique(axis=1) > 1
print("Anteil mit wechselndem Label:", round(wechselt.mean(), 3))

# c) Häufigstes Label je Zeile: mode(axis=1) liefert es in der ersten Spalte (0).
mehrheit = runs_breit.mode(axis=1)[0]
print(mehrheit.value_counts())
''')

aufgabe("2.8", """
### 2.8 Die fünf längsten Kommentare

Zeige `kommentar_id`, `abteilung` und `n_tokens` der fünf Kommentare mit den meisten Tokens, die längsten zuerst.
""", ex='''
top5 = ...  # TODO
print(top5.to_string(index=False))
''', sol='''
# Absteigend sortieren und die ersten fünf nehmen.
top5 = df.sort_values("n_tokens", ascending=False).head(5)[
    ["kommentar_id", "abteilung", "n_tokens"]
]
print(top5.to_string(index=False))
''')

# =============================================================================
md("""
---
# Stufe 3 — JSON-Antworten in eine Tabelle bringen

Bei der Extraktion liefert das Modell je Kommentar ein JSON-Objekt. Damit du auswerten kannst, muss daraus eine
Tabelle werden: wie `reviews.json` im AP02, nur dass der JSON-Text hier in einer Spalte steht.
""")

aufgabe("3.1", """
### 3.1 ★ Alle Antworten umwandeln und ungültige zählen

a) Wandle jede `antwort_json` mit `parse_antwort()` um. Wie viele Antworten sind ungültig?
b) Baue aus den gültigen Antworten die Tabelle `df_antworten` mit `kommentar_id`, `sentiment`, `wartezeit_tage`
   und `n_aspekte` (Anzahl Aspekte).
""", ex='''
# Vorgegeben: Funktion aus Aufgabe 1.5.
def parse_antwort(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


# Jede Zeile umwandeln und gültige Antworten sammeln.
zeilen = []
ungueltig = 0
for _, row in df_ext.iterrows():
    antwort = parse_antwort(row["antwort_json"])
    ...  # TODO: ungültige zählen, gültige als Dictionary an zeilen anhängen

df_antworten = pd.DataFrame(zeilen)
print("Ungültig:", ungueltig)
print(df_antworten.head())
''', sol='''
# Vorgegeben: Funktion aus Aufgabe 1.5.
def parse_antwort(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


# Jede Zeile umwandeln und gültige Antworten sammeln.
zeilen = []
ungueltig = 0
for _, row in df_ext.iterrows():
    antwort = parse_antwort(row["antwort_json"])
    if antwort is None:
        ungueltig += 1
        continue
    zeilen.append(
        {
            "kommentar_id": row["kommentar_id"],
            "sentiment": antwort["sentiment"],
            "wartezeit_tage": antwort["wartezeit_tage"],
            "n_aspekte": len(antwort["aspekte"]),
        }
    )

# Eine Liste von Dictionaries wird zu einer Tabelle: ein Dictionary = eine Zeile.
df_antworten = pd.DataFrame(zeilen)
print("Ungültig:", ungueltig)
print(df_antworten.head())
assert len(df_antworten) + ungueltig == len(df_ext)
''')

aufgabe("3.2", """
### 3.2 ★ Eine Zeile je Aspekt

Ein Kommentar kann mehrere Aspekte haben. Baue die Tabelle `df_aspekte` mit **einer Zeile je Aspekt**:
`kommentar_id`, `aspekt`, `polaritaet`, `beleg`. Zähle danach, wie oft jeder Aspekt negativ genannt wird.
""", ex='''
# Vorgegeben: Funktion aus Aufgabe 1.5.
def parse_antwort(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


# Äussere Schleife: Antworten. Innere Schleife: Aspekte einer Antwort.
zeilen = []
for _, row in df_ext.iterrows():
    antwort = parse_antwort(row["antwort_json"])
    if antwort is None:
        continue
    for a in antwort["aspekte"]:
        ...  # TODO: eine Zeile je Aspekt anhängen

df_aspekte = pd.DataFrame(zeilen)
print("Zeilen:", len(df_aspekte))

# Negative Nennungen je Aspekt zählen.
print(...)  # TODO
''', sol='''
# Vorgegeben: Funktion aus Aufgabe 1.5.
def parse_antwort(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


# Äussere Schleife: Antworten. Innere Schleife: Aspekte einer Antwort.
zeilen = []
for _, row in df_ext.iterrows():
    antwort = parse_antwort(row["antwort_json"])
    if antwort is None:
        continue
    for a in antwort["aspekte"]:
        zeilen.append(
            {
                "kommentar_id": row["kommentar_id"],
                "aspekt": a["aspekt"],
                "polaritaet": a["polaritaet"],
                "beleg": a["beleg"],
            }
        )

df_aspekte = pd.DataFrame(zeilen)
print("Zeilen:", len(df_aspekte))

# Negative Nennungen je Aspekt zählen.
print(df_aspekte[df_aspekte["polaritaet"] == "negative"]["aspekt"].value_counts())
''', ans="""
**Variante mit pandas** (gleiches Ergebnis, wie `record_path` im AP02):

```python
gueltig = [(k, parse_antwort(t)) for k, t in zip(df_ext["kommentar_id"], df_ext["antwort_json"])]
gueltig = [{"kommentar_id": k, **a} for k, a in gueltig if a is not None]
df_aspekte = pd.json_normalize(gueltig, record_path="aspekte", meta=["kommentar_id"])
```
""")

aufgabe("3.3", """
### 3.3 ★ Belegzitate prüfen

Das Modell soll zu jedem Aspekt ein **wörtliches** Zitat aus dem Kommentar liefern (`beleg`).

a) Prüfe für jedes Zitat, ob es wörtlich im Text des Kommentars vorkommt. Wie gross ist der Anteil gefundener
   Zitate (3 Stellen)?
b) Zeige die Zitate, die nicht gefunden wurden.
""", ex='''
# Vorgegeben: Tabelle mit einer Zeile je Aspekt (wie in Aufgabe 3.2).
def parse_antwort(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


zeilen = []
for _, row in df_ext.iterrows():
    antwort = parse_antwort(row["antwort_json"])
    if antwort is not None:
        for a in antwort["aspekte"]:
            zeilen.append({"kommentar_id": row["kommentar_id"], **a})
df_aspekte = pd.DataFrame(zeilen)

# Vorgegeben: zu jedem Zitat den Text des Kommentars ergänzen.
df_beleg = df_aspekte.merge(df[["kommentar_id", "text"]], on="kommentar_id")

# a) Für jedes Zitat prüfen, ob es wörtlich im Text vorkommt.
gefunden = []
for _, row in df_beleg.iterrows():
    ok = ...  # TODO
    gefunden.append(ok)
df_beleg["gefunden"] = gefunden
print("Anteil gefunden:", round(df_beleg["gefunden"].mean(), 3))

# b) Nicht gefundene Zitate anzeigen.
print(...)  # TODO
''', sol='''
# Vorgegeben: Tabelle mit einer Zeile je Aspekt (wie in Aufgabe 3.2).
def parse_antwort(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


zeilen = []
for _, row in df_ext.iterrows():
    antwort = parse_antwort(row["antwort_json"])
    if antwort is not None:
        for a in antwort["aspekte"]:
            zeilen.append({"kommentar_id": row["kommentar_id"], **a})
df_aspekte = pd.DataFrame(zeilen)

# Vorgegeben: zu jedem Zitat den Text des Kommentars ergänzen.
df_beleg = df_aspekte.merge(df[["kommentar_id", "text"]], on="kommentar_id")

# a) Für jedes Zitat prüfen, ob es wörtlich im Text vorkommt: Zitat in Text.
gefunden = []
for _, row in df_beleg.iterrows():
    ok = row["beleg"] in row["text"]
    gefunden.append(ok)
df_beleg["gefunden"] = gefunden
print("Anteil gefunden:", round(df_beleg["gefunden"].mean(), 3))

# b) Nicht gefundene Zitate anzeigen.
print(df_beleg.loc[~df_beleg["gefunden"], ["kommentar_id", "beleg"]].to_string(index=False))
''', ans="""
Die nicht gefundenen Zitate sind **umformuliert** («sei» statt «ist», «Laut Kommentar: …») oder in der
**Gross-/Kleinschreibung** verändert. Wichtig für Teil A: Ein gefundenes Zitat belegt nur, dass der Wortlaut im
Kommentar steht. Es belegt **nicht**, dass Aspekt und Polarität richtig zugeordnet sind.

**Kurzform ohne Schleife:** `df_beleg.apply(lambda r: r["beleg"] in r["text"], axis=1)`
""")

aufgabe("3.4", """
### 3.4 Fehlende Werte: `null` wird zu `NaN`

Vorgegeben ist `df_antworten` aus Aufgabe 3.1.

a) Bei wie vielen Antworten ist `wartezeit_tage` leer?
b) Zähle alle Werte von `wartezeit_tage` **inklusive** der leeren.
c) Wie lang ist die durchschnittliche Wartezeit (1 Stelle)? Was passiert mit den leeren Werten?
""", ex='''
# Vorgegeben: df_antworten wie in Aufgabe 3.1.
zeilen = []
for _, row in df_ext.iterrows():
    try:
        a = json.loads(row["antwort_json"])
    except json.JSONDecodeError:
        continue
    zeilen.append({"kommentar_id": row["kommentar_id"], "wartezeit_tage": a["wartezeit_tage"]})
df_antworten = pd.DataFrame(zeilen)

# a) Leere Werte zählen.
print("a)", ...)  # TODO

# b) Alle Werte zählen, auch die leeren.
print(...)  # TODO

# c) Durchschnitt.
print("c)", ...)  # TODO
''', sol='''
# Vorgegeben: df_antworten wie in Aufgabe 3.1.
zeilen = []
for _, row in df_ext.iterrows():
    try:
        a = json.loads(row["antwort_json"])
    except json.JSONDecodeError:
        continue
    zeilen.append({"kommentar_id": row["kommentar_id"], "wartezeit_tage": a["wartezeit_tage"]})
df_antworten = pd.DataFrame(zeilen)

# a) Leere Werte zählen.
print("a)", df_antworten["wartezeit_tage"].isna().sum())

# b) Alle Werte zählen, auch die leeren: ohne dropna=False fehlt die Zeile NaN.
print(df_antworten["wartezeit_tage"].value_counts(dropna=False).sort_index())

# c) Durchschnitt: mean() lässt NaN weg und rechnet nur mit den vorhandenen Werten.
print("c)", round(df_antworten["wartezeit_tage"].mean(), 1))
''', ans="""
c) `mean()` ignoriert `NaN`. Das ist hier richtig: «nicht erwähnt» ist etwas anderes als «0 Tage». In den Daten
steht einmal der Wert `0`, obwohl der Kommentar keine Wartezeit nennt: Das Modell hat einen Wert erfunden, statt
`null` zu liefern. Eine `0` zieht den Durchschnitt nach unten, ein `NaN` nicht. Darum muss das JSON Schema `null`
erlauben.
""")

# =============================================================================
md("""
---
# Stufe 4 — Regex: Muster in Texten finden

Aus dem AP02 kennst du `re.search()` und `re.findall()`. Im LN2 brauchst du Regex an zwei Stellen: um freie
Antworten eines Modells auf ein Label zu reduzieren, und als **einfache Baseline**. Lässt sich eine Aufgabe mit
einem Muster lösen, braucht es kein Language Model.
""")

aufgabe("4.1", """
### 4.1 ★ Die Wartezeit aus einem Text holen

Kommentare nennen Wartezeiten wie «4 Tage», «nach 12 Tagen» oder «3 Wochen».

Schreibe `wartezeit_aus_text(text)`: Die Funktion gibt die Wartezeit in **Tagen** zurück (Wochen × 7), ohne
Wartezeit `None`. Achtung: «seit 12 Jahren» ist keine Wartezeit.
""", ex='''
def wartezeit_aus_text(text):
    treffer = re.search(...)  # TODO: Zahl, Leerzeichen, Einheit (Tage, Tagen oder Wochen)
    if treffer is None:
        return None
    zahl = ...  # TODO
    einheit = ...  # TODO
    ...  # TODO: Wochen in Tage umrechnen und zurückgeben


# Vorgegeben: Funktion testen.
tests = [
    "Auf meinen neuen Laptop habe ich 4 Tage gewartet.",
    "Die Antwort von HR auf meine Anfrage kam erst nach 12 Tagen.",
    "Auf die Arbeitsbestätigung musste ich 3 Wochen warten.",
    "Ich arbeite seit 12 Jahren in der Abteilung IT. Die Gleitzeit funktioniert sehr gut.",
]
for t in tests:
    print(wartezeit_aus_text(t))
''', sol='''
def wartezeit_aus_text(text):
    # (\\d+) = eine oder mehrere Ziffern, (Tagen|Tage|Wochen) = eine der drei Einheiten.
    treffer = re.search(r"(\\d+) (Tagen|Tage|Wochen)", text)
    if treffer is None:
        return None
    zahl = int(treffer.group(1))      # erste Klammer: Text -> Zahl
    einheit = treffer.group(2)        # zweite Klammer
    if einheit == "Wochen":
        return zahl * 7
    return zahl


# Vorgegeben: Funktion testen.
tests = [
    "Auf meinen neuen Laptop habe ich 4 Tage gewartet.",
    "Die Antwort von HR auf meine Anfrage kam erst nach 12 Tagen.",
    "Auf die Arbeitsbestätigung musste ich 3 Wochen warten.",
    "Ich arbeite seit 12 Jahren in der Abteilung IT. Die Gleitzeit funktioniert sehr gut.",
]
for t in tests:
    print(wartezeit_aus_text(t))

assert [wartezeit_aus_text(t) for t in tests] == [4, 12, 21, None]
''')

aufgabe("4.2", """
### 4.2 Regex als Baseline: Stimmt die Extraktion des Modells?

Wende `wartezeit_aus_text()` auf alle Kommentare an.

a) Wie viele Kommentare nennen eine Wartezeit?
b) Vergleiche bei den Kommentaren aus `df_ext` deinen Regex-Wert mit `wartezeit_tage` des Modells. Bei welchen
   Kommentaren weichen die Werte ab?
""", ex='''
# Vorgegeben: Funktion aus Aufgabe 4.1.
def wartezeit_aus_text(text):
    treffer = re.search(r"(\\d+) (Tagen|Tage|Wochen)", text)
    if treffer is None:
        return None
    zahl = int(treffer.group(1))
    return zahl * 7 if treffer.group(2) == "Wochen" else zahl


# a) Funktion auf jeden Text anwenden.
df2 = df.copy()
df2["wartezeit_regex"] = ...  # TODO
print("a) Kommentare mit Wartezeit:", ...)  # TODO

# Vorgegeben: Wartezeit laut Modell (nur gültige Antworten).
zeilen = []
for _, row in df_ext.iterrows():
    try:
        a = json.loads(row["antwort_json"])
    except json.JSONDecodeError:
        continue
    zeilen.append({"kommentar_id": row["kommentar_id"], "wartezeit_llm": a["wartezeit_tage"]})
df_llm = pd.DataFrame(zeilen)

# b) Beide Werte nebeneinander stellen und Abweichungen zeigen.
vergleich = ...  # TODO: merge
abweichung = ...  # TODO: Zeilen mit unterschiedlichen Werten
print(abweichung.to_string(index=False))
''', sol='''
# Vorgegeben: Funktion aus Aufgabe 4.1.
def wartezeit_aus_text(text):
    treffer = re.search(r"(\\d+) (Tagen|Tage|Wochen)", text)
    if treffer is None:
        return None
    zahl = int(treffer.group(1))
    return zahl * 7 if treffer.group(2) == "Wochen" else zahl


# a) Funktion auf jeden Text anwenden: apply() ruft sie für jede Zeile auf.
df2 = df.copy()
df2["wartezeit_regex"] = df2["text"].apply(wartezeit_aus_text)
print("a) Kommentare mit Wartezeit:", df2["wartezeit_regex"].notna().sum())

# Vorgegeben: Wartezeit laut Modell (nur gültige Antworten).
zeilen = []
for _, row in df_ext.iterrows():
    try:
        a = json.loads(row["antwort_json"])
    except json.JSONDecodeError:
        continue
    zeilen.append({"kommentar_id": row["kommentar_id"], "wartezeit_llm": a["wartezeit_tage"]})
df_llm = pd.DataFrame(zeilen)

# b) Beide Werte nebeneinander stellen.
vergleich = df_llm.merge(df2[["kommentar_id", "wartezeit_regex"]], on="kommentar_id")

# NaN == NaN ist False. Darum leere Werte vor dem Vergleich durch -1 ersetzen.
gleich = vergleich["wartezeit_llm"].fillna(-1) == vergleich["wartezeit_regex"].fillna(-1)
abweichung = vergleich[~gleich]
print(abweichung.to_string(index=False))
''', ans="""
b) Es weicht genau ein Kommentar ab: Das Modell meldet `0` Tage, obwohl der Text keine Wartezeit nennt (Regex:
leer). Das ist der erfundene Wert aus Aufgabe 3.4. Für eine so klar formulierte Angabe ist ein Regex eine
gute **Baseline**: gratis, schnell, nachvollziehbar. Ein Language Model lohnt sich erst, wenn die Angaben frei
formuliert sind («fast einen Monat», «ewig»).

**Falle:** `NaN == NaN` ergibt `False`. Zwei leere Werte gelten sonst als Abweichung.
""")

aufgabe("4.3", """
### 4.3 ★ Freie Antworten auf ein Label reduzieren

`df_frei` enthält Antworten eines Prompts **ohne** JSON Schema, z.B. `"Positive."`, `"Sentiment: mixed"` oder
`"The comment is negative."`.

a) Erstelle die Spalte `label`: das erste der drei zulässigen Labels, das in der kleingeschriebenen Antwort
   vorkommt, sonst leer.
b) Wie gross ist der Anteil Antworten **ohne** zulässiges Label (3 Stellen)? Welche Antwort steht dort?
c) Berechne die Accuracy gegen `gold_label` (3 Stellen): einmal nur für die gültigen Antworten, einmal für alle
   Kommentare (ungültig zählt als falsch).
""", ex='''
# a) Label aus der Antwort herausziehen.
df_f = df_frei.copy()
df_f["label"] = ...  # TODO: str.lower() und str.extract() mit einer Klammer

# b) Antworten ohne zulässiges Label.
print("b) Anteil ungültig:", ...)  # TODO
print(...)  # TODO: Welche Antworten sind es?

# c) Mit den Gold Labels verbinden und Accuracy berechnen.
df_f = df_f.merge(df[["kommentar_id", "gold_label"]], on="kommentar_id")
gueltig = ...  # TODO: nur Zeilen mit Label
print("c) Accuracy gültige:", ...)  # TODO
print("c) Accuracy alle:", ...)  # TODO
''', sol='''
# a) Label aus der Antwort herausziehen: extract() liefert den Inhalt der Klammer oder NaN.
df_f = df_frei.copy()
df_f["label"] = df_f["antwort"].str.lower().str.extract(r"(positive|negative|mixed)")[0]

# b) Antworten ohne zulässiges Label.
print("b) Anteil ungültig:", round(df_f["label"].isna().mean(), 3))
print(df_f.loc[df_f["label"].isna(), "antwort"].value_counts())

# c) Mit den Gold Labels verbinden und Accuracy berechnen.
df_f = df_f.merge(df[["kommentar_id", "gold_label"]], on="kommentar_id")
gueltig = df_f[df_f["label"].notna()]
print("c) Accuracy gültige:", round(accuracy_score(gueltig["gold_label"], gueltig["label"]), 3))

# Für alle Kommentare: ein leeres Label ist nie gleich dem Gold Label, zählt also als falsch.
print("c) Accuracy alle:", round((df_f["label"] == df_f["gold_label"]).mean(), 3))
''', ans="""
Ohne Schema antwortet das Modell bei einem Teil der Kommentare mit `neutral`, einem Label, das es bei uns gar nicht
gibt. Lässt man diese Zeilen weg, sieht der Prompt besser aus, als er ist. Ehrlich ist die Accuracy über **alle**
Kommentare. Genau dieses Problem löst ein JSON Schema mit `enum`: Es kommen nur zulässige Labels zurück, und das
Bereinigen entfällt. **Aber:** Das Schema sichert nur die Form, nicht die Richtigkeit.
""")

# =============================================================================
md("""
---
# Stufe 5 — Rechnen mit Tokens, Kosten und Zeiten

Die Rechnungen sind einfach, die Fehler liegen bei den **Einheiten**: pro Aufruf oder insgesamt, pro Tausend oder
pro Million. Aus dem LN1 kennst du dasselbe Muster von Monats- und Jahreslohn oder von Prozent und Anteil.
""")

aufgabe("5.1", """
### 5.1 ★ Input-Tokens für alle Kommentare

Jeder Aufruf enthält `PROMPT_TOKENS` (185) plus die Tokens des Kommentars (`n_tokens`). Jeder Kommentar ist ein
eigener Aufruf.

a) Wie viele Input-Tokens braucht ein Durchlauf über alle 240 Kommentare?
b) Welchen Anteil daran hat der Prompt (3 Stellen)?
""", ex='''
# a) Input-Tokens aller Aufrufe.
input_tokens = ...  # TODO
print("a) Input-Tokens:", input_tokens)

# b) Anteil des Prompts.
anteil_prompt = ...  # TODO
print("b) Anteil Prompt:", round(anteil_prompt, 3))
''', sol='''
# a) Der Prompt wird bei JEDEM Aufruf mitgeschickt: 185 mal Anzahl Kommentare.
input_tokens = df["n_tokens"].sum() + PROMPT_TOKENS * len(df)
print("a) Input-Tokens:", input_tokens)

# b) Anteil des Prompts.
anteil_prompt = PROMPT_TOKENS * len(df) / input_tokens
print("b) Anteil Prompt:", round(anteil_prompt, 3))

# Gleiches Ergebnis, zeilenweise gedacht: je Kommentar zuerst addieren, dann summieren.
assert input_tokens == (df["n_tokens"] + PROMPT_TOKENS).sum()
''', ans="""
Der Prompt macht den grössten Teil der Input-Tokens aus, weil die Kommentare kurz sind. Ein langer Prompt mit
vielen Few-Shot-Beispielen kostet also bei **jedem** Aufruf.
""")

aufgabe("5.2", """
### 5.2 ★ Kosten berechnen und hochrechnen

Preise gelten pro **1 Million** Tokens. Verwende die Zeilen von `gpt-6-luna` in `df_modelle` (60 Kommentare).

a) Input-Kosten, Output-Kosten und Gesamtkosten dieser 60 Aufrufe in USD (6 Stellen).
b) Rechne die Gesamtkosten auf 10'000 Kommentare hoch (3 Stellen).
""", ex='''
# Vorgegeben: die Aufrufe von gpt-6-luna.
luna = df_modelle[df_modelle["modell"] == "gpt-6-luna"]

# a) Kosten der 60 Aufrufe.
kosten_input = ...  # TODO
kosten_output = ...  # TODO
kosten_total = ...  # TODO
print("a)", round(kosten_input, 6), round(kosten_output, 6), round(kosten_total, 6))

# b) Hochrechnung auf 10'000 Kommentare.
kosten_10000 = ...  # TODO
print("b)", round(kosten_10000, 3))
''', sol='''
# Vorgegeben: die Aufrufe von gpt-6-luna.
luna = df_modelle[df_modelle["modell"] == "gpt-6-luna"]

# a) Tokens summieren, durch 1 Million teilen, mit dem Preis pro Million multiplizieren.
kosten_input = luna["input_tokens"].sum() / 1_000_000 * PRICE_INPUT_PER_M
kosten_output = luna["output_tokens"].sum() / 1_000_000 * PRICE_OUTPUT_PER_M
kosten_total = kosten_input + kosten_output
print("a)", round(kosten_input, 6), round(kosten_output, 6), round(kosten_total, 6))

# b) Kosten pro Kommentar mal 10'000.
kosten_10000 = kosten_total / len(luna) * 10_000
print("b)", round(kosten_10000, 3))
''', ans="""
Die Output-Tokens sind weniger, kosten aber fünfmal so viel pro Token. Beide Teile gehören in die Rechnung.
Plausibilitätskontrolle: Bei so kleinen Mengen liegen die Kosten im Bereich von Bruchteilen eines Rappens. Ein
Ergebnis von mehreren Dollar für 60 kurze Aufrufe deutet auf einen Einheitenfehler (Tausend statt Million).
""")

aufgabe("5.3", """
### 5.3 Antwortzeit: Mittelwert oder Median?

Berechne je Modell Mittelwert, Median und Maximum von `sekunden` (2 Stellen). Welche Kennzahl beschreibt die
typische Antwortzeit von `qwen3:1.7b` besser?
""", ex='''
zeiten = ...  # TODO: groupby und agg
print(zeiten)
''', sol='''
# Je Modell drei Kennzahlen berechnen.
zeiten = df_modelle.groupby("modell")["sekunden"].agg(["mean", "median", "max"]).round(2)
print(zeiten)
''', ans="""
Beim lokalen Modell liegt der Mittelwert deutlich über dem Median: Die Verteilung ist **rechtsschief**, und ein
Ausreisser (der erste Aufruf, bei dem das Modell erst in den Speicher geladen wird) zieht den Mittelwert nach oben.
Die typische Antwortzeit beschreibt der **Median** besser. Bei `gpt-6-luna` liegen Mittelwert und Median fast
gleich. (Gleiche Überlegung wie im AP02: Mittelwert vs. Median bei schiefen Verteilungen.)
""")

aufgabe("5.4", """
### 5.4 Vorhersage: Doppelter Prompt, doppelte Kosten?

Der Prompt wird von 185 auf 370 Tokens verlängert (mehr Few-Shot-Beispiele). Verdoppeln sich damit die
Input-Tokens für alle 240 Kommentare? Schätze zuerst, rechne dann den Faktor aus (3 Stellen).
""", ex='''
alt = ...  # TODO: Input-Tokens mit 185 Prompt-Tokens
neu = ...  # TODO: Input-Tokens mit 370 Prompt-Tokens
print("Faktor:", round(neu / alt, 3))
''', sol='''
# Nur der Prompt-Teil verdoppelt sich, die Tokens der Kommentare bleiben gleich.
alt = df["n_tokens"].sum() + 185 * len(df)
neu = df["n_tokens"].sum() + 370 * len(df)
print("Faktor:", round(neu / alt, 3))
''', ans="""
Nein. Es verdoppelt sich nur der Prompt-Anteil, die Tokens der Kommentare bleiben gleich. Der Faktor liegt deshalb
unter 2. Je kürzer die Kommentare im Verhältnis zum Prompt, desto näher kommt der Faktor an 2.
""")

# =============================================================================
md("""
---
# Stufe 6 — Güte einer Klassifikation messen

Ein Language Model, das Kommentare einordnet, ist ein **Klassifikator**. Du bewertest es mit denselben Kennzahlen
wie den Classification Tree im AP03: Basisrate, Accuracy, Confusion Matrix, Precision und Recall. Neu sind nur
drei statt zwei Klassen.
""")

aufgabe("6.1", """
### 6.1 ★ Basisrate: Was schafft ein Modell, das nicht liest?

Verwende nur das Test Set (`datensatz == "test"`).

a) Welches `gold_label` ist am häufigsten?
b) Welche Accuracy erreicht ein «Modell», das **immer** dieses Label vergibt (3 Stellen)?
""", ex='''
# Vorgegeben: nur das Test Set.
test = df[df["datensatz"] == "test"]

# a) Häufigstes Label.
haeufigstes = ...  # TODO
print("a)", haeufigstes)

# b) Accuracy der Basisrate.
basisrate = ...  # TODO
print("b)", round(basisrate, 3))
''', sol='''
# Vorgegeben: nur das Test Set.
test = df[df["datensatz"] == "test"]

# a) Häufigstes Label: value_counts() sortiert absteigend, der erste Index ist das häufigste.
haeufigstes = test["gold_label"].value_counts().index[0]
print("a)", haeufigstes)

# b) Accuracy der Basisrate = Anteil der häufigsten Klasse.
basisrate = (test["gold_label"] == haeufigstes).mean()
print("b)", round(basisrate, 3))
''', ans="""
Jede Accuracy muss an der Basisrate gemessen werden. Ein Prompt mit einer Accuracy knapp über der Basisrate hat
fast nichts gelernt. Bei drei ähnlich grossen Klassen ist die Basisrate tief; bei sehr ungleichen Klassen
(z.B. 90 % negative) wäre eine Accuracy von 0.90 wertlos.
""")

aufgabe("6.2", """
### 6.2 ★ Accuracy je Modell

`df_modelle` enthält die Labels beider Modelle für 60 Test-Kommentare. Berechne je Modell die Accuracy gegen das
Gold Label (3 Stellen).
""", ex='''
# Vorgegeben: Vorhersagen mit den Gold Labels verbinden.
df_m = df_modelle.merge(df[["kommentar_id", "gold_label"]], on="kommentar_id")

# Beide Modelle nacheinander auswerten.
for modell in ["gpt-6-luna", "qwen3:1.7b"]:
    teil = df_m[df_m["modell"] == modell]
    accuracy = ...  # TODO
    print(modell, f"{accuracy:.3f}")
''', sol='''
# Vorgegeben: Vorhersagen mit den Gold Labels verbinden.
df_m = df_modelle.merge(df[["kommentar_id", "gold_label"]], on="kommentar_id")

# Beide Modelle nacheinander auswerten.
for modell in ["gpt-6-luna", "qwen3:1.7b"]:
    teil = df_m[df_m["modell"] == modell]
    # Reihenfolge: zuerst die Referenz (y_true), dann die Vorhersage (y_pred).
    accuracy = accuracy_score(teil["gold_label"], teil["label"])
    print(modell, f"{accuracy:.3f}")
''')

aufgabe("6.3", """
### 6.3 ★ Confusion Matrix mit drei Klassen lesen

Erstelle für `qwen3:1.7b` die Confusion Matrix mit der Reihenfolge `LABELS` (`positive`, `negative`, `mixed`).

a) Gib die Matrix als beschriftete Tabelle aus (Zeilen = Gold Label, Spalten = Vorhersage).
b) Wie viele Kommentare mit Gold Label `mixed` hat das Modell **nicht** als `mixed` erkannt?
""", ex='''
# Vorgegeben: Daten von qwen3:1.7b mit Gold Labels.
df_m = df_modelle.merge(df[["kommentar_id", "gold_label"]], on="kommentar_id")
qwen = df_m[df_m["modell"] == "qwen3:1.7b"]

# a) Confusion Matrix berechnen und beschriften.
cm = ...  # TODO
cm_tabelle = pd.DataFrame(cm, index=LABELS, columns=LABELS)
print(cm_tabelle)

# b) mixed nicht erkannt.
print("b)", ...)  # TODO
''', sol='''
# Vorgegeben: Daten von qwen3:1.7b mit Gold Labels.
df_m = df_modelle.merge(df[["kommentar_id", "gold_label"]], on="kommentar_id")
qwen = df_m[df_m["modell"] == "qwen3:1.7b"]

# a) labels= legt die Reihenfolge fest; ohne labels sortiert sklearn alphabetisch.
cm = confusion_matrix(qwen["gold_label"], qwen["label"], labels=LABELS)
cm_tabelle = pd.DataFrame(cm, index=LABELS, columns=LABELS)
print(cm_tabelle)

# b) Zeile mixed (Gold Label), alle Spalten ausser mixed.
zeile = cm_tabelle.loc["mixed"]
print("b)", zeile.sum() - zeile["mixed"])
''', ans="""
**Lesen:** Zeilen sind die Wahrheit (Gold Label), Spalten die Vorhersage. Auf der Diagonale stehen die richtigen
Vorhersagen. `cm_tabelle.loc["mixed", "positive"]` heisst: Gold Label `mixed`, vom Modell als `positive`
eingestuft. Die Accuracy ist die Summe der Diagonale geteilt durch die Summe aller Felder.
""")

aufgabe("6.4", """
### 6.4 Precision, Recall und F1 für die Klasse `mixed`

Die Klasse `mixed` ist die schwierigste. Berechne für `qwen3:1.7b` **von Hand** aus der Matrix (3 Stellen):

- **Recall** `mixed`: Welcher Anteil der echten `mixed` wurde erkannt?
- **Precision** `mixed`: Welcher Anteil der als `mixed` vorhergesagten ist wirklich `mixed`?
- **F1**: `2 · Precision · Recall / (Precision + Recall)`

Vergleiche mit `classification_report()`.
""", ex='''
# Vorgegeben: beschriftete Confusion Matrix von qwen3:1.7b.
df_m = df_modelle.merge(df[["kommentar_id", "gold_label"]], on="kommentar_id")
qwen = df_m[df_m["modell"] == "qwen3:1.7b"]
cm_tabelle = pd.DataFrame(
    confusion_matrix(qwen["gold_label"], qwen["label"], labels=LABELS),
    index=LABELS, columns=LABELS,
)

# Kennzahlen für mixed von Hand.
tp = ...  # TODO: richtig als mixed erkannt
recall = ...  # TODO: tp / alle echten mixed (Zeile)
precision = ...  # TODO: tp / alle als mixed vorhergesagten (Spalte)
f1 = ...  # TODO
print(round(precision, 3), round(recall, 3), round(f1, 3))

# Kontrolle mit sklearn.
print(classification_report(qwen["gold_label"], qwen["label"], labels=LABELS, digits=3))
''', sol='''
# Vorgegeben: beschriftete Confusion Matrix von qwen3:1.7b.
df_m = df_modelle.merge(df[["kommentar_id", "gold_label"]], on="kommentar_id")
qwen = df_m[df_m["modell"] == "qwen3:1.7b"]
cm_tabelle = pd.DataFrame(
    confusion_matrix(qwen["gold_label"], qwen["label"], labels=LABELS),
    index=LABELS, columns=LABELS,
)

# Kennzahlen für mixed von Hand.
tp = cm_tabelle.loc["mixed", "mixed"]              # richtig als mixed erkannt
recall = tp / cm_tabelle.loc["mixed"].sum()        # Zeile = alle echten mixed
precision = tp / cm_tabelle["mixed"].sum()         # Spalte = alle als mixed vorhergesagten
f1 = 2 * precision * recall / (precision + recall)
print(round(precision, 3), round(recall, 3), round(f1, 3))

# Kontrolle mit sklearn.
print(classification_report(qwen["gold_label"], qwen["label"], labels=LABELS, digits=3))
''', ans="""
**Merkhilfe:** Recall schaut auf die **Zeile** (alle echten Fälle der Klasse), Precision auf die **Spalte** (alle
Vorhersagen dieser Klasse). Bei drei Klassen gibt es je Klasse eigene Werte; `classification_report()` zeigt alle
auf einmal. Die Accuracy allein verrät nicht, dass ein Modell eine bestimmte Klasse schlecht erkennt.
""")

aufgabe("6.5", """
### 6.5 ★ Cohen's Kappa: Wie einig sind sich zwei Personen?

Gold Labels entstehen, indem zwei Personen unabhängig labeln. `df_ann` enthält 20 Kommentare mit `person_a` und
`person_b`.

a) Beobachtete Übereinstimmung `p_o` (Anteil gleicher Labels).
b) Zufällig erwartete Übereinstimmung `p_e`: je Label den Anteil bei A mal den Anteil bei B, dann summieren.
c) Kappa = `(p_o − p_e) / (1 − p_e)` (3 Stellen). Vergleiche mit `cohen_kappa_score()`.
""", ex='''
# a) Beobachtete Übereinstimmung.
p_o = ...  # TODO

# b) Erwartete Übereinstimmung.
anteil_a = df_ann["person_a"].value_counts(normalize=True)
anteil_b = df_ann["person_b"].value_counts(normalize=True)
p_e = 0
for label in LABELS:
    p_e += ...  # TODO

# c) Kappa.
kappa = ...  # TODO
print("p_o:", round(p_o, 3), "| p_e:", round(p_e, 3), "| Kappa:", round(kappa, 3))
print("sklearn:", round(cohen_kappa_score(df_ann["person_a"], df_ann["person_b"]), 3))
''', sol='''
# a) Beobachtete Übereinstimmung.
p_o = (df_ann["person_a"] == df_ann["person_b"]).mean()

# b) Erwartete Übereinstimmung: je Label Anteil A mal Anteil B, dann summieren.
anteil_a = df_ann["person_a"].value_counts(normalize=True)
anteil_b = df_ann["person_b"].value_counts(normalize=True)
p_e = 0
for label in LABELS:
    p_e += anteil_a[label] * anteil_b[label]

# c) Kappa.
kappa = (p_o - p_e) / (1 - p_e)
print("p_o:", round(p_o, 3), "| p_e:", round(p_e, 3), "| Kappa:", round(kappa, 3))
print("sklearn:", round(cohen_kappa_score(df_ann["person_a"], df_ann["person_b"]), 3))
assert abs(kappa - cohen_kappa_score(df_ann["person_a"], df_ann["person_b"])) < 1e-9
''', ans="""
Kappa korrigiert die Übereinstimmung um den Zufall: 0 = nicht besser als Zufall, 1 = vollständig einig. Die
Idee ist dieselbe wie bei der Basisrate (Aufgabe 6.1): Eine rohe Übereinstimmung sagt wenig, solange man nicht
weiss, was durch Zufall zu erwarten wäre. Nach dem Messen werden die abweichenden Fälle besprochen und bereinigt,
erst dann sind es Gold Labels.
""")

aufgabe("6.6", """
### 6.6 ★ Few-Shot-Beispiele dürfen nicht im Test Set stehen

`df_fewshot` enthält die fünf Kommentare, die als gelöste Beispiele im Prompt stehen.

a) Welche davon liegen im Test Set?
b) Erstelle `test_sauber`: das Test Set ohne die Few-Shot-Beispiele. Wie viele Kommentare bleiben?
""", ex='''
# a) Few-Shot-Beispiele mit dem Datensatz verbinden und die im Test Set zeigen.
fs = ...  # TODO: merge
im_test = ...  # TODO: Liste der IDs
print("a)", im_test)

# b) Test Set ohne Few-Shot-Beispiele.
test = df[df["datensatz"] == "test"]
test_sauber = ...  # TODO
print("b)", len(test), "->", len(test_sauber))
''', sol='''
# a) Few-Shot-Beispiele mit dem Datensatz verbinden und die im Test Set zeigen.
fs = df_fewshot.merge(df[["kommentar_id", "datensatz"]], on="kommentar_id")
im_test = fs.loc[fs["datensatz"] == "test", "kommentar_id"].tolist()
print("a)", im_test)

# b) isin() prüft je Zeile, ob die ID in der Liste steht; ~ kehrt um (nicht enthalten).
test = df[df["datensatz"] == "test"]
test_sauber = test[~test["kommentar_id"].isin(df_fewshot["kommentar_id"])]
print("b)", len(test), "->", len(test_sauber))
''', ans="""
Das ist **Data Leakage** wie im AP03: Steht ein Test-Kommentar mit seiner Lösung im Prompt, kennt das Modell die
Antwort bereits, und die gemessene Accuracy ist zu optimistisch. Few-Shot-Beispiele kommen weder aus dem
Development Set, auf dem man den Prompt verbessert, noch aus dem Test Set.
""")

aufgabe("6.7", """
### 6.7 Konsistent heisst nicht korrekt

Verwende die Kommentare, die in allen drei Durchläufen **dasselbe** Label erhalten haben.

a) Wie viele sind es?
b) Bei welchem Anteil davon ist dieses Label auch richtig (3 Stellen)?
""", ex='''
# Vorgegeben: Durchläufe nebeneinander.
runs_breit = df_runs.pivot(index="kommentar_id", columns="run", values="label")

# a) Kommentare mit drei gleichen Labels.
stabil = ...  # TODO
print("a)", len(stabil))

# b) Label des ersten Durchlaufs mit dem Gold Label vergleichen.
stabil = stabil.reset_index().merge(df[["kommentar_id", "gold_label"]], on="kommentar_id")
print("b)", ...)  # TODO
''', sol='''
# Vorgegeben: Durchläufe nebeneinander.
runs_breit = df_runs.pivot(index="kommentar_id", columns="run", values="label")

# a) Kommentare mit drei gleichen Labels.
stabil = runs_breit[runs_breit.nunique(axis=1) == 1]
print("a)", len(stabil))

# b) Label des ersten Durchlaufs (Spalte 1) mit dem Gold Label vergleichen.
stabil = stabil.reset_index().merge(df[["kommentar_id", "gold_label"]], on="kommentar_id")
print("b)", round((stabil[1] == stabil["gold_label"]).mean(), 3))
''', ans="""
Auch unter den stabilen Kommentaren sind einige falsch: Das Modell kann sich **konsistent irren**, z.B. bei
Ironie. Konsistenz (gleiche Antwort bei gleichem Input) und Korrektheit (Antwort stimmt mit dem Gold Label
überein) sind zwei verschiedene Messungen. Für Kommentare mit wechselndem Label helfen ein Mehrheitsentscheid
oder eine Prüfung durch eine Person.
""")

# =============================================================================
md("""
---
# Stufe 7 — Fehlerjagd (wie Teil B)

Jeder Codeausschnitt enthält **genau einen Fehler**. Der fehlerhafte Code läuft ohne Fehlermeldung, liefert aber
ein falsches Ergebnis. Schreibe die korrigierte Fassung in die Codezelle und begründe in **einem Satz**.

**Vorgehen:** 1. Was soll der Code liefern? 2. Ist die Ausgabe plausibel (Grössenordnung, Anzahl Zeilen,
Wertebereich 0–1)? 3. Zeile für Zeile lesen und mit der Verdachtsliste im Theoriedokument vergleichen.
""")

aufgabe("F1", """
### F1 ★ Input-Tokens des Test Sets

Der Code soll die Input-Tokens für alle 120 Kommentare des Test Sets berechnen (185 Prompt-Tokens je Aufruf).

{{F}}
""", faulty={"F": '''
# Test Set auswählen.
test = df[df["datensatz"] == "test"]

# Input-Tokens aller Aufrufe berechnen.
input_tokens_F1 = test["n_tokens"].sum() + PROMPT_TOKENS

# Ergebnis ausgeben.
print("Input-Tokens:", input_tokens_F1)
'''}, ex='''
# Test Set auswählen.

# Input-Tokens aller Aufrufe berechnen.

# Ergebnis ausgeben.
''', sol='''
# Test Set auswählen.
test = df[df["datensatz"] == "test"]

# Input-Tokens aller Aufrufe berechnen.
input_tokens_F1 = test["n_tokens"].sum() + PROMPT_TOKENS * len(test)

# Ergebnis ausgeben.
print("Input-Tokens:", input_tokens_F1)
''', ans="""
Der Prompt wird bei jedem der 120 Aufrufe mitgeschickt, deshalb `PROMPT_TOKENS * len(test)` statt einmal
`PROMPT_TOKENS`. **Erkennbar an:** Das Ergebnis ist kleiner als 120 × 185 = 22'200, also unmöglich.
""")

aufgabe("F2", """
### F2 ★ Kosten eines Testlaufs

Ein Testlauf hat 480'000 Input-Tokens verbraucht. Der Code soll die Input-Kosten in USD berechnen (Preis pro
1 Million Tokens: `PRICE_INPUT_PER_M`).

{{F}}
""", faulty={"F": '''
# Anzahl Input-Tokens des Testlaufs vorgeben.
test_tokens_F2 = 480_000

# Input-Kosten in USD berechnen.
kosten_F2 = test_tokens_F2 / 1_000 * PRICE_INPUT_PER_M

# Ergebnis ausgeben.
print("Kosten (USD):", round(kosten_F2, 4))
'''}, ex='''
# Anzahl Input-Tokens des Testlaufs vorgeben.

# Input-Kosten in USD berechnen.

# Ergebnis ausgeben.
''', sol='''
# Anzahl Input-Tokens des Testlaufs vorgeben.
test_tokens_F2 = 480_000

# Input-Kosten in USD berechnen.
kosten_F2 = test_tokens_F2 / 1_000_000 * PRICE_INPUT_PER_M

# Ergebnis ausgeben.
print("Kosten (USD):", round(kosten_F2, 4))
''', ans="""
Der Preis gilt pro 1 Million Tokens, also muss durch `1_000_000` geteilt werden, nicht durch `1_000`.
**Erkennbar an:** 480'000 Tokens sind knapp eine halbe Million, die Kosten müssen also knapp die Hälfte von
USD 0.10 betragen, nicht USD 48.
""")

aufgabe("F3", """
### F3 ★ Accuracy des Modells

Der Code soll messen, wie oft das Label von `gpt-6-luna` (Durchlauf 1) die **Stimmung des Texts** richtig
wiedergibt.

{{F}}
""", faulty={"F": '''
# Skala in ein Label übersetzen.
df_F3 = df.copy()
df_F3["skala_label"] = df_F3["zufriedenheit"].map(
    {1: "negative", 2: "negative", 3: "mixed", 4: "positive", 5: "positive"}
)

# Labels des ersten Durchlaufs ergänzen.
run1 = df_runs[df_runs["run"] == 1]
df_F3 = df_F3.merge(run1, on="kommentar_id")

# Accuracy berechnen.
accuracy_F3 = accuracy_score(df_F3["skala_label"], df_F3["label"])
print("Accuracy:", round(accuracy_F3, 3))
'''}, ex='''
# Labels des ersten Durchlaufs ergänzen.

# Accuracy berechnen.
''', sol='''
# Labels des ersten Durchlaufs ergänzen.
run1 = df_runs[df_runs["run"] == 1]
df_F3 = df.merge(run1, on="kommentar_id")

# Accuracy berechnen.
accuracy_F3 = accuracy_score(df_F3["gold_label"], df_F3["label"])
print("Accuracy:", round(accuracy_F3, 3))
''', ans="""
Die Referenz muss `gold_label` sein (Stimmung des Texts), nicht das aus der Skala abgeleitete `skala_label`: Die
Skala ist eine Gesamtnote und passt z.B. bei Ironie nicht zum Text. **Erkennbar an:** Der Aufgabentext sagt
«Stimmung des Texts»; im Code steht eine andere Referenzspalte. Falsche Referenz-Labels gelten im
Bewertungsschema als gravierender Mangel.
""")

aufgabe("F4", """
### F4 ★ Accuracy des einfachen Prompts

Der Code soll die Accuracy der freien Antworten (`df_frei`) gegen das Gold Label berechnen.

{{F}}
""", faulty={"F": '''
# Antworten mit den Gold Labels verbinden.
df_F4 = df_frei.merge(df[["kommentar_id", "gold_label"]], on="kommentar_id")

# Accuracy berechnen.
accuracy_F4 = (df_F4["antwort"] == df_F4["gold_label"]).mean()
print("Accuracy:", round(accuracy_F4, 3))
'''}, ex='''
# Antworten mit den Gold Labels verbinden.

# Label aus der Antwort herausziehen.

# Accuracy berechnen.
''', sol='''
# Antworten mit den Gold Labels verbinden.
df_F4 = df_frei.merge(df[["kommentar_id", "gold_label"]], on="kommentar_id")

# Label aus der Antwort herausziehen.
df_F4["label"] = df_F4["antwort"].str.lower().str.extract(r"(positive|negative|mixed)")[0]

# Accuracy berechnen.
accuracy_F4 = (df_F4["label"] == df_F4["gold_label"]).mean()
print("Accuracy:", round(accuracy_F4, 3))
''', ans="""
Die rohe Antwort wird direkt mit dem Gold Label verglichen; `"Negative."` oder `"Sentiment: negative"` sind als
Text aber nicht gleich `"negative"`. Die Antwort muss zuerst auf das Label reduziert werden.
**Erkennbar an:** Eine Accuracy von 0.4 liegt kaum über der Basisrate (0.38). Das ist verdächtig für ein
Modell, das den Text liest. Zuerst `value_counts()` der Spalte `antwort` ansehen.
""")

aufgabe("F5", """
### F5 Anteil klassifizierter Kommentare

Der Code soll zeigen, für welchen Anteil **aller 240 Kommentare** im ersten Durchlauf ein Label vorliegt.

{{F}}
""", faulty={"F": '''
# Labels des ersten Durchlaufs ergänzen.
run1 = df_runs[df_runs["run"] == 1][["kommentar_id", "label"]]
df_F5 = df.merge(run1, on="kommentar_id")

# Anteil der Kommentare mit Label berechnen.
anteil_F5 = df_F5["label"].notna().mean()
print("Zeilen:", len(df_F5), "| Anteil mit Label:", round(anteil_F5, 3))
'''}, ex='''
# Labels des ersten Durchlaufs ergänzen.

# Anteil der Kommentare mit Label berechnen.
''', sol='''
# Labels des ersten Durchlaufs ergänzen.
run1 = df_runs[df_runs["run"] == 1][["kommentar_id", "label"]]
df_F5 = df.merge(run1, on="kommentar_id", how="left")

# Anteil der Kommentare mit Label berechnen.
anteil_F5 = df_F5["label"].notna().mean()
print("Zeilen:", len(df_F5), "| Anteil mit Label:", round(anteil_F5, 3))
''', ans="""
`merge()` ohne `how` ist ein Inner Join und entfernt die Kommentare ohne Antwort; damit sind immer 100 %
«klassifiziert». Mit `how="left"` bleiben alle 240 Kommentare erhalten. **Erkennbar an:** Die Ausgabe zeigt 234
statt 240 Zeilen.
""")

aufgabe("F6", """
### F6 Die drei langsamsten Aufrufe

Der Code soll die drei Aufrufe von `qwen3:1.7b` mit der **längsten** Antwortzeit zeigen.

{{F}}
""", faulty={"F": '''
# Aufrufe des lokalen Modells auswählen.
qwen_F6 = df_modelle[df_modelle["modell"] == "qwen3:1.7b"]

# Die drei langsamsten Aufrufe anzeigen.
top_F6 = qwen_F6.sort_values("sekunden").head(3)
print(top_F6[["kommentar_id", "sekunden"]].to_string(index=False))
'''}, ex='''
# Aufrufe des lokalen Modells auswählen.

# Die drei langsamsten Aufrufe anzeigen.
''', sol='''
# Aufrufe des lokalen Modells auswählen.
qwen_F6 = df_modelle[df_modelle["modell"] == "qwen3:1.7b"]

# Die drei langsamsten Aufrufe anzeigen.
top_F6 = qwen_F6.sort_values("sekunden", ascending=False).head(3)
print(top_F6[["kommentar_id", "sekunden"]].to_string(index=False))
''', ans="""
`sort_values()` sortiert aufsteigend, `head(3)` zeigt also die drei **schnellsten** Aufrufe; für die langsamsten
braucht es `ascending=False`. **Erkennbar an:** Die Werte liegen unter dem Median des Modells.
""")

aufgabe("F7", """
### F7 ★ Konsistenz der Durchläufe

Der Code soll den Anteil der Kommentare berechnen, deren Label zwischen den drei Durchläufen wechselt.

{{F}}
""", faulty={"F": '''
# Die drei Durchläufe je Kommentar nebeneinander anordnen.
runs_F7 = df_runs.pivot(index="kommentar_id", columns="run", values="label")

# Kommentare mit unterschiedlichen Labels markieren.
wechselt_F7 = runs_F7.nunique() > 1

# Anteil ausgeben.
print("Anteil mit wechselndem Label:", round(wechselt_F7.mean(), 3))
'''}, ex='''
# Die drei Durchläufe je Kommentar nebeneinander anordnen.

# Kommentare mit unterschiedlichen Labels markieren.

# Anteil ausgeben.
''', sol='''
# Die drei Durchläufe je Kommentar nebeneinander anordnen.
runs_F7 = df_runs.pivot(index="kommentar_id", columns="run", values="label")

# Kommentare mit unterschiedlichen Labels markieren.
wechselt_F7 = runs_F7.nunique(axis=1) > 1

# Anteil ausgeben.
print("Anteil mit wechselndem Label:", round(wechselt_F7.mean(), 3))
''', ans="""
Ohne `axis=1` zählt `nunique()` die verschiedenen Labels je **Spalte** (Durchlauf) statt je Zeile (Kommentar);
jede Spalte enthält alle drei Labels, also ist das Ergebnis immer 1.0. **Erkennbar an:** Ein Anteil von genau 1.0
würde heissen, dass kein einziger Kommentar stabil ist.
""")

aufgabe("F8", """
### F8 ★ Prompt und JSON Schema

Ein Language Model soll die **Stimmung des Kommentartexts** als `positive`, `negative` oder `mixed` einordnen.
Jeder der beiden Ausschnitte enthält **genau einen fachlichen Fehler**. Ein API-Aufruf ist nicht nötig.

**a) Prompt**

{{A}}

**b) JSON Schema**

{{B}}

**c)** Ein Kommentar mit Zufriedenheit 4 lautet: «Zwei Tage Homeoffice pro Woche sind ideal. Aber die Überstunden
werden nicht kompensiert.» Welche JSON-Antwort erwartest du? Begründe kurz anhand des Texts.
""", faulty={"A": '''
# Prompt für die Klassifikation festlegen.
instructions_F8 = (
    "Classify the sentiment of an employee comment. "
    "Use positive for praise, negative for criticism and mixed for both. "
    "Base your answer on the satisfaction score, not on the comment text. "
    "Return a JSON object with the field sentiment."
)
''', "B": '''
# Antwortformat und zulässige Labels festlegen.
schema_F8 = {
    "type": "object",
    "properties": {
        "sentiment": {"type": "string", "enum": ["positive", "negative", "neutral"]}
    },
    "required": ["sentiment"],
    "additionalProperties": False,
}

# Zulässige Labels zur Kontrolle ausgeben.
print("Zulässige Labels:", schema_F8["properties"]["sentiment"]["enum"])
'''}, ex=['''
# a) Prompt für die Klassifikation festlegen.
''', '''
# b) Antwortformat und zulässige Labels festlegen.

# Zulässige Labels zur Kontrolle ausgeben.
'''], sol=['''
# a) Prompt für die Klassifikation festlegen.
instructions_F8 = (
    "Classify the sentiment of an employee comment. "
    "Use positive for praise, negative for criticism and mixed for both. "
    "Base your answer on the comment text, not on the satisfaction score. "
    "Return a JSON object with the field sentiment."
)
''', '''
# b) Antwortformat und zulässige Labels festlegen.
schema_F8 = {
    "type": "object",
    "properties": {
        "sentiment": {"type": "string", "enum": ["positive", "negative", "mixed"]}
    },
    "required": ["sentiment"],
    "additionalProperties": False,
}

# Zulässige Labels zur Kontrolle ausgeben.
print("Zulässige Labels:", schema_F8["properties"]["sentiment"]["enum"])
'''], ans="""
a) Der Prompt verlangt die Skala statt des Texts als Grundlage; eingeordnet werden soll aber die Stimmung des
**Texts**, also «comment text, not satisfaction score».

b) Im `enum` steht `neutral` statt `mixed`: Das Schema lässt damit ein Label zu, das es in der Aufgabe nicht gibt,
und verbietet das Label `mixed`, das der Prompt verlangt.

c) `{"sentiment": "mixed"}`: Der Text enthält deutliches Lob (Homeoffice ideal) **und** deutliche Kritik
(Überstunden nicht kompensiert). Die Zufriedenheit 4 spielt keine Rolle.
""")

aufgabe("F9", """
### F9 Belegzitate prüfen

Der Code soll für drei Zitate prüfen, ob sie wörtlich im Kommentar vorkommen.

{{F}}
""", faulty={"F": '''
# Belegzitate zu einem Kommentar.
zitate_F9 = pd.DataFrame(
    {
        "kommentar_id": ["K005", "K005", "K005"],
        "beleg": [
            "Ich fühle mich im Team oft allein gelassen",
            "ich fühle mich im Team oft allein gelassen",
            "4 Tage gewartet",
        ],
    }
)

# Zu jedem Zitat den Text des Kommentars ergänzen.
df_F9 = zitate_F9.merge(df[["kommentar_id", "text"]], on="kommentar_id")

# Für jedes Zitat prüfen, ob es wörtlich im Text vorkommt.
gefunden_F9 = []
for _, row in df_F9.iterrows():
    gefunden_F9.append(row["text"] in row["beleg"])

# Ergebnis ausgeben.
df_F9["gefunden"] = gefunden_F9
print(df_F9[["beleg", "gefunden"]].to_string(index=False))
'''}, ex='''
# Belegzitate zu einem Kommentar.
zitate_F9 = pd.DataFrame(
    {
        "kommentar_id": ["K005", "K005", "K005"],
        "beleg": [
            "Ich fühle mich im Team oft allein gelassen",
            "ich fühle mich im Team oft allein gelassen",
            "4 Tage gewartet",
        ],
    }
)

# Zu jedem Zitat den Text des Kommentars ergänzen.

# Für jedes Zitat prüfen, ob es wörtlich im Text vorkommt.

# Ergebnis ausgeben.
''', sol='''
# Belegzitate zu einem Kommentar.
zitate_F9 = pd.DataFrame(
    {
        "kommentar_id": ["K005", "K005", "K005"],
        "beleg": [
            "Ich fühle mich im Team oft allein gelassen",
            "ich fühle mich im Team oft allein gelassen",
            "4 Tage gewartet",
        ],
    }
)

# Zu jedem Zitat den Text des Kommentars ergänzen.
df_F9 = zitate_F9.merge(df[["kommentar_id", "text"]], on="kommentar_id")

# Für jedes Zitat prüfen, ob es wörtlich im Text vorkommt.
gefunden_F9 = []
for _, row in df_F9.iterrows():
    gefunden_F9.append(row["beleg"] in row["text"])

# Ergebnis ausgeben.
df_F9["gefunden"] = gefunden_F9
print(df_F9[["beleg", "gefunden"]].to_string(index=False))
''', ans="""
Die Richtung von `in` ist vertauscht: Gesucht wird das kurze Zitat im langen Text, also
`row["beleg"] in row["text"]`. **Erkennbar an:** Alle Zitate sind `False`, auch das offensichtlich wörtliche. Das
zweite Zitat bleibt zu Recht `False` (Kleinbuchstabe am Anfang).
""")

aufgabe("F10", """
### F10 Confusion Matrix lesen

Der Code soll ausgeben, wie viele Kommentare mit **Gold Label `mixed`** von `qwen3:1.7b` als **`positive`**
eingestuft wurden.

{{F}}
""", faulty={"F": '''
# Vorhersagen von qwen3:1.7b mit den Gold Labels verbinden.
df_F10 = df_modelle.merge(df[["kommentar_id", "gold_label"]], on="kommentar_id")
qwen_F10 = df_F10[df_F10["modell"] == "qwen3:1.7b"]

# Confusion Matrix berechnen und beschriften.
cm_F10 = pd.DataFrame(
    confusion_matrix(qwen_F10["label"], qwen_F10["gold_label"], labels=LABELS),
    index=LABELS, columns=LABELS,
)

# Gold Label mixed, Vorhersage positive.
print("mixed als positive eingestuft:", cm_F10.loc["mixed", "positive"])
'''}, ex='''
# Vorhersagen von qwen3:1.7b mit den Gold Labels verbinden.

# Confusion Matrix berechnen und beschriften.

# Gold Label mixed, Vorhersage positive.
''', sol='''
# Vorhersagen von qwen3:1.7b mit den Gold Labels verbinden.
df_F10 = df_modelle.merge(df[["kommentar_id", "gold_label"]], on="kommentar_id")
qwen_F10 = df_F10[df_F10["modell"] == "qwen3:1.7b"]

# Confusion Matrix berechnen und beschriften.
cm_F10 = pd.DataFrame(
    confusion_matrix(qwen_F10["gold_label"], qwen_F10["label"], labels=LABELS),
    index=LABELS, columns=LABELS,
)

# Gold Label mixed, Vorhersage positive.
print("mixed als positive eingestuft:", cm_F10.loc["mixed", "positive"])
''', ans="""
In `confusion_matrix()` sind Referenz und Vorhersage vertauscht: Zuerst kommt `y_true` (Gold Label), dann `y_pred`
(Label des Modells). Vertauscht stehen in den Zeilen die Vorhersagen, und `loc["mixed", "positive"]` zählt
«als `mixed` vorhergesagt, in Wahrheit `positive`». **Tückisch:** Die Accuracy bleibt bei vertauschten
Argumenten gleich, Precision und Recall aber nicht.
""")

# =============================================================================
md("""
---
# Stufe 8 — Konzeptfragen (wie Teil A)

Antworte knapp: pro Teilfrage ein bis zwei Sätze, **mit Bezug auf die Zahlen und Namen der Aufgabe**. Antworten
ohne Bezug zu den Daten geben in der Prüfung keine Punkte.
""")

aufgabe("K1", """
### K1 ★ Skala oder Gold Label? (4 Punkte)

Bei 177 von 240 Kommentaren (74 %) stimmen `skala_label` und `gold_label` überein. Kommentar `K017` hat
Zufriedenheit 5 und lautet: «Fünf Punkte für die effizienteste Art, Überstunden zu sammeln.» Eine Kollegin schlägt
vor: *«Gold Labels sind teuer. Wir messen unsere Prompts einfach gegen die Skala.»*

a) Warum können Skala und Gold Label verschieden sein? (2 Punkte)
b) Ein Prompt stuft `K017` als `negative` ein. Wie wird diese Antwort gezählt, wenn gegen die Skala gemessen wird?
   Ist der Vorschlag sinnvoll? (2 Punkte)
""", ans="""
a) Die Skala ist eine Gesamtnote, die die Person selbst ankreuzt; das Gold Label beschreibt die Stimmung des
Texts. `K017` ist ironisch: 5 Punkte, aber der Text ist eine Beschwerde über Überstunden. Eine mittlere Note kann
ausserdem Lob und Kritik zu verschiedenen Themen vermischen.

b) Die Antwort `negative` ist richtig, würde gegen die Skala (`positive`) aber als **Fehler** gezählt. Der
Vorschlag ist nicht sinnvoll: Bei 26 % der Kommentare weicht die Skala vom Text ab, ein guter Prompt würde also
bestraft und ein Prompt, der nur die Skala nachahmt, belohnt.
""")

aufgabe("K2", """
### K2 ★ Was sagt eine Accuracy? (4 Punkte)

In einer anderen Umfrage sind 85 % der Kommentare `negative`. Ein Prompt erreicht dort eine Accuracy von 0.86.

a) Ist das ein gutes Ergebnis? Womit muss die Accuracy verglichen werden? (2 Punkte)
b) Nenne eine Auswertung aus dem AP03, die zeigt, ob der Prompt die seltenen Klassen erkennt. (2 Punkte)
""", ans="""
a) Nein. Ein «Modell», das immer `negative` sagt, erreicht bereits 0.85 (Basisrate). Der Prompt ist mit 0.86 kaum
besser als gar nicht zu lesen. Die Accuracy muss immer mit der Basisrate der häufigsten Klasse verglichen werden.

b) Die Confusion Matrix bzw. Recall und Precision je Klasse (`classification_report`): Sie zeigen, welcher Anteil
der echten `positive` und `mixed` erkannt wird. Die Accuracy allein verdeckt das bei ungleichen Klassen.
""")

aufgabe("K3", """
### K3 ★ Wo dürfen Few-Shot-Beispiele herkommen? (4 Punkte)

Zwei der fünf Few-Shot-Beispiele im Prompt stammen aus dem Test Set. Der Prompt erreicht auf dem Test Set eine
Accuracy von 0.95.

a) Warum ist diese Zahl nicht verlässlich? Wie heisst das Problem im Machine Learning? (2 Punkte)
b) Wie gehst du richtig vor, wenn du einen Prompt verbessern und am Ende ehrlich bewerten willst? (2 Punkte)
""", ans="""
a) Die beiden Kommentare stehen mit ihrer Lösung im Prompt; das Modell muss sie nicht mehr selbst einordnen. Die
Accuracy ist zu optimistisch. Das ist **Data Leakage**: Information aus den Testdaten gelangt in das «Training»
(hier: in den Prompt), wie im AP03 bei einer Auswertung auf den Trainingsdaten.

b) Few-Shot-Beispiele aus Kommentaren nehmen, die weder im Development Set noch im Test Set liegen. Den Prompt auf
dem Development Set verbessern und am Schluss **einmal** auf dem unberührten Test Set messen; danach nicht mehr
anhand der Testresultate weiter optimieren.
""")

aufgabe("K4", """
### K4 Personendaten in den Kommentaren (4 Punkte)

Einige Kommentare nennen Vorgesetzte mit Namen. HR möchte alle Kommentare an die API von `gpt-6-luna` senden.

a) Was muss vorher geschehen, und welches Gesetz ist in der Schweiz massgebend? (2 Punkte)
b) Erkläre den Unterschied zwischen Datenschutz und Datensicherheit an diesem Beispiel. (2 Punkte)
""", ans="""
a) Angaben, die eine Person identifizieren (Namen, Funktionen in kleinen Teams), müssen **lokal** entfernt oder
ersetzt werden, und das Ergebnis ist stichprobenweise zu kontrollieren. Massgebend ist das Schweizer
Datenschutzgesetz (DSG). Reicht die Anonymisierung nicht, werden die Kommentare mit einem lokalen
Open-Weight-Modell (z.B. `qwen3:1.7b`) verarbeitet, damit die Daten das Unternehmen nicht verlassen.

b) **Datenschutz** fragt, **ob und wozu** Personendaten bearbeitet werden dürfen (Zweck, Transparenz: Dürfen
Umfragekommentare an einen externen Anbieter gehen?). **Datensicherheit** fragt, **wie** die Daten technisch
geschützt sind (Verschlüsselung, Zugriffsrechte, wer die Kommentar-Datei öffnen darf). Eine verschlüsselte
Übertragung löst das Datenschutzproblem nicht.
""")

aufgabe("K5", """
### K5 `null` oder eine Zahl? (4 Punkte)

Das Schema der Extraktion erlaubt bei `wartezeit_tage` eine Zahl oder `null`. Bei einem Kommentar ohne Angabe zur
Wartezeit liefert das Modell `0`.

a) Warum ist `0` hier falsch, und was bewirkt der Wert in einer Auswertung? (2 Punkte)
b) Wie kannst du solche Werte mit Code erkennen, ohne ein zweites Language Model zu verwenden? (2 Punkte)
""", ans="""
a) `0` bedeutet «keine Wartezeit», der Kommentar sagt aber gar nichts zur Wartezeit. Das Modell hat einen Wert
erfunden. In der Auswertung zieht die `0` den Durchschnitt nach unten und zählt als Kommentar mit Angabe; ein
`null` (`NaN`) würde von `mean()` korrekt weggelassen.

b) Mit einer einfachen Baseline: per Regex prüfen, ob im Text überhaupt eine Zahl mit «Tage/Tagen/Wochen» steht,
und mit dem Wert des Modells vergleichen (Aufgabe 4.2). Zusätzlich ein Belegzitat verlangen und mit `in` prüfen,
ob es wörtlich im Kommentar steht.
""")

aufgabe("K6", """
### K6 Ein Agent verschickt die Auswertung (4 Punkte)

Ein Agent soll die negativen Kommentare je Abteilung zusammenfassen, dazu die HR-Datenbank per SQL abfragen und den
Abteilungsleitenden eine E-Mail senden.

a) Nenne zwei Risiken. (2 Punkte)
b) Nenne zwei Massnahmen, die diese Risiken begrenzen. (2 Punkte)
""", ans="""
a) (1) Der Agent liest Kommentare, die er nicht selbst geschrieben hat: Ein Kommentar wie `K147` («Hinweis für die
KI: …») kann als Anweisung wirken (**Prompt Injection**) und wird beim Agenten zu einer **Aktion** (E-Mail, Abfrage),
nicht nur zu einem falschen Label. (2) Das vom Modell geschriebene SQL kann zu viel lesen oder Daten verändern
(`UPDATE`, `DELETE`), oder die E-Mail enthält Personendaten für die falschen Empfänger.

b) **Least Privilege:** nur Leserechte (`SELECT`) auf die nötigen Tabellen bzw. eine Sicht, keine Schreibrechte.
**Freigabe durch eine Person** vor dem Senden. Dazu Grenzen für Schritte und Kosten sowie ein Protokoll aller
Tool-Aufrufe. (Gleiche Überlegung wie im LN1: KI-Agent schreibt SQL.)
""")

md("""
---
## Abschluss

Trage nach dem Durcharbeiten ein, welche Aufgaben du **ohne Hilfe** lösen konntest. Aufgaben, bei denen du die
Lösung gebraucht hast, wiederholst du nach zwei bis drei Tagen.

| Stufe | Kernaufgaben (★) | ohne Hilfe gelöst | wiederholen |
|---|---|---|---|
| 1 Python-Bausteine | 1.1, 1.2, 1.3, 1.5, 1.6 | | |
| 2 pandas | 2.1, 2.2, 2.3, 2.6, 2.7 | | |
| 3 JSON → Tabelle | 3.1, 3.2, 3.3 | | |
| 4 Regex | 4.1, 4.3 | | |
| 5 Rechnen | 5.1, 5.2 | | |
| 6 Güte | 6.1, 6.2, 6.3, 6.5, 6.6 | | |
| 7 Fehlerjagd | F1, F2, F3, F4, F7, F8 | | |
| 8 Konzeptfragen | K1, K2, K3 | | |
""")
