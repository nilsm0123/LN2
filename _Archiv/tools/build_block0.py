"""Baut Block 0: 01_Python_fuer_LN2 (Übungen und Lösungen).

Aufruf: python tools/build_block0.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nbbau import Inhalt, baue_paar  # noqa: E402

ORDNER = Path(__file__).resolve().parents[1] / "01_Python_fuer_LN2"
I = Inhalt()

SETUP = '''
# Benötigte Bibliotheken importieren.
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score

# Datenordner suchen (HR-Daten der AlpenTech AG aus 00_LN1_Transfer).
DATA = next(
    p / "00_LN1_Transfer" / "data"
    for p in [Path.cwd(), *Path.cwd().parents]
    if (p / "00_LN1_Transfer" / "data").exists()
)

df = pd.read_csv(DATA / "kommentare.csv")
df_runs = pd.read_csv(DATA / "llm_runs.csv")
df_modelle = pd.read_csv(DATA / "modellvergleich.csv")
df_frei = pd.read_csv(DATA / "llm_freitext.csv")

PROMPT_TOKENS = 185
PRICE_INPUT_PER_M = 0.10
PRICE_OUTPUT_PER_M = 0.50
LABELS = ["positive", "negative", "mixed"]
print(df.shape, df_runs.shape, df_modelle.shape, df_frei.shape)
'''.strip()

I.md("""
# Block 0 · Python für LN2: Zusatzübungen{{ZUSATZ}}

**Voraussetzung:** `00_LN1_Transfer`, Stufen 1–5. Diese Übungen wiederholen dieselben Werkzeuge in **neuen
Varianten**, damit du die Muster nicht nur wiedererkennst, sondern selbst schreiben kannst.

| Teil | Inhalt | Aufgaben | Richtzeit |
|---|---|---|---|
| A | Python ohne pandas: Funktionen, Schleifen, Dictionaries, JSON | P01–P10 | 75 Min. |
| B | pandas mit den Kommentar-Daten | P11–P20 | 90 Min. |
| C | Mini-Fehlerjagd | FJ1–FJ4 | 25 Min. |

**Niveau:** ● = Grundmuster (1–3 Zeilen) · ●● = Prüfungsniveau (wie Teil C der Prüfung).
**Meilenstein:** 15 der 20 Aufgaben P01–P20 ohne Blick in die Lösungen.

Nachschlagen: Projektdokument «LN2 – Theorie 0: Transfer aus LN1» und `02_W10_LLM_Prompting/AP1_Rezepte.ipynb`.
""")
I.md("## Setup (vorgegeben)")
I.setup()

I.md("---\n# Teil A — Python ohne pandas")

I.aufgabe("P01", """
### P01 ● Eine Kostenfunktion schreiben

Schreibe `kosten(tokens, preis_pro_million)`: Die Funktion gibt die Kosten in USD zurück.
""", ex='''
def kosten(tokens, preis_pro_million):
    ...  # TODO


# Vorgegeben: Funktion testen.
print(kosten(250_000, 0.10))
print(kosten(1_000_000, 0.50))
print(round(kosten(65_830, 0.10), 6))
''', sol='''
def kosten(tokens, preis_pro_million):
    # Tokens in Millionen umrechnen, dann mit dem Preis pro Million multiplizieren.
    return tokens / 1_000_000 * preis_pro_million


# Vorgegeben: Funktion testen.
print(kosten(250_000, 0.10))
print(kosten(1_000_000, 0.50))
print(round(kosten(65_830, 0.10), 6))
assert abs(kosten(250_000, 0.10) - 0.025) < 1e-12
''')

I.aufgabe("P02", """
### P02 ● Ergebnis sauber ausgeben (f-String)

Gib für jedes Modell eine Zeile aus, z.B. `gpt-6-luna: Accuracy 0.967, 1.2 s`. Die Accuracy mit 3, die Sekunden
mit 1 Nachkommastelle.
""", ex='''
ergebnisse = {"gpt-6-luna": (0.96666, 1.2212), "qwen3:1.7b": (0.81666, 6.2318)}

for modell, (accuracy, sekunden) in ergebnisse.items():
    print(...)  # TODO: f-String
''', sol='''
ergebnisse = {"gpt-6-luna": (0.96666, 1.2212), "qwen3:1.7b": (0.81666, 6.2318)}

for modell, (accuracy, sekunden) in ergebnisse.items():
    # :.3f = drei Nachkommastellen, :.1f = eine.
    print(f"{modell}: Accuracy {accuracy:.3f}, {sekunden:.1f} s")
''')

I.aufgabe("P03", """
### P03 ● Skala in ein Label übersetzen (`if`/`elif`/`else`)

Schreibe `skala_zu_label(wert)`: 1–2 → `negative`, 3 → `mixed`, 4–5 → `positive`.
""", ex='''
def skala_zu_label(wert):
    ...  # TODO


print([skala_zu_label(w) for w in [1, 2, 3, 4, 5]])
''', sol='''
def skala_zu_label(wert):
    if wert <= 2:
        return "negative"
    elif wert == 3:
        return "mixed"
    else:
        return "positive"


print([skala_zu_label(w) for w in [1, 2, 3, 4, 5]])
assert skala_zu_label(3) == "mixed"
''')

I.aufgabe("P04", """
### P04 ● Chat-Verlauf: Tokens summieren

Jeder Turn ist ein Dictionary. a) Summiere die Input-Tokens aller Aufrufe mit einer Schleife. b) Erstelle die
Liste der letzten zwei Turns (Slicing).
""", ex='''
turns = [
    {"turn": 1, "frage": "Wie viele Ferientage habe ich?", "input_tokens": 212},
    {"turn": 2, "frage": "Und mit 50 Jahren?", "input_tokens": 266},
    {"turn": 3, "frage": "Kann ich Ferien übertragen?", "input_tokens": 341},
    {"turn": 4, "frage": "Was hatte ich zuerst gefragt?", "input_tokens": 409},
]

# a) Summe mit Schleife.
total = 0
for t in turns:
    ...  # TODO
print("Total:", total)

# b) Die letzten zwei Turns.
letzte = ...  # TODO
print([t["turn"] for t in letzte])
''', sol='''
turns = [
    {"turn": 1, "frage": "Wie viele Ferientage habe ich?", "input_tokens": 212},
    {"turn": 2, "frage": "Und mit 50 Jahren?", "input_tokens": 266},
    {"turn": 3, "frage": "Kann ich Ferien übertragen?", "input_tokens": 341},
    {"turn": 4, "frage": "Was hatte ich zuerst gefragt?", "input_tokens": 409},
]

# a) Summe mit Schleife (Akkumulator-Muster).
total = 0
for t in turns:
    total += t["input_tokens"]
print("Total:", total)

# b) Die letzten zwei Turns: negatives Slicing zählt von hinten.
letzte = turns[-2:]
print([t["turn"] for t in letzte])
''', ans="""
Sendet die Anwendung nur die letzten zwei Turns mit, sinken die Input-Tokens. Die Frage aus Turn 4 («Was hatte ich
zuerst gefragt?») kann das Modell dann aber nicht mehr beantworten: Turn 1 fehlt im Input.
""")

I.aufgabe("P05", """
### P05 ● Labels zählen und das häufigste finden

a) Zähle die Labels mit einem Dictionary. b) Bestimme das häufigste Label.
""", ex='''
labels = ["negative", "mixed", "negative", "positive", "negative", "mixed"]

# a) Zählen.
zaehler = {}
for l in labels:
    ...  # TODO
print(zaehler)

# b) Häufigstes Label.
haeufigstes = ...  # TODO
print(haeufigstes)
''', sol='''
labels = ["negative", "mixed", "negative", "positive", "negative", "mixed"]

# a) Zählen.
zaehler = {}
for l in labels:
    zaehler[l] = zaehler.get(l, 0) + 1
print(zaehler)

# b) Häufigstes Label: max() über die Schlüssel, verglichen wird der zugehörige Wert.
haeufigstes = max(zaehler, key=zaehler.get)
print(haeufigstes)
''')

I.aufgabe("P06", """
### P06 ●● Konsistenz und Mehrheitsentscheid von Hand

Jeder Kommentar hat fünf Labels aus fünf Durchläufen. Schreibe

- `ist_stabil(labels)`: `True`, wenn alle Labels gleich sind (Tipp: `set`),
- `mehrheit(labels)`: das häufigste Label.

Berechne danach den Anteil der Kommentare mit wechselndem Label.
""", ex='''
durchlaeufe = {
    "K001": ["negative", "negative", "negative", "negative", "negative"],
    "K002": ["mixed", "positive", "mixed", "mixed", "negative"],
    "K003": ["positive", "positive", "positive", "positive", "positive"],
    "K004": ["negative", "mixed", "negative", "negative", "negative"],
}


def ist_stabil(labels):
    ...  # TODO


def mehrheit(labels):
    ...  # TODO


for kid, labels in durchlaeufe.items():
    print(kid, ist_stabil(labels), mehrheit(labels))

anteil_wechselnd = ...  # TODO
print("Anteil mit wechselndem Label:", anteil_wechselnd)
''', sol='''
durchlaeufe = {
    "K001": ["negative", "negative", "negative", "negative", "negative"],
    "K002": ["mixed", "positive", "mixed", "mixed", "negative"],
    "K003": ["positive", "positive", "positive", "positive", "positive"],
    "K004": ["negative", "mixed", "negative", "negative", "negative"],
}


def ist_stabil(labels):
    # Ein set enthält jeden Wert nur einmal: Länge 1 heisst, alle Labels sind gleich.
    return len(set(labels)) == 1


def mehrheit(labels):
    # count() zählt, wie oft ein Label in der Liste vorkommt.
    return max(set(labels), key=labels.count)


for kid, labels in durchlaeufe.items():
    print(kid, ist_stabil(labels), mehrheit(labels))

# Anzahl nicht stabiler Kommentare geteilt durch die Anzahl Kommentare.
wechselnd = [kid for kid, labels in durchlaeufe.items() if not ist_stabil(labels)]
anteil_wechselnd = len(wechselnd) / len(durchlaeufe)
print("Anteil mit wechselndem Label:", anteil_wechselnd)
''', ans="""
`len(set(labels))` ist von Hand dasselbe wie `nunique()` in pandas: die Anzahl **verschiedener** Werte.
""")

I.aufgabe("P07", """
### P07 ● Zitate prüfen mit `zip`

Prüfe für jedes Paar aus Zitat und Text, ob das Zitat wörtlich im Text vorkommt. Berechne den Anteil gefundener
Zitate.
""", ex='''
zitate = ["Die Gleitzeit funktioniert", "die gleitzeit funktioniert", "kaum Feedback", "selten Feedback"]
texte = [
    "Die Gleitzeit funktioniert sehr gut.",
    "Die Gleitzeit funktioniert sehr gut.",
    "Mein Chef gibt kaum Feedback.",
    "Mein Chef gibt kaum Feedback.",
]

gefunden = []
for zitat, text in zip(zitate, texte):
    ...  # TODO
print(gefunden)
print("Anteil:", ...)  # TODO
''', sol='''
zitate = ["Die Gleitzeit funktioniert", "die gleitzeit funktioniert", "kaum Feedback", "selten Feedback"]
texte = [
    "Die Gleitzeit funktioniert sehr gut.",
    "Die Gleitzeit funktioniert sehr gut.",
    "Mein Chef gibt kaum Feedback.",
    "Mein Chef gibt kaum Feedback.",
]

gefunden = []
for zitat, text in zip(zitate, texte):      # zip liefert die Paare nacheinander
    gefunden.append(zitat in text)
print(gefunden)
print("Anteil:", sum(gefunden) / len(gefunden))   # True zählt als 1
''')

I.aufgabe("P08", """
### P08 ●● Ein Schema für die Extraktion prüfen und korrigieren

a) Welche Felder sind Pflicht (`required`)? b) Welche Typen sind für `wartezeit_tage` erlaubt? c) Das Schema
erlaubt bei `wartezeit_tage` kein `null`. Korrigiere das Schema. d) Prüfe mit einer Schleife, ob jedes Pflichtfeld
in der Antwort vorhanden ist.
""", ex='''
schema = {
    "type": "object",
    "properties": {
        "sentiment": {"type": "string", "enum": ["positive", "negative", "mixed"]},
        "wartezeit_tage": {"type": ["number"]},
    },
    "required": ["sentiment", "wartezeit_tage"],
    "additionalProperties": False,
}
antwort = {"sentiment": "negative"}

print("a)", ...)  # TODO
print("b)", ...)  # TODO

# c) null erlauben.
...  # TODO
print("c)", schema["properties"]["wartezeit_tage"]["type"])

# d) Fehlende Pflichtfelder sammeln.
fehlend = []
for feld in schema["required"]:
    ...  # TODO
print("d) fehlend:", fehlend)
''', sol='''
schema = {
    "type": "object",
    "properties": {
        "sentiment": {"type": "string", "enum": ["positive", "negative", "mixed"]},
        "wartezeit_tage": {"type": ["number"]},
    },
    "required": ["sentiment", "wartezeit_tage"],
    "additionalProperties": False,
}
antwort = {"sentiment": "negative"}

print("a)", schema["required"])
print("b)", schema["properties"]["wartezeit_tage"]["type"])

# c) null erlauben: den Typ um "null" ergänzen.
schema["properties"]["wartezeit_tage"]["type"].append("null")
print("c)", schema["properties"]["wartezeit_tage"]["type"])

# d) Fehlende Pflichtfelder sammeln: "feld in antwort" prüft die Schlüssel.
fehlend = []
for feld in schema["required"]:
    if feld not in antwort:
        fehlend.append(feld)
print("d) fehlend:", fehlend)
''', ans="""
Ohne `null` müsste das Modell bei jedem Kommentar eine Zahl liefern, auch wenn keine Wartezeit erwähnt ist: Es
würde einen Wert erfinden.
""")

I.aufgabe("P09", """
### P09 ●● Mehrere JSON-Antworten verarbeiten

Verarbeite die Liste der Antworten: a) Zähle die ungültigen Antworten. b) Sammle die `sentiment`-Werte der gültigen
Antworten in einer Liste. c) Wie viele gültige Antworten haben ein Label, das nicht in `LABELS` steht?
""", ex='''
antworten = [
    '{"sentiment": "negative"}',
    '{"sentiment": "mixed"}',
    '{"sentiment": "neg',
    '{"sentiment": "neutral"}',
    'I cannot answer that.',
    '{"sentiment": "positive"}',
]

ungueltig = 0
sentiments = []
for text in antworten:
    ...  # TODO: try / except

print("a)", ungueltig)
print("b)", sentiments)
print("c)", ...)  # TODO
''', sol='''
antworten = [
    '{"sentiment": "negative"}',
    '{"sentiment": "mixed"}',
    '{"sentiment": "neg',
    '{"sentiment": "neutral"}',
    'I cannot answer that.',
    '{"sentiment": "positive"}',
]

ungueltig = 0
sentiments = []
for text in antworten:
    try:
        antwort = json.loads(text)
    except json.JSONDecodeError:
        ungueltig += 1
        continue                       # weiter mit der nächsten Antwort
    sentiments.append(antwort["sentiment"])

print("a)", ungueltig)
print("b)", sentiments)
print("c)", len([s for s in sentiments if s not in LABELS]))
''', ans="""
Zwei verschiedene Probleme: **ungültiges JSON** (Form kaputt, z.B. abgeschnitten) und **gültiges JSON mit
unzulässigem Label** (`neutral`). Ein JSON Schema mit `enum` verhindert beides, aber nicht ein falsches zulässiges
Label.
""")

I.aufgabe("P10", """
### P10 ● Vorhersage: Was gibt der Code aus?

Schreibe zuerst deine Vorhersage für jede Zeile auf, führe dann die Zelle aus.
""", ex='''
werte = [True, False, True, True]
print("1:", sum(werte))
print("2:", sum(werte) / len(werte))
print("3:", len(set(["mixed", "mixed", "negative"])))
print("4:", "mixed" in {"sentiment": "mixed"})
print("5:", 480_000 / 1_000_000 * 0.10)
print("6:", [1, 2, 3][-1], "Team"[0], {"a": [10, 20]}["a"][1])
''', sol='''
werte = [True, False, True, True]
print("1:", sum(werte))
print("2:", sum(werte) / len(werte))
print("3:", len(set(["mixed", "mixed", "negative"])))
print("4:", "mixed" in {"sentiment": "mixed"})
print("5:", 480_000 / 1_000_000 * 0.10)
print("6:", [1, 2, 3][-1], "Team"[0], {"a": [10, 20]}["a"][1])
''', ans="""
1. `3`: `True` zählt als 1. 2. `0.75`: der Anteil `True`. 3. `2`: zwei verschiedene Werte. 4. `False`: `in` prüft bei
einem Dictionary die **Schlüssel**, nicht die Werte. 5. `0.048`: 0.48 Millionen Tokens mal USD 0.10. 6. `3 T 20`: letztes Element, erstes Zeichen, zweites Element der Liste unter `a`.
""", exp=False)

I.md("---\n# Teil B — pandas mit den Kommentar-Daten")

I.aufgabe("P11", """
### P11 ● Filtern und Anteil

a) Wie viele Kommentare aus der Abteilung `IT` haben das Gold Label `mixed`? b) Welcher Anteil der IT-Kommentare
ist das (3 Stellen)?
""", ex='''
it = ...  # TODO: Kommentare der IT
print("a)", ...)  # TODO
print("b)", ...)  # TODO
''', sol='''
it = df[df["abteilung"] == "IT"]
print("a)", (it["gold_label"] == "mixed").sum())
print("b)", round((it["gold_label"] == "mixed").mean(), 3))
''')

I.aufgabe("P12", """
### P12 ●● Kosten je Kommentar

Erstelle in einer Kopie die Spalten `input_tokens` (Prompt + Kommentar) und `kosten_usd` (nur Input). Zeige
`kommentar_id`, `input_tokens` und `kosten_usd` der drei teuersten Kommentare und die Summe aller Kosten (6 Stellen).
""", ex='''
d = df.copy()
d["input_tokens"] = ...  # TODO
d["kosten_usd"] = ...  # TODO

print(...)  # TODO: die drei teuersten
print("Summe:", ...)  # TODO
''', sol='''
d = df.copy()
d["input_tokens"] = d["n_tokens"] + PROMPT_TOKENS
d["kosten_usd"] = d["input_tokens"] / 1_000_000 * PRICE_INPUT_PER_M

print(d.sort_values("kosten_usd", ascending=False).head(3)[
    ["kommentar_id", "input_tokens", "kosten_usd"]].to_string(index=False))
print("Summe:", round(d["kosten_usd"].sum(), 6))
''')

I.aufgabe("P13", """
### P13 ● Länge der Kommentare je Gold Label

Berechne je `gold_label` die Anzahl Kommentare sowie Mittelwert und Median von `n_tokens` (1 Stelle).
""", ex='''
print(...)  # TODO: groupby und agg
''', sol='''
print(df.groupby("gold_label")["n_tokens"].agg(["count", "mean", "median"]).round(1))
''', ans="Kommentare mit `mixed` sind länger: Sie enthalten Lob **und** Kritik, also mindestens zwei Aussagen.")

I.aufgabe("P14", """
### P14 ●● Accuracy je Modell ohne `accuracy_score`

Verbinde `df_modelle` mit den Gold Labels, erstelle die Spalte `richtig` und berechne je Modell die Anzahl
Kommentare, die Anzahl richtiger Labels und die Accuracy (3 Stellen).
""", ex='''
dm = ...  # TODO: merge
dm["richtig"] = ...  # TODO
print(...)  # TODO: groupby mit count, sum, mean
''', sol='''
dm = df_modelle.merge(df[["kommentar_id", "gold_label"]], on="kommentar_id")
dm["richtig"] = dm["label"] == dm["gold_label"]
print(dm.groupby("modell")["richtig"].agg(["count", "sum", "mean"]).round(3))
''')

I.aufgabe("P15", """
### P15 ●● Zwei Modelle nebeneinander stellen

Stelle die Labels der beiden Modelle nebeneinander (eine Zeile je Kommentar, eine Spalte je Modell). Bei welchem
Anteil der 60 Kommentare vergeben beide Modelle dasselbe Label (3 Stellen)?
""", ex='''
breit = ...  # TODO: pivot
print(breit.head(3))

einig = ...  # TODO
print("Anteil einig:", round(einig.mean(), 3))
''', sol='''
breit = df_modelle.pivot(index="kommentar_id", columns="modell", values="label")
print(breit.head(3))

einig = breit["gpt-6-luna"] == breit["qwen3:1.7b"]
print("Anteil einig:", round(einig.mean(), 3))
''', ans="""
Zwei Spalten vergleichst du direkt mit `==`. `nunique(axis=1) == 1` liefert dasselbe und funktioniert auch bei
mehr als zwei Spalten.
""")

I.aufgabe("P16", """
### P16 ●● Wer hat recht, wenn die Modelle uneinig sind?

Verwende nur die Kommentare, bei denen die beiden Modelle **verschiedene** Labels vergeben. Wie oft hat dort
`gpt-6-luna` recht, wie oft `qwen3:1.7b`, wie oft keines?
""", ex='''
# Vorgegeben: Labels nebeneinander, Gold Label ergänzt.
breit = df_modelle.pivot(index="kommentar_id", columns="modell", values="label").reset_index()
breit = breit.merge(df[["kommentar_id", "gold_label"]], on="kommentar_id")

uneinig = ...  # TODO
print("Uneinig:", len(uneinig))
print("luna richtig:", ...)   # TODO
print("qwen richtig:", ...)   # TODO
print("keines richtig:", ...)  # TODO
''', sol='''
# Vorgegeben: Labels nebeneinander, Gold Label ergänzt.
breit = df_modelle.pivot(index="kommentar_id", columns="modell", values="label").reset_index()
breit = breit.merge(df[["kommentar_id", "gold_label"]], on="kommentar_id")

uneinig = breit[breit["gpt-6-luna"] != breit["qwen3:1.7b"]]
luna_ok = uneinig["gpt-6-luna"] == uneinig["gold_label"]
qwen_ok = uneinig["qwen3:1.7b"] == uneinig["gold_label"]
print("Uneinig:", len(uneinig))
print("luna richtig:", luna_ok.sum())
print("qwen richtig:", qwen_ok.sum())
print("keines richtig:", (~luna_ok & ~qwen_ok).sum())
''')

I.aufgabe("P17", """
### P17 ● Kreuztabelle: Gold Label und Vorhersage

Erstelle mit `pd.crosstab()` die Kreuztabelle aus Gold Label (Zeilen) und Label von `gpt-6-luna`, Durchlauf 1
(Spalten).
""", ex='''
# Vorgegeben: Durchlauf 1 mit Gold Labels.
d = df_runs[df_runs["run"] == 1].merge(df[["kommentar_id", "gold_label"]], on="kommentar_id")

print(...)  # TODO
''', sol='''
# Vorgegeben: Durchlauf 1 mit Gold Labels.
d = df_runs[df_runs["run"] == 1].merge(df[["kommentar_id", "gold_label"]], on="kommentar_id")

# Erste Angabe = Zeilen, zweite Angabe = Spalten.
print(pd.crosstab(d["gold_label"], d["label"]))
''', ans="""
Das ist dieselbe Information wie `confusion_matrix()`, nur direkt beschriftet und alphabetisch sortiert. Die
meisten Fehler betreffen `mixed`.
""")

I.aufgabe("P18", """
### P18 ● Labels je Durchlauf

Wie oft kommt jedes Label in jedem der drei Durchläufe vor? Erstelle eine Tabelle mit den Durchläufen als Zeilen
und den Labels als Spalten.
""", ex='''
print(...)  # TODO
''', sol='''
print(pd.crosstab(df_runs["run"], df_runs["label"]))
''', ans="""
Die Verteilung der Labels ist in jedem Durchlauf ähnlich. Das heisst **nicht**, dass die Durchläufe konsistent
sind: Einzelne Kommentare können das Label wechseln, ohne dass sich die Summen stark ändern. Konsistenz muss je
Kommentar gemessen werden (`pivot` und `nunique(axis=1)`).
""")

I.aufgabe("P19", """
### P19 ●● Kommentare ohne Antwort finden

Bei einigen Kommentaren kam vom Modell keine Antwort zurück: Sie fehlen in `df_runs`. Finde ihre IDs **ohne**
`merge` (Tipp: `isin` und `~`) und zeige, aus welchen Abteilungen sie stammen.
""", ex='''
ohne = ...  # TODO
print(ohne[["kommentar_id", "abteilung"]].to_string(index=False))
''', sol='''
# ~ kehrt um: Kommentare, deren ID NICHT in df_runs vorkommt.
ohne = df[~df["kommentar_id"].isin(df_runs["kommentar_id"])]
print(ohne[["kommentar_id", "abteilung"]].to_string(index=False))
''')

I.aufgabe("P20", """
### P20 ●● Prüfungsnah: Sind stabile Kommentare häufiger richtig?

Ergänze die drei Stellen mit `# TODO`. Die Ausgabe zeigt die Accuracy (Durchlauf 1) getrennt für Kommentare mit
stabilem und mit wechselndem Label.
""", ex='''
# Vorgegeben: Durchläufe nebeneinander anordnen.
runs_P20 = df_runs.pivot(index="kommentar_id", columns="run", values="label")

# Kommentare mit wechselndem Label markieren.
runs_P20["wechselt"] = ...  # TODO

# Gold Labels ergänzen.
d_P20 = ...  # TODO: runs_P20.reset_index() mit df verbinden

# Label des ersten Durchlaufs (Spalte 1) mit dem Gold Label vergleichen.
d_P20["richtig"] = ...  # TODO

# Vorgegeben: Accuracy je Gruppe ausgeben.
print(d_P20.groupby("wechselt")["richtig"].agg(["count", "mean"]).round(3))
''', sol='''
# Vorgegeben: Durchläufe nebeneinander anordnen.
runs_P20 = df_runs.pivot(index="kommentar_id", columns="run", values="label")

# Kommentare mit wechselndem Label markieren.
runs_P20["wechselt"] = runs_P20.nunique(axis=1) > 1

# Gold Labels ergänzen.
d_P20 = runs_P20.reset_index().merge(df[["kommentar_id", "gold_label"]], on="kommentar_id")

# Label des ersten Durchlaufs (Spalte 1) mit dem Gold Label vergleichen.
d_P20["richtig"] = d_P20[1] == d_P20["gold_label"]

# Vorgegeben: Accuracy je Gruppe ausgeben.
print(d_P20.groupby("wechselt")["richtig"].agg(["count", "mean"]).round(3))
''', ans="""
Kommentare mit wechselndem Label sind deutlich seltener richtig: Wechselnde Labels sind ein Warnsignal und ein
guter Anlass für eine Prüfung durch eine Person. Aber auch stabile Labels sind nicht alle richtig (konsistent ≠
korrekt).
""")

I.md("""
---
# Teil C — Mini-Fehlerjagd

Jeder Ausschnitt enthält **genau einen Fehler** und läuft ohne Fehlermeldung. Korrigiere und begründe in einem Satz.
""")

I.aufgabe("FJ1", """
### FJ1 Input-Tokens

Der Code soll die Input-Tokens für alle 240 Kommentare berechnen.

{{F}}
""", faulty={"F": '''
# Input-Tokens aller Aufrufe berechnen.
input_tokens_FJ1 = df["n_tokens"].mean() + PROMPT_TOKENS * len(df)
print("Input-Tokens:", round(input_tokens_FJ1))
'''}, ex="# Input-Tokens aller Aufrufe berechnen.\n", sol='''
# Input-Tokens aller Aufrufe berechnen.
input_tokens_FJ1 = df["n_tokens"].sum() + PROMPT_TOKENS * len(df)
print("Input-Tokens:", round(input_tokens_FJ1))
''', ans="`mean()` statt `sum()`: Addiert wurde der Durchschnitt eines Kommentars statt der Summe aller Kommentare.")

I.aufgabe("FJ2", """
### FJ2 Anteil ungültiger Antworten

Der Code soll den **Anteil** der freien Antworten ohne zulässiges Label ausgeben.

{{F}}
""", faulty={"F": '''
# Label aus der Antwort herausziehen.
label_FJ2 = df_frei["antwort"].str.lower().str.extract(r"(positive|negative|mixed)")[0]

# Anteil ohne zulässiges Label ausgeben.
print("Anteil ungültig:", label_FJ2.isna().sum())
'''}, ex='''
# Label aus der Antwort herausziehen.

# Anteil ohne zulässiges Label ausgeben.
''', sol='''
# Label aus der Antwort herausziehen.
label_FJ2 = df_frei["antwort"].str.lower().str.extract(r"(positive|negative|mixed)")[0]

# Anteil ohne zulässiges Label ausgeben.
print("Anteil ungültig:", round(label_FJ2.isna().mean(), 3))
''', ans="`sum()` liefert die **Anzahl**, verlangt ist der Anteil: `mean()`. Erkennbar daran, dass ein Anteil nicht grösser als 1 sein kann.")

I.aufgabe("FJ3", """
### FJ3 Accuracy über alle Kommentare

Der Code soll die Accuracy des **ersten Durchlaufs** berechnen.

{{F}}
""", faulty={"F": '''
# Labels mit den Gold Labels verbinden.
df_FJ3 = df.merge(df_runs, on="kommentar_id")

# Accuracy berechnen.
print("Zeilen:", len(df_FJ3))
print("Accuracy:", round(accuracy_score(df_FJ3["gold_label"], df_FJ3["label"]), 3))
'''}, ex='''
# Labels mit den Gold Labels verbinden.

# Accuracy berechnen.
''', sol='''
# Labels mit den Gold Labels verbinden.
df_FJ3 = df.merge(df_runs[df_runs["run"] == 1], on="kommentar_id")

# Accuracy berechnen.
print("Zeilen:", len(df_FJ3))
print("Accuracy:", round(accuracy_score(df_FJ3["gold_label"], df_FJ3["label"]), 3))
''', ans="""
Der Filter `run == 1` fehlt: Jeder Kommentar wird mit allen drei Durchläufen verbunden und dreimal gezählt (702
statt 234 Zeilen). Das ist der **Fan-out** aus dem LN1: Eine 1:n-Tabelle vervielfacht die Zeilen. Die Accuracy ist hier
zufällig fast gleich; bei ungleich guten Durchläufen wäre sie falsch. Der Fehler ist an der Zeilenzahl erkennbar.
""")

I.aufgabe("FJ4", """
### FJ4 Prompt und Schema passen nicht zusammen

Prompt und JSON Schema sollen dasselbe Antwortformat beschreiben. Finde den Widerspruch und korrigiere das Schema.

{{F}}
""", faulty={"F": '''
# Prompt für die Klassifikation festlegen.
instructions_FJ4 = (
    "Classify the sentiment of the comment text as positive, negative or mixed. "
    "Return a JSON object with the field sentiment."
)

# Antwortformat festlegen.
schema_FJ4 = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": ["positive", "negative", "mixed"]}
    },
    "required": ["label"],
    "additionalProperties": False,
}
print("Felder:", list(schema_FJ4["properties"]))
'''}, ex='''
# Antwortformat festlegen.
''', sol='''
# Antwortformat festlegen.
schema_FJ4 = {
    "type": "object",
    "properties": {
        "sentiment": {"type": "string", "enum": ["positive", "negative", "mixed"]}
    },
    "required": ["sentiment"],
    "additionalProperties": False,
}
print("Felder:", list(schema_FJ4["properties"]))
''', ans="""
Der Prompt verlangt das Feld `sentiment`, das Schema definiert `label`. Der Feldname muss an beiden Stellen gleich
sein (`properties` **und** `required`), sonst widersprechen sich Anweisung und Antwortformat, und der Code, der
später `antwort["sentiment"]` liest, findet das Feld nicht.
""")

I.md("""
---
## Abschluss

| Teil | ohne Hilfe gelöst | wiederholen |
|---|---|---|
| A (P01–P10) | | |
| B (P11–P20) | | |
| C (FJ1–FJ4) | | |

Meilenstein erreicht bei mindestens 15 von 20 (P01–P20). Die Aufgaben, bei denen du die Lösung gebraucht hast,
wiederholst du nach zwei bis drei Tagen.
""")

baue_paar(I, SETUP, ORDNER, "01_Python_fuer_LN2_Uebungen.ipynb", "01_Python_fuer_LN2_Loesungen.ipynb")
