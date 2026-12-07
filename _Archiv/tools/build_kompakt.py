"""Baut die beiden Verstehensblöcke: Transfer kompakt und Python kompakt.

    00_LN1_Transfer/Transfer_Kompakt.ipynb
    01_Python_fuer_LN2/Python_Kompakt.ipynb

Beide Notebooks sind zum **Lesen und Verstehen** gedacht: Der Code ist fertig und erklärt,
selbst zu schreiben ist nichts. Zu jedem Abschnitt gehört eine Verstehensfrage mit Antwort
zum Aufklappen. Alle Zellen sind ausgeführt und enthalten ihre Ausgabe.

Aufruf: python tools/build_kompakt.py
"""
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

STAMM = Path(__file__).resolve().parents[1]
KERNEL = os.environ.get("LN2_KERNEL", "python3")


def baue(ordner, datei, kopf, abschnitte, schluss):
    zellen = [new_markdown_cell(kopf.strip())]
    for nr, (titel, stichw, erklaerung, code, frage, antwort) in enumerate(abschnitte, 1):
        zellen.append(new_markdown_cell(
            f"---\n## {nr}. {titel}\n\n**Stichwörter:** {stichw}\n\n{erklaerung.strip()}"))
        zellen.append(new_code_cell(code.strip()))
        zellen.append(new_markdown_cell(
            f"**Verstehensfrage.** {frage.strip()}\n\n"
            f"<details><summary>Antwort</summary>\n\n{antwort.strip()}\n\n</details>"))
    zellen.append(new_markdown_cell(schluss.strip()))
    nb = new_notebook(cells=zellen)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": KERNEL}
    NotebookClient(nb, timeout=300, kernel_name=KERNEL,
                   resources={"metadata": {"path": str(ordner)}}).execute()
    nb.metadata["kernelspec"]["name"] = "python3"
    nbformat.write(nb, ordner / datei)
    print(f"{len(abschnitte)} Abschnitte -> {ordner / datei}")


# ===================================================================== Transfer
TRANSFER_KOPF = """
# Block T · Transfer aus LN1, kompakt

**Zum Lesen, nicht zum Selberschreiben.** Hier stehen genau die Werkzeuge aus dem LN1, die in den drei
Arbeitspaketen des LN2 wieder vorkommen: fertig geschrieben, erklärt und ausgeführt. Zu jedem Abschnitt gehört eine
Verstehensfrage mit Antwort zum Aufklappen.

**Zeitbedarf:** rund 60 Minuten Lesen. Danach solltest du jede Zelle **erklären** können, ohne sie selbst zu
schreiben. Für das Schreiben gibt es in der Prüfung das Rezept-Notebook.

Wenn du einzelne Themen wirklich üben willst, stehen die ausführlichen Aufgaben weiter im Repository
(`00_LN1_Transfer_Uebungen.ipynb`, 48 Aufgaben). Sie sind **optional**.

| Abschnitt | Wo es im LN2 gebraucht wird |
|---|---|
| 1 Text prüfen | Belegzitate prüfen (AP02) |
| 2 Dictionary und JSON | Modellantworten lesen, JSON Schema (AP01, AP02) |
| 3 pandas: Spalten vergleichen | Labels und Antworten auswerten (alle AP) |
| 4 pandas: verbinden und umformen | Treffer und Durchläufe zusammenführen (AP01, AP02) |
| 5 JSON in eine Tabelle | extrahierte Felder auswerten (AP01, AP02) |
| 6 Regex | Zahlen und Labels aus Text holen (alle AP) |
| 7 Rechnen mit Tokens und Kosten | Kostenaufgaben (AP01) |
| 8 Güte einer Klassifikation | Prompt und Modell bewerten (AP01, AP02) |
"""

TRANSFER = [
    ("Text prüfen und bereinigen", "in, lower, strip, rstrip, Belegzitat", """
`gesucht in durchsucht`: links das Kurze (das Zitat), rechts das Lange (der Kontext). `in` unterscheidet Gross- und
Kleinschreibung und zählt jedes Leerzeichen.
""", '''
text = "Mein Chef gibt kaum Feedback."

print("1:", "Feedback" in text)          # True
print("2:", "feedback" in text)          # False: Gross-/Kleinschreibung zählt
print("3:", "feedback" in text.lower())  # True
print("4:", text in "Feedback")          # False: Richtung vertauscht

# Ein Label vom Modell vereinheitlichen.
roh = "  Positive.\\n"
print("5:", repr(roh.strip().lower().rstrip(".")))
''', "Warum ist Zeile 4 `False`, obwohl beide Texte zusammengehören?",
     "Weil die Richtung vertauscht ist. `in` fragt: «Kommt das Linke im Rechten vor?» Gesucht wird das kurze Zitat "
     "**im** langen Text, also `\"Feedback\" in text`. Vertauscht man es, ist das Ergebnis immer `False` — ein "
     "typischer Prüfungsfehler, erkennbar daran, dass **alle** Zitate als nicht gefunden gelten."),

    ("Dictionary und JSON", "json.loads, try, except, JSONDecodeError, enum, Schema", """
Eine Modellantwort ist Text. `json.loads()` macht daraus ein Dictionary; aus `null` wird `None`. Bricht die Antwort
ab, ist sie kein gültiges JSON, und ohne `try`/`except` stoppt das Notebook. Ein JSON Schema ist selbst nur ein
verschachteltes Dictionary.
""", '''
import json

antwort = json.loads('{"sentiment": "mixed", "aspekte": [{"aspekt": "Lohn"}], "wartezeit": null}')
print("1:", antwort["sentiment"], "|", antwort["aspekte"][0]["aspekt"], "|", antwort["wartezeit"] is None)


def parse(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


print("2:", parse('{"a": 1}'), parse('{"a": 1'))      # gültig, abgeschnitten

schema = {"type": "object",
          "properties": {"sentiment": {"type": "string", "enum": ["positive", "negative", "mixed"]}},
          "required": ["sentiment"],
          "additionalProperties": False}
print("3: zulässige Labels:", schema["properties"]["sentiment"]["enum"])
''', "Das Schema erlaubt nur drei Labels. Heisst das, die Antworten sind richtig?",
     "Nein. Das Schema sichert die **Form**: gültiges JSON, nur zulässige Labels, Pflichtfelder vorhanden. Ob das "
     "gewählte Label stimmt, sagt es nicht. Darum braucht es trotzdem eine Auswertung gegen Gold Labels. Die "
     "häufigsten Prüfungsfehler im Schema: ein Label fehlt im `enum`, der Feldname passt nicht zum Prompt, oder "
     "`null` ist nicht erlaubt und das Modell erfindet darum einen Wert."),

    ("pandas: Spalten ableiten und vergleichen", "map, ==, mean, value_counts, filtern, isin", """
Der wichtigste Griff: Zwei Spalten mit `==` vergleichen ergibt eine Spalte aus `True`/`False`. Ihr **Mittelwert ist
der Anteil** `True` — das ist die Accuracy von Hand.
""", '''
import pandas as pd

df = pd.DataFrame({"id": ["K1", "K2", "K3", "K4"],
                   "score": [5, 2, 3, 4],
                   "gold": ["negative", "negative", "mixed", "positive"]})

# Aus der Skala ein Label ableiten.
df["skala"] = df["score"].map({1: "negative", 2: "negative", 3: "mixed", 4: "positive", 5: "positive"})

gleich = df["skala"] == df["gold"]
print("Anteil gleich:", round(gleich.mean(), 3), "| Anzahl ungleich:", (~gleich).sum())
print(df.loc[~gleich].to_string(index=False))
print("\\nVerteilung:\\n", df["gold"].value_counts().to_string())
print("\\nAuswahl:", df.loc[df["id"].isin(["K1", "K3"]), "gold"].tolist())
''', "`K1` hat Score 5, aber Gold Label `negative`. Was heisst das für eine Auswertung gegen die Skala?",
     "Das ist der Ironie-Fall: Die Person kreuzt die höchste Note an, der Text ist aber eine Beschwerde. Messe man "
     "einen Prompt gegen `skala` statt gegen `gold`, würde die **richtige** Antwort `negative` als Fehler gezählt. "
     "Die Referenz muss immer das Gold Label sein; eine falsche Referenzspalte gilt im Bewertungsschema als "
     "gravierender Mangel."),

    ("pandas: verbinden und umformen", "merge, how=left, pivot, nunique, axis=1, mode", """
`merge()` ohne `how` ist ein Inner Join und entfernt Zeilen ohne Partner **ohne Fehlermeldung**. `pivot()` macht aus
einer langen Tabelle eine breite; `nunique(axis=1)` zählt verschiedene Werte je **Zeile**.
""", '''
import pandas as pd

df = pd.DataFrame({"id": ["K1", "K2", "K3"]})
runs = pd.DataFrame({"id": ["K1", "K1", "K2", "K2"], "run": [1, 2, 1, 2],
                     "label": ["negative", "negative", "mixed", "positive"]})

print("inner:", len(df.merge(runs[runs["run"] == 1], on="id")),
      "| left:", len(df.merge(runs[runs["run"] == 1], on="id", how="left")))

breit = runs.pivot(index="id", columns="run", values="label")
print("\\n", breit.to_string())
print("\\nLabel wechselt:\\n", (breit.nunique(axis=1) > 1).to_string())
print("\\nMehrheit je Zeile:", breit.mode(axis=1)[0].tolist())
''', "Der Inner Join liefert 2 Zeilen, der Left Join 3. Welcher ist richtig?",
     "Das hängt an der Frage. «Wie gut ist das Modell auf den beantworteten Fällen?» → Inner Join. «Für welchen "
     "Anteil **aller** Fälle liegt ein Label vor?» → Left Join, denn nur dort bleibt `K3` erhalten und wird als "
     "fehlend (`NaN`) sichtbar. Prüfe nach jedem `merge` die Zeilenzahl: Ein Inner Join, der stillschweigend Zeilen "
     "entfernt, macht jede Quote zu schön."),

    ("JSON-Antworten in eine Tabelle", "iterrows, append, DataFrame, verschachtelt, json_normalize", """
Das Standardmuster: über die Zeilen laufen, jede Antwort umwandeln, ein Dictionary je gewünschter Tabellenzeile
sammeln, am Schluss `pd.DataFrame(liste)`. Für eine Liste innerhalb der Antwort kommt eine zweite Schleife dazu.
""", '''
import json
import pandas as pd

roh = pd.DataFrame({"id": ["K1", "K2"], "antwort_json": [
    '{"sentiment": "mixed", "aspekte": [{"aspekt": "Lohn", "pol": "positive"}, {"aspekt": "Team", "pol": "negative"}]}',
    '{"sentiment": "negative", "aspekte": [{"aspekt": "Team", "pol": "negative"}]}']})

kopf, aspekte = [], []
for _, row in roh.iterrows():
    a = json.loads(row["antwort_json"])
    kopf.append({"id": row["id"], "sentiment": a["sentiment"], "n_aspekte": len(a["aspekte"])})
    for asp in a["aspekte"]:                      # innere Schleife: eine Zeile je Aspekt
        aspekte.append({"id": row["id"], **asp})  # ** übernimmt alle Felder

print(pd.DataFrame(kopf).to_string(index=False))
print()
print(pd.DataFrame(aspekte).to_string(index=False))
''', "Warum braucht es hier zwei Tabellen statt einer?",
     "Weil die Daten zwei Ebenen haben: eine Antwort je Fall, aber **mehrere** Aspekte je Antwort. In einer "
     "Tabelle mit einer Zeile je Aspekt würden die Kopfangaben (`sentiment`) mehrfach stehen und beim Zählen "
     "doppelt gewichtet. Zwei Tabellen, verbunden über `id`, halten beide Ebenen sauber — dasselbe Muster wie bei "
     "einer 1:n-Beziehung in SQL."),

    ("Regex", "re.search, findall, group, str.extract, Zahlen", """
`re.search()` findet den ersten Treffer oder gibt `None` zurück. `(...)` ist eine Gruppe, die du mit `group(1)`
ausliest. In pandas macht `str.extract()` dasselbe für eine ganze Spalte.
""", '''
import re
import pandas as pd

t = re.search(r"(\\d+) (Tagen|Tage|Wochen)", "Die Antwort kam nach 12 Tagen.")
print("1:", int(t.group(1)), t.group(2))
print("2:", re.search(r"(\\d+) Tage", "kein Zeitraum") is None)
print("3:", re.findall(r"\\b\\d+\\b", "80 Prozent, höchstens 12'000 Franken".replace("'", "")))

s = pd.Series(["Positive.", "Sentiment: mixed", "neutral"])
print("4:", s.str.lower().str.extract(r"(positive|negative|mixed)")[0].tolist())
''', "Wozu dient Zeile 3 in einer Prüfungsaufgabe?",
     "Zum Finden erfundener Zahlen: Man zieht alle Zahlen aus der Antwort und prüft, welche davon **nicht** im "
     "Kontext (und nicht in der Frage) vorkommen. Die Hochkommas müssen vorher weg, sonst wird aus `12'000` die "
     "Zahl `12` und `000`. `\\b` ist die Wortgrenze; ohne sie findet man auch Ziffern innerhalb anderer Zahlen."),

    ("Rechnen mit Tokens und Kosten", "Prompt-Tokens, pro Million, Mittelwert, Median", """
Zwei Fallen: Der Prompt fällt bei **jedem** Aufruf an (mal Anzahl Aufrufe), und Preise gelten pro **1 Million**
Tokens. Liegt der Mittelwert deutlich über dem Median, gibt es Ausreisser.
""", '''
import pandas as pd

df = pd.DataFrame({"n_tokens": [120, 95, 210, 150], "sekunden": [1.1, 1.2, 1.0, 41.7]})
PROMPT_TOKENS, PREIS_IN, PREIS_OUT = 185, 0.10, 0.50

input_tokens = df["n_tokens"].sum() + PROMPT_TOKENS * len(df)
print("Input-Tokens:", input_tokens)
print("Input-Kosten USD:", round(input_tokens / 1_000_000 * PREIS_IN, 6))
print("Output-Kosten USD (400 Tokens):", round(400 / 1_000_000 * PREIS_OUT, 6))
print("\\nMittelwert:", round(df["sekunden"].mean(), 2), "| Median:", round(df["sekunden"].median(), 2))
''', "Der Prompt wird doppelt so lang. Verdoppeln sich die Input-Kosten?",
     "Nein. Es verdoppelt sich nur der Prompt-Anteil, die Tokens der Daten bleiben gleich; der Faktor liegt unter "
     "2. Hier macht der Prompt gut die Hälfte der Input-Tokens aus (740 von 1315), der Faktor liegt also bei etwa "
     "1.6. Je länger die Daten je Aufruf, desto weniger fällt die Prompt-Länge ins Gewicht. Plausibilitätskontrolle: Vier kurze Aufrufe kosten Bruchteile eines Rappens, nie "
     "Dollarbeträge."),

    ("Güte einer Klassifikation", "Basisrate, accuracy_score, Confusion Matrix, Kappa, Leakage", """
Jede Accuracy wird an der **Basisrate** gemessen (Anteil der häufigsten Klasse). Die Confusion Matrix hat Zeilen =
Wahrheit, Spalten = Vorhersage. Reihenfolge immer `(y_true, y_pred)`.
""", '''
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix

gold = ["negative", "negative", "mixed", "positive", "negative", "mixed"]
pred = ["negative", "negative", "positive", "positive", "negative", "mixed"]
LABELS = ["positive", "negative", "mixed"]

print("Basisrate:", round(pd.Series(gold).value_counts(normalize=True).iloc[0], 3))
print("Accuracy:", round(accuracy_score(gold, pred), 3))
print("\\n", pd.DataFrame(confusion_matrix(gold, pred, labels=LABELS),
                          index=LABELS, columns=LABELS).to_string())
print("\\nKappa zweier Personen:", round(cohen_kappa_score(gold, pred), 3))
''', "Die Accuracy liegt bei 0.833, die Basisrate bei 0.5. Ist das Modell gut?",
     "Deutlich besser als die Basisrate, also hat es etwas gelernt — mehr sagt die Zahl nicht. Die Confusion "
     "Matrix zeigt, dass ein `mixed` als `positive` eingeordnet wurde; bei sechs Fällen ist das statistisch "
     "nichts. Für ein Urteil braucht es Recall und Precision je Klasse (`mixed` ist fast immer die schwächste) und "
     "die Garantie, dass keine Testdaten im Prompt standen (**Data Leakage**)."),
]

TRANSFER_SCHLUSS = """
---
## Kontrolle

Du bist durch, wenn du zu jedem Abschnitt in einem Satz sagen kannst, **wozu** er im LN2 dient und **welche Falle**
darin steckt. Die Fallen in Kurzform:

| Abschnitt | Falle |
|---|---|
| 1 Text | `in` vertauscht → alle Zitate `False` |
| 2 JSON | Schema sichert die Form, nicht die Richtigkeit |
| 3 Vergleich | falsche Referenzspalte (Skala statt Gold Label) |
| 4 merge | Inner Join entfernt Zeilen stillschweigend; `nunique` ohne `axis=1` |
| 5 Tabelle | zwei Ebenen in eine Tabelle pressen |
| 6 Regex | Hochkommas und fehlende Wortgrenze |
| 7 Kosten | pro Tausend statt pro Million; Prompt nur einmal gezählt |
| 8 Güte | Accuracy ohne Basisrate; `(y_true, y_pred)` vertauscht |
"""

# ======================================================================= Python
PYTHON_KOPF = """
# Block P · Python für LN2, kompakt

**Zum Lesen, nicht zum Selberschreiben.** Die Bausteine, aus denen die Code-Aufgaben im LN2 zusammengesetzt sind:
kurz, ausgeführt, mit Verstehensfrage. Für das Schreiben gibt es in der Prüfung das Rezept-Notebook.

**Zeitbedarf:** rund 45 Minuten Lesen. Die ausführlichen Übungen (`01_Python_fuer_LN2_Uebungen.ipynb`, 24 Aufgaben)
bleiben im Repository und sind **optional**.
"""

PYTHON = [
    ("Funktion, f-String, Rundung", "def, return, f-String, round", """
Fast jede Code-Aufgabe verlangt eine kleine Funktion und eine formatierte Ausgabe.
""", '''
def kosten(tokens, preis_pro_million):
    return tokens / 1_000_000 * preis_pro_million


for t in [250_000, 1_200_000]:
    print(f"{t:>9} Tokens -> {kosten(t, 0.10):.6f} USD")
''', "Warum `:.6f` und nicht `round(..., 6)`?",
     "Beides rundet, aber `:.6f` im f-String **zeigt** immer sechs Nachkommastellen, auch Nullen am Ende; `round()` "
     "gibt eine Zahl zurück, die kürzer dargestellt werden kann. Für eine lesbare Tabelle nimmt man das Format, "
     "für Weiterrechnen `round()`."),

    ("Schleife mit Akkumulator, Dictionary zählen", "for, +=, get, Counter", """
Das Muster für «zähle, wie oft …»: leeres Dictionary, in der Schleife hochzählen. `get(x, 0)` liefert 0, wenn der
Schlüssel noch fehlt.
""", '''
labels = ["negative", "mixed", "negative", "positive", "negative"]

zaehler = {}
for l in labels:
    zaehler[l] = zaehler.get(l, 0) + 1
print("1:", zaehler)
print("2: häufigstes:", max(zaehler, key=zaehler.get))

from collections import Counter
print("3:", Counter(labels).most_common(2))
''', "Was passiert ohne `get`, also mit `zaehler[l] = zaehler[l] + 1`?",
     "Beim ersten Vorkommen eines Labels gibt es den Schlüssel noch nicht, und der Zugriff löst einen `KeyError` "
     "aus. `get(l, 0)` fängt das ab. In pandas erledigt `value_counts()` dasselbe in einer Zeile — in der Prüfung "
     "ist das fast immer der kürzere Weg."),

    ("List Comprehension und Slicing", "comprehension, if, Slicing, negativer Index", """
Kurzform für «aus jeder Zeile etwas herausziehen, optional gefiltert». Slicing schneidet Listen; negative Indizes
zählen von hinten.
""", '''
aspekte = [{"aspekt": "Lohn", "pol": "negative"}, {"aspekt": "Team", "pol": "positive"},
           {"aspekt": "Zeit", "pol": "negative"}]

print("1:", [a["aspekt"] for a in aspekte])
print("2:", [a["aspekt"] for a in aspekte if a["pol"] == "negative"])

turns = [212, 266, 341, 409]
print("3: letzte zwei:", turns[-2:], "| ohne die letzte:", turns[:-1], "| Summe:", sum(turns))
''', "Wozu dient Zeile 3 bei einem Chat?",
     "Zum Begrenzen des Verlaufs: Das Modell hat kein Gedächtnis, die Anwendung schickt bei jedem Aufruf die "
     "Vorgeschichte mit. Sendet man nur die letzten n Turns, sinken Tokens und Kosten — dafür gehen frühere "
     "Angaben verloren, und eine Frage wie «was habe ich zuerst gefragt?» ist nicht mehr beantwortbar."),

    ("set und Mengenoperationen", "set, len(set), Differenz, Vergleich", """
`set` enthält jeden Wert einmal. Damit prüft man Konsistenz (alle gleich?) und findet Unterschiede.
""", '''
runs = ["negative", "negative", "negative"]
print("1: stabil:", len(set(runs)) == 1)

antwort = {"50", "25"}
kontext = {"25", "6"}
print("2: in der Antwort, aber nicht im Kontext:", antwort - kontext)
''', "Welcher pandas-Befehl entspricht Zeile 1 für eine ganze Tabelle?",
     "`nunique(axis=1)`: Es zählt die verschiedenen Werte je **Zeile**. `nunique(axis=1) == 1` heisst stabil, "
     "`> 1` heisst, das Label wechselt zwischen den Durchläufen. Ohne `axis=1` zählt pandas je Spalte, und das "
     "Ergebnis ist unbrauchbar — eine der häufigsten Prüfungsfallen."),

    ("try / except", "try, except, continue, JSONDecodeError", """
Erwartbare Fehler abfangen, statt das Notebook stoppen zu lassen. `continue` überspringt die Zeile.
""", '''
import json

rohdaten = ['{"label": "negative"}', '{"label": "neg', 'I cannot answer.']

gueltig, ungueltig = [], 0
for text in rohdaten:
    try:
        gueltig.append(json.loads(text))
    except json.JSONDecodeError:
        ungueltig += 1
        continue

print("gültig:", gueltig, "| ungültig:", ungueltig)
''', "Warum nicht einfach `except:` ohne Fehlertyp?",
     "Ein nacktes `except:` fängt **jeden** Fehler, auch Tippfehler im eigenen Code, und versteckt sie. Dann sucht "
     "man lange nach der Ursache. Fange genau den Fehler ab, mit dem du rechnest — hier `json.JSONDecodeError` für "
     "abgeschnittene Modellantworten."),

    ("apply und lambda, axis=1", "apply, lambda, axis=1, zeilenweise", """
`apply(..., axis=1)` wendet eine Funktion auf **jede Zeile** an und gibt ihr die ganze Zeile. Nötig, sobald eine
Prüfung zwei Spalten gleichzeitig braucht.
""", '''
import pandas as pd

df = pd.DataFrame({"beleg": ["kaum Feedback", "selten Feedback"],
                   "text": ["Mein Chef gibt kaum Feedback.", "Mein Chef gibt kaum Feedback."]})

df["gefunden"] = df.apply(lambda z: z["beleg"] in z["text"], axis=1)
print(df.to_string(index=False))

# Eine Spalte allein braucht kein axis: dann genügt .str oder .map
print("\\nLänge je Beleg:", df["beleg"].str.len().tolist())
''', "Was passiert ohne `axis=1`?",
     "Ohne `axis=1` (Standard `axis=0`) bekommt die Funktion **Spalten** statt Zeilen. `z[\"beleg\"]` wirft dann "
     "einen `KeyError`, oder das Ergebnis ist unsinnig. Merksatz: `axis=1` heisst «quer über die Spalten», also je "
     "Zeile."),

    ("Sortieren und auswählen", "sort_values, ascending, head, argsort, nlargest", """
`sort_values()` sortiert **aufsteigend**. Für «die grössten» braucht es `ascending=False`. In numpy sortiert
`argsort` ebenfalls aufsteigend, darum das Minus.
""", '''
import numpy as np
import pandas as pd

df = pd.DataFrame({"chunk": ["C1", "C2", "C3"], "similarity": [0.41, 0.95, 0.68]})
print(df.sort_values("similarity", ascending=False).head(2).to_string(index=False))

sim = np.array([0.41, 0.95, 0.68])
print("\\nargsort absteigend:", np.argsort(-sim)[:2], "| aufsteigend:", np.argsort(sim)[:2])
''', "Ein «Top 3»-Ergebnis zeigt Werte nahe 0. Wo liegt der Fehler?",
     "Es wurde aufsteigend sortiert, also stehen dort die **schlechtesten** Treffer. Entweder fehlt "
     "`ascending=False`, oder in numpy das Minus vor `sim`. Erkennbar an der Plausibilität: Gute Treffer haben "
     "hohe Werte, und der Inhalt passt zur Frage."),

    ("np.where und fehlende Werte", "np.where, isna, fillna, dropna, NaN", """
`np.where(bedingung, a, b)` ist das zeilenweise `if`. `NaN` ist kein Wert: `NaN == NaN` ist `False`, und `mean()`
lässt `NaN` weg.
""", '''
import numpy as np
import pandas as pd

df = pd.DataFrame({"typ": ["predicate", "predicate", "refusal"], "p": [0.97, 0.41, np.nan]})

df["entscheid"] = np.where(df["typ"] == "refusal", "keine Antwort",
                           np.where(df["p"] >= 0.5, "ja", "nein"))
print(df.to_string(index=False))
print("\\nleere Werte:", df["p"].isna().sum(), "| Mittelwert ohne NaN:", round(df["p"].mean(), 3))
print("Zählen mit leeren:", df["p"].value_counts(dropna=False).to_dict())
''', "Warum wird `refusal` **zuerst** geprüft?",
     "Weil dort keine Wahrscheinlichkeit vorliegt (`NaN`). Ein Vergleich `NaN >= 0.5` ergibt immer `False`, das "
     "Ergebnis wäre also fälschlich «nein» statt «keine Antwort». Dieselbe Falle beim Vergleich zweier Spalten mit "
     "leeren Werten: vorher `fillna(-1)`, sonst gelten zwei leere Felder als verschieden."),
]

PYTHON_SCHLUSS = """
---
## Kontrolle

Du bist durch, wenn du zu jedem Abschnitt die Falle nennen kannst:

| Abschnitt | Falle |
|---|---|
| 1 Funktion | Format (`:.6f`) und Rundung verwechseln |
| 2 Zählen | `KeyError` ohne `get` |
| 3 Comprehension | Filter und Ausdruck vertauschen |
| 4 set | `nunique` ohne `axis=1` |
| 5 try/except | nacktes `except:` versteckt eigene Fehler |
| 6 apply | `axis=1` vergessen |
| 7 Sortieren | aufsteigend statt absteigend |
| 8 np.where / NaN | `refusal` nicht zuerst abfangen; `NaN == NaN` ist `False` |
"""

baue(STAMM / "00_LN1_Transfer", "Transfer_Kompakt.ipynb",
     TRANSFER_KOPF, TRANSFER, TRANSFER_SCHLUSS)
baue(STAMM / "01_Python_fuer_LN2", "Python_Kompakt.ipynb",
     PYTHON_KOPF, PYTHON, PYTHON_SCHLUSS)
