"""Baut die Übungsprüfung AP1 mit HR-Daten (Aufgaben und Musterlösung).

Daten zuerst erzeugen (eigener Seed, damit die Zahlen neu sind):
    LN2_SEED=1412 LN2_OUT=02_W10_LLM_Prompting/Uebungspruefung_HR python tools/generate_ln1_transfer_data.py
Dann: python tools/build_ap1_uebungspruefung_hr.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nbbau import Inhalt, baue_paar  # noqa: E402

ORDNER = Path(__file__).resolve().parents[1] / "02_W10_LLM_Prompting" / "Uebungspruefung_HR"
I = Inhalt()

SETUP = '''
# Benötigte Bibliotheken importieren.
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score

# Den Datenordner vom aktuellen Arbeitsverzeichnis aus bestimmen.
EXAM_DIR = Path.cwd()
if not (EXAM_DIR / "kommentare.csv").exists():
    EXAM_DIR = EXAM_DIR / "02_W10_LLM_Prompting" / "Uebungspruefung_HR"

# Kommentare mit Gold Labels laden.
df = pd.read_csv(EXAM_DIR / "kommentare.csv")

# Zufriedenheit als einfaches Label: 1–2 negative, 3 mixed, 4–5 positive.
df["skala_label"] = df["zufriedenheit"].map(
    {1: "negative", 2: "negative", 3: "mixed", 4: "positive", 5: "positive"}
)

# Simulierte Modellausgaben laden.
df_runs = pd.read_csv(EXAM_DIR / "llm_runs.csv")
df_models = pd.read_csv(EXAM_DIR / "modellvergleich.csv")
df_ext = pd.read_csv(EXAM_DIR / "llm_extraktion.csv")

# Feste Preise in USD pro 1 Million Tokens.
PRICE_INPUT_PER_M = 0.10
PRICE_OUTPUT_PER_M = 0.50

print("Kommentare:", df.shape)
print("llm_runs:", df_runs.shape, "| modellvergleich:", df_models.shape, "| extraktion:", df_ext.shape)
'''.strip()

# Hilfswerte für Zahlen im Aufgabentext (nicht im Notebook sichtbar).
HILFE = '''
_p = df_runs.pivot(index="kommentar_id", columns="run", values="label")
_w = _p[_p.nunique(axis=1) > 1]
BSP = _w.index[0]
BSP_TEXT = df.set_index("kommentar_id").loc[BSP, "text"]
BSP_L = _w.iloc[0].tolist()
_m = df_models.merge(df[["kommentar_id", "gold_label"]], on="kommentar_id")
_m["ok"] = _m["label"] == _m["gold_label"]
ACC = _m.groupby("modell")["ok"].mean().round(3)
KL = _m.groupby(["modell", "gold_label"])["ok"].mean().round(3)
_luna = df_models[df_models["modell"] == "gpt-6-luna"]
OUT_SUM = int(_luna["output_tokens"].sum())
N_ABW = int((df["skala_label"] != df["gold_label"]).sum())
N_TEST = int((df["datensatz"] == "test").sum())
'''

I.md("""
# Arbeitspaket (AP) 1: Large Language Models — Übungsprüfung 2 (HR){{ZUSATZ}}

**Zusätzliche Übungsprüfung im Format der offiziellen Übungsprüfung – 40 Punkte, Richtzeit 60 Minuten**

Erlaubte Hilfsmittel wie an der Prüfung: eigene Unterlagen (z.B. `AP1_Rezepte.ipynb`, Theoriedokumente). Nicht
erlaubt: generative KI.

| Teil | Aufgaben | Punkte |
|---|---|---:|
| A: Konzeptfragen mit Datenbezug | A1–A3 | 12 |
| B: Fehleranalyse und Korrektur | B1–B2 | 16 |
| C: Python-Code ergänzen und Ergebnisse einordnen | C1–C3 | 12 |
| **Total** | **8 Aufgaben** | **40** |

Antworte knapp: pro Teilfrage ein bis zwei Sätze oder Stichpunkte; bei Begründungen zu Codefehlern genügt je ein
Satz. Bewertung wie in der offiziellen Übungsprüfung (100 % / 75 % / 50 % / 25 % / 0 %; nicht lauffähiger Code ohne
korrekten schriftlichen Teil gibt 0 Punkte).
""")

I.md("""
## Hinweise zu den Daten

Die fiktive **AlpenTech AG** möchte die Freitext-Kommentare ihrer Mitarbeitendenumfrage automatisch nach ihrer
Stimmung einordnen: `positive`, `negative` oder `mixed` (deutlich positiv **und** deutlich negativ). Verglichen
werden das API-Modell `gpt-6-luna` und das lokale Modell `qwen3:1.7b`.

**Alle Daten und Modellausgaben sind synthetisch (simuliert). Im Notebook wird kein Modell und keine API
aufgerufen.** Dieser Datensatz ist neu erzeugt: Die Zahlen unterscheiden sich von denen in `PRUEFUNG_Nachschlagen/data_AP01`.

| Datei | DataFrame | Inhalt |
|---|---|---|
| `kommentare.csv` | `df` | 240 Kommentare mit `kommentar_id`, `abteilung`, `datum`, `zufriedenheit` (1–5), `text`, `n_tokens`, `gold_label` (korrektes Label für die Stimmung des **Texts**) und `datensatz` (`dev`/`test`). Das Setup ergänzt `skala_label`, abgeleitet aus der Zufriedenheit: 1–2 `negative`, 3 `mixed`, 4–5 `positive`. |
| `llm_runs.csv` | `df_runs` | Labels von `gpt-6-luna` mit dem präzisen Prompt. Jeder Kommentar wurde dreimal klassifiziert: `run` 1–3. |
| `modellvergleich.csv` | `df_models` | 60 Kommentare, klassifiziert von beiden Modellen: `modell`, `label`, `sekunden`, `input_tokens`, `output_tokens`. Die Output-Tokens umfassen das sichtbare JSON-Label und Reasoning-Tokens. |
| `llm_extraktion.csv` | `df_ext` | 40 Kommentare: Antwort des Modells als JSON-Text (`antwort_json`) mit `sentiment`, `aspekte` (Liste mit `aspekt`, `polaritaet`, `beleg`) und `wartezeit_tage` |

**Preise** (Annahme): USD 0.10 pro 1 Million Input-Tokens (`PRICE_INPUT_PER_M`), USD 0.50 pro 1 Million
Output-Tokens (`PRICE_OUTPUT_PER_M`). Das lokale Modell verursacht keine API-Kosten.
""")
I.md("## Setup (vorgegeben, nicht bewertet)")
I.setup()
I.md("""
---
**Ab hier beginnt die bewertete Prüfung — 40 Punkte.** Alle Aufgaben und Teilaufgaben sind unabhängig voneinander
lösbar. Verändere die im Setup geladenen DataFrames nicht. In Teil B schreibst du die korrigierte Fassung in die
Codezelle; in Teil C ergänzt du die Stellen mit `# TODO`.

---
## Teil A – Konzeptfragen (12 Punkte)
""")

I.aufgabe("A1", """
### A1 (4 Punkte)

Kommentar `{{=BSP}}` lautet: «{{=BSP_TEXT}}» Derselbe Prompt hat ihn mit `gpt-6-luna` dreimal klassifiziert:

| Durchlauf | 1 | 2 | 3 |
|---|---|---|---|
| Label | `{{=BSP_L[0]}}` | `{{=BSP_L[1]}}` | `{{=BSP_L[2]}}` |

Eine Kollegin sagt: *«Gleicher Prompt, gleicher Text, verschiedene Antworten: Das Modell ist defekt.»*

a) Hat sie recht? Erkläre, warum derselbe Prompt verschiedene Labels liefern kann. (2 Punkte)

b) Nenne zwei Massnahmen, mit denen HR trotzdem zu einem verlässlichen Label für diesen Kommentar kommt. Garantiert
Temperature 0 immer dieselbe Antwort? (2 Punkte)
""", ans="""
a) Nein. Das Modell berechnet für jedes nächste Token Wahrscheinlichkeiten und **zieht** eines davon zufällig
(Sampling); es nimmt nicht immer das wahrscheinlichste. Bei einem Kommentar wie `{{=BSP}}`, der zwischen zwei
Labels liegt, kann deshalb einmal `{{=BSP_L[0]}}` und einmal ein anderes Label herauskommen.

b) Zwei Massnahmen (zwei genügen): tiefe Temperature für Klassifikation; mehrere Durchläufe mit Mehrheitsentscheid;
Kommentare mit wechselndem Label von einer Person prüfen lassen; Prompt präzisieren (Definition von `mixed`,
Few-Shot-Beispiel); Modellversion fixieren. Nein: Auch bei Temperature 0 können Antworten leicht variieren.
""")

I.aufgabe("A2", """
### A2 (4 Punkte)

Gold Labels von Menschen sind teuer. HR lässt deshalb alle 240 Kommentare vom grossen Modell `gpt-6-astra` mit hohem
Reasoning-Aufwand labeln und verwendet diese Labels als Referenz. Der Prompt für `gpt-6-luna` erreicht gegen diese
Referenz eine Accuracy von 0.96.

a) Wie nennt man solche Referenzlabels, und warum ist die Zahl 0.96 mit Vorsicht zu lesen? (2 Punkte)

b) Beschreibe, wie ein Gold Standard entsteht und mit welcher Kennzahl die Qualität der Labels vorab geprüft wird.
(2 Punkte)
""", ans="""
a) **Silver Labels**: Sie stammen von einem Modell. Verglichen wird Modell mit Modell; beide können dieselben
systematischen Fehler machen (z.B. Ironie wie «Toll, dass mein Antrag verloren ging» als `positive` lesen). Solche
gemeinsamen Fehler zählen als «richtig», die 0.96 kann also zu optimistisch sein.

b) Zwei Personen labeln dieselben Kommentare **unabhängig** (blind) nach einer Richtlinie. Zuerst wird die
Übereinstimmung gemessen (**Cohen's Kappa**: 0 = Zufall, 1 = vollständig einig), dann werden die abweichenden Fälle
besprochen oder von einer dritten Person entschieden.
""")

I.aufgabe("A3", """
### A3 (4 Punkte)

Der Chatbot «HR-Assistent» der AlpenTech AG ruft `gpt-6-luna` ohne weitere Unterlagen auf. Eine Mitarbeiterin
fragt: *«Wie viele Ferientage habe ich gemäss Personalreglement 2026 mit 52 Jahren?»* Der Assistent antwortet
flüssig und bestimmt: *«Sie haben 25 Ferientage.»* Im Reglement stehen 27.

a) Warum gibt das Modell eine falsche Antwort, statt «Das weiss ich nicht» zu sagen? Nenne zwei Gründe. (2 Punkte)

b) Nenne zwei Massnahmen, mit denen der HR-Assistent verlässlicher wird. (2 Punkte)
""", ans="""
a) Zwei Gründe (zwei genügen): Das Wissen des Modells steckt in den Gewichten, nicht in einer Datenbank; das
interne Reglement der AlpenTech AG kam im Training gar nicht oder kaum vor (seltene Fakten, Stand nach dem
Training Cutoff). Das Training belohnt **plausiblen** Text, nicht wahren; «25 Ferientage» ist plausibel. Training
und Benchmarks belohnen Raten mehr als «Ich weiss es nicht».

b) Zwei Massnahmen (zwei genügen): Das Reglement als Quelle in den Kontext geben und nur daraus antworten lassen
(Retrieval Augmented Generation); ein wörtliches Belegzitat verlangen und per Code prüfen, ob es im Reglement
steht; im Prompt «nicht erwähnt» bzw. «weiss ich nicht» ausdrücklich erlauben; heikle Auskünfte von HR bestätigen
lassen.
""")

I.md("---\n## Teil B – Fehleranalyse (16 Punkte)")

I.aufgabe("B1", """
### B1 (8 Punkte)

Die API-Kosten von `gpt-6-luna` sollen berechnet werden. Die Preise gelten pro **1 Million Tokens** und sind im
Setup definiert. Jeder der beiden Codeausschnitte enthält **genau einen Fehler**. Schreibe die korrigierte Fassung
in die Codezelle und begründe in einem Satz.

**a) Output-Kosten (3 Punkte):** Der Code soll die Output-Kosten der 60 Aufrufe von `gpt-6-luna` in USD berechnen.

{{A}}

**b) Hochrechnung (3 Punkte):** Die 60 Aufrufe haben zusammen USD 0.0033 gekostet (vorgegeben, unabhängig von a).
Der Code soll die Kosten für 10'000 Kommentare schätzen.

{{B}}

**c) Reasoning (2 Punkte):** Das sichtbare JSON-Label braucht etwa 10 Tokens, verrechnet werden im Schnitt aber
rund {{=round(OUT_SUM / 60)}} Output-Tokens pro Aufruf. Woher kommt der Unterschied, und lohnt sich ein hoher
Reasoning-Aufwand für diese Aufgabe immer?
""", faulty={"A": '''
# B1 a) Aufrufe von gpt-6-luna auswählen.
luna_B1 = df_models[df_models["modell"] == "gpt-6-luna"]

# Output-Kosten in USD berechnen.
cost_out_B1 = luna_B1["output_tokens"].sum() / 1_000_000 * PRICE_INPUT_PER_M

# Ergebnis ausgeben.
print("Output-Kosten (USD):", round(cost_out_B1, 6))
''', "B": '''
# B1 b) Kosten und Anzahl der Testaufrufe vorgeben.
cost_test_B1 = 0.0033
n_test_B1 = 60

# Kosten für 10'000 Kommentare schätzen.
cost_10000_B1 = cost_test_B1 * 10_000

# Ergebnis ausgeben.
print("Kosten für 10'000 Kommentare (USD):", round(cost_10000_B1, 2))
'''}, ex=['''
# B1 a) Aufrufe von gpt-6-luna auswählen.

# Output-Kosten in USD berechnen.

# Ergebnis ausgeben.
''', '''
# B1 b) Kosten und Anzahl der Testaufrufe vorgeben.

# Kosten für 10'000 Kommentare schätzen.

# Ergebnis ausgeben.
'''], sol=['''
# B1 a) Aufrufe von gpt-6-luna auswählen.
luna_B1 = df_models[df_models["modell"] == "gpt-6-luna"]

# Output-Kosten in USD berechnen.
cost_out_B1 = luna_B1["output_tokens"].sum() / 1_000_000 * PRICE_OUTPUT_PER_M

# Ergebnis ausgeben.
print("Output-Kosten (USD):", round(cost_out_B1, 6))
''', '''
# B1 b) Kosten und Anzahl der Testaufrufe vorgeben.
cost_test_B1 = 0.0033
n_test_B1 = 60

# Kosten für 10'000 Kommentare schätzen.
cost_10000_B1 = cost_test_B1 / n_test_B1 * 10_000

# Ergebnis ausgeben.
print("Kosten für 10'000 Kommentare (USD):", round(cost_10000_B1, 2))
'''], ans="""
**a)** Korrektur: `PRICE_OUTPUT_PER_M` statt `PRICE_INPUT_PER_M`. Output-Tokens kosten USD 0.50 pro Million, nicht
USD 0.10; die Kosten waren um den Faktor 5 zu tief.

**b)** Korrektur: zuerst durch die 60 Aufrufe teilen (`cost_test_B1 / n_test_B1 * 10_000`). Die USD 0.0033 sind die
Kosten von 60 Aufrufen, nicht von einem; USD 33 wären um den Faktor 60 zu hoch. Ergebnis: USD 0.55.

**c)** Die Output-Tokens enthalten neben dem sichtbaren Label die **versteckten Reasoning-Tokens**; sie werden
mitverrechnet und zählen zum Kontextfenster. Nein: Für einfache Labels reicht ein tiefer Aufwand; ein hoher lohnt
sich nur, wenn die Auswertung (z.B. bei Ironie und `mixed`) messbar besser wird.
""")

I.aufgabe("B2", """
### B2 (8 Punkte)

Der Prompt von `gpt-6-luna` soll ausgewertet werden. Jeder der beiden Codeausschnitte enthält **genau einen
Fehler**. Schreibe die korrigierte Fassung in die Codezelle und begründe in einem Satz.

**a) Accuracy auf dem Test Set (3 Punkte):** Der Code soll die Accuracy des ersten Durchlaufs auf den Kommentaren
des **Test Sets** berechnen.

{{A}}

**b) Stabile Kommentare (3 Punkte):** Der Code soll den Anteil der Kommentare berechnen, deren Label zwischen den
drei Durchläufen **wechselt**.

{{B}}

**c) Few-Shot-Beispiele (2 Punkte):** Drei Kommentare des Test Sets stehen mit ihrer Lösung als Few-Shot-Beispiele
im Prompt. Ist die Accuracy aus a) dann noch verlässlich? Begründe kurz und nenne die Korrektur.
""", faulty={"A": '''
# B2 a) Labels des ersten Durchlaufs mit den Kommentaren verbinden.
run1_B2 = df_runs[df_runs["run"] == 1]
df_B2 = df.merge(run1_B2, on="kommentar_id")

# Kommentare des Test Sets auswählen.
test_B2 = df_B2[df_B2["datensatz"] == "dev"]

# Accuracy berechnen.
print("Kommentare:", len(test_B2))
print("Accuracy:", round(accuracy_score(test_B2["gold_label"], test_B2["label"]), 3))
''', "B": '''
# B2 b) Die drei Durchläufe je Kommentar nebeneinander anordnen.
runs_B2 = df_runs.pivot(index="kommentar_id", columns="run", values="label")

# Kommentare mit wechselndem Label markieren.
changed_B2 = runs_B2.nunique(axis=1) == 1

# Anteil ausgeben.
print("Anteil mit wechselndem Label:", round(changed_B2.mean(), 3))
'''}, ex=['''
# B2 a) Labels des ersten Durchlaufs mit den Kommentaren verbinden.

# Kommentare des Test Sets auswählen.

# Accuracy berechnen.
''', '''
# B2 b) Die drei Durchläufe je Kommentar nebeneinander anordnen.

# Kommentare mit wechselndem Label markieren.

# Anteil ausgeben.
'''], sol=['''
# B2 a) Labels des ersten Durchlaufs mit den Kommentaren verbinden.
run1_B2 = df_runs[df_runs["run"] == 1]
df_B2 = df.merge(run1_B2, on="kommentar_id")

# Kommentare des Test Sets auswählen.
test_B2 = df_B2[df_B2["datensatz"] == "test"]

# Accuracy berechnen.
print("Kommentare:", len(test_B2))
print("Accuracy:", round(accuracy_score(test_B2["gold_label"], test_B2["label"]), 3))
''', '''
# B2 b) Die drei Durchläufe je Kommentar nebeneinander anordnen.
runs_B2 = df_runs.pivot(index="kommentar_id", columns="run", values="label")

# Kommentare mit wechselndem Label markieren.
changed_B2 = runs_B2.nunique(axis=1) > 1

# Anteil ausgeben.
print("Anteil mit wechselndem Label:", round(changed_B2.mean(), 3))
'''], ans="""
**a)** Korrektur: `datensatz == "test"` statt `"dev"`. Ausgewertet wurde das Development Set, auf dem der Prompt
entwickelt wurde; verlangt ist das unberührte Test Set.

**b)** Korrektur: `> 1` statt `== 1`. `nunique(axis=1) == 1` markiert die Kommentare mit **gleichem** Label in allen
Durchläufen; der fehlerhafte Code gab also den Anteil der stabilen Kommentare aus (die beiden Anteile ergänzen sich
zu 1).

**c)** Nein. Diese drei Kommentare stehen mit Lösung im Prompt, das Modell muss sie nicht selbst einordnen (Data
Leakage); die Accuracy ist zu optimistisch. Korrektur: Few-Shot-Beispiele aus Kommentaren wählen, die weder im
Development Set noch im Test Set liegen, bzw. sie aus dem Test Set entfernen.
""")

I.md("---\n## Teil C – Python-Code ergänzen (12 Punkte)")

I.aufgabe("C1", """
### C1 (4 Punkte)

Jeder Kommentar hat zwei Labels: `skala_label` (aus der Zufriedenheit abgeleitet) und `gold_label` (Stimmung des
Texts).

**a) Code ergänzen (2 Punkte):** Ergänze `abweichung_C1`: `True` für Kommentare, bei denen die beiden Labels
verschieden sind.

**b) Einordnen (2 Punkte):** Kommentar `K017` hat Zufriedenheit 5 und `gold_label` `negative`. Ein Prompt liefert
`negative`. Wie wird diese Antwort gezählt, wenn die Accuracy gegen `skala_label` gemessen wird, und was folgt
daraus für die Wahl der Referenz?
""", ex='''
# Vorgegeben: df wurde im Setup geladen und enthält skala_label und gold_label.
# Kommentare mit verschiedenen Labels markieren.
abweichung_C1 = ...  # TODO

# Vorgegeben: Anzahl und Anteil ausgeben.
print("Anzahl verschieden:", abweichung_C1.sum())
print("Anteil verschieden:", round(abweichung_C1.mean(), 3))
''', sol='''
# Vorgegeben: df wurde im Setup geladen und enthält skala_label und gold_label.
# Kommentare mit verschiedenen Labels markieren.
abweichung_C1 = df["skala_label"] != df["gold_label"]

# Vorgegeben: Anzahl und Anteil ausgeben.
print("Anzahl verschieden:", abweichung_C1.sum())
print("Anteil verschieden:", round(abweichung_C1.mean(), 3))
''', ans="""
a) `abweichung_C1 = df["skala_label"] != df["gold_label"]`: Bei {{=N_ABW}} von 240 Kommentaren weichen die Labels
voneinander ab.

b) Die richtige Antwort `negative` würde als **Fehler** gezählt, weil `skala_label` `positive` ist (der Kommentar
ist ironisch). Gegen die Skala gemessen käme selbst ein perfekter Prompt nicht über
{{=round(1 - N_ABW / 240, 2)}}. Als Referenz braucht es Labels für die Stimmung des Texts (Gold Labels).
""")

I.aufgabe("C2", """
### C2 (4 Punkte)

Ein Modell extrahiert aus 40 Kommentaren Aspekte mit Polarität und Belegzitat. `df_aspekte_C2` enthält eine Zeile
je Aspekt (vorgegeben).

**a) Code ergänzen (2 Punkte):** Zähle, wie oft jeder Aspekt mit Polarität `negative` genannt wird.

**b)** HR will anhand dieser Tabelle entscheiden, welches Thema zuerst angegangen wird. Nenne eine Einschränkung
dieser Auswertung. (1 Punkt)

**c)** Wozu dient das Feld `beleg`, und wie wird es geprüft? (1 Punkt)
""", ex='''
# Vorgegeben: gültige JSON-Antworten in eine Tabelle mit einer Zeile je Aspekt umwandeln.
zeilen_C2 = []
for _, row in df_ext.iterrows():
    try:
        antwort = json.loads(row["antwort_json"])
    except json.JSONDecodeError:
        continue
    for a in antwort["aspekte"]:
        zeilen_C2.append({"kommentar_id": row["kommentar_id"], **a})
df_aspekte_C2 = pd.DataFrame(zeilen_C2)

# Negative Nennungen je Aspekt zählen.
negativ_C2 = ...  # TODO

# Vorgegeben: Ergebnis ausgeben.
print(negativ_C2)
''', sol='''
# Vorgegeben: gültige JSON-Antworten in eine Tabelle mit einer Zeile je Aspekt umwandeln.
zeilen_C2 = []
for _, row in df_ext.iterrows():
    try:
        antwort = json.loads(row["antwort_json"])
    except json.JSONDecodeError:
        continue
    for a in antwort["aspekte"]:
        zeilen_C2.append({"kommentar_id": row["kommentar_id"], **a})
df_aspekte_C2 = pd.DataFrame(zeilen_C2)

# Negative Nennungen je Aspekt zählen.
negativ_C2 = df_aspekte_C2[df_aspekte_C2["polaritaet"] == "negative"]["aspekt"].value_counts()

# Vorgegeben: Ergebnis ausgeben.
print(negativ_C2)
''', ans="""
a) Zuerst auf `polaritaet == "negative"` filtern, dann mit `value_counts()` die Aspekte zählen.

b) Eine Einschränkung (eine genügt): Es sind nur 40 Kommentare, davon zwei ohne gültige Antwort, die Zahlen sind
klein. Die Labels des Modells sind nicht gegen Gold Labels geprüft. Kommentare schreibt nur, wer will (verzerrte
Stichprobe): Die Tabelle beschreibt die Schreibenden, nicht alle Mitarbeitenden.

c) Der Beleg ist ein wörtliches Zitat aus dem Kommentar und macht die Zuordnung überprüfbar: Mit Code
(`beleg in text`) lässt sich prüfen, ob das Zitat im Kommentar steht; steht es nicht dort, ist das Label
verdächtig. Ein gefundenes Zitat beweist aber noch nicht, dass Aspekt und Polarität stimmen.
""")

I.aufgabe("C3", """
### C3 (4 Punkte)

Beide Modelle haben dieselben 60 Kommentare klassifiziert. Accuracy je Modell (vorgegeben):
`gpt-6-luna` {{=ACC["gpt-6-luna"]}}, `qwen3:1.7b` {{=ACC["qwen3:1.7b"]}}.

**a) Code ergänzen (1 Punkt):** Ergänze die Spalte `richtig` (`True`, wenn das Label mit dem Gold Label
übereinstimmt). Die Ausgabe zeigt den Anteil richtiger Labels je Modell und Gold Label.

**b)** Bei welchem Gold Label ist `qwen3:1.7b` am schwächsten, und warum genügt die Accuracy allein nicht, um das zu
sehen? (1 Punkt)

**c)** Einige Kommentare nennen Vorgesetzte mit Namen. Welches Modell empfiehlst du unter dieser Bedingung, und was
wäre nötig, um trotzdem das andere zu verwenden? (1 Punkt)

**d)** Welches Regelwerk ist für die Bearbeitung dieser Personendaten in der Schweiz massgebend, und was regelt im
Unterschied dazu der EU AI Act? (1 Punkt)
""", ex='''
# Vorgegeben: Vorhersagen mit den Gold Labels verbinden.
df_C3 = df_models.merge(df[["kommentar_id", "gold_label"]], on="kommentar_id")

# Richtige Labels markieren.
df_C3["richtig"] = ...  # TODO

# Vorgegeben: Anteil richtiger Labels je Modell und Gold Label.
print(df_C3.groupby(["modell", "gold_label"])["richtig"].mean().round(3))
''', sol='''
# Vorgegeben: Vorhersagen mit den Gold Labels verbinden.
df_C3 = df_models.merge(df[["kommentar_id", "gold_label"]], on="kommentar_id")

# Richtige Labels markieren.
df_C3["richtig"] = df_C3["label"] == df_C3["gold_label"]

# Vorgegeben: Anteil richtiger Labels je Modell und Gold Label.
print(df_C3.groupby(["modell", "gold_label"])["richtig"].mean().round(3))
''', ans="""
a) `df_C3["richtig"] = df_C3["label"] == df_C3["gold_label"]`.

b) Bei `{{=KL["qwen3:1.7b"].idxmin()}}` (nur {{=KL["qwen3:1.7b"].min()}} richtig erkannt). Die Accuracy ist ein
Durchschnitt über alle Kommentare und verdeckt, dass eine einzelne Klasse deutlich schlechter erkannt wird; dafür
braucht es die Auswertung je Klasse (Recall je Klasse bzw. Confusion Matrix).

c) `qwen3:1.7b`: Es läuft lokal, die Kommentare mit Namen verlassen das Unternehmen nicht. Für `gpt-6-luna` müssten
die identifizierenden Angaben vorher **lokal** entfernt und das Ergebnis stichprobenweise kontrolliert werden.

d) Das Schweizer **Datenschutzgesetz (DSG)** regelt die Bearbeitung von Personendaten (Transparenz, Zweck,
Sicherheit). Der **EU AI Act** regelt KI-Systeme nach Einsatzzweck und Risiko (z.B. Transparenzpflichten;
Anwendungen im Personalbereich wie Recruiting gelten als Hochrisiko) und betrifft Schweizer Organisationen, deren
KI oder deren Ergebnisse in der EU verwendet werden.
""")

I.md("""
---
## Selbstbewertung

Vergleiche erst nach dem Lösen mit der Musterlösung und trage deine Punkte ein. Ziel: **mindestens 24 von 40**.

| Aufgabe | A1 | A2 | A3 | B1 | B2 | C1 | C2 | C3 | Total |
|---|---|---|---|---|---|---|---|---|---|
| Max. | 4 | 4 | 4 | 8 | 8 | 4 | 4 | 4 | 40 |
| Erreicht | | | | | | | | | |
""")

baue_paar(I, SETUP, ORDNER,
          "AP01_LLM_Uebungspruefung_HR_Aufgaben.ipynb",
          "AP01_LLM_Uebungspruefung_HR_Musterloesung.ipynb",
          hilfscode=HILFE,
          platzhalter="**Ihre Antwort / Begründung:**\n\n> [Hier eintragen]")
