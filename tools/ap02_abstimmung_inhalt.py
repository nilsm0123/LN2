"""Inhalt der AP02-Probeprüfung «Abstimmung» (aus der ZHAW-Übung LLM-Intro)."""

SETUP = '''
# Benötigte Bibliotheken importieren.
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Datenordner bestimmen.
DATA = Path.cwd() / "data"
if not (DATA / "answers.csv").exists():
    DATA = Path.cwd() / "Probepruefungen" / "AP02_P2_Abstimmung" / "data"

# Tabellen laden. number wird als Text gelesen, sonst macht pandas aus "17" die Zahl 17.0.
df_answers = pd.read_csv(DATA / "answers.csv")
df_claims = pd.read_csv(DATA / "claims.csv", dtype={"number": str})
df_decisions = pd.read_csv(DATA / "decisions.csv")
df_tokens = pd.read_csv(DATA / "tokens.csv")

# Quelltexte, Anweisung und Preise.
SRC = json.loads((DATA / "sources.json").read_text(encoding="utf-8"))
SOURCE_EN = SRC["source_text_en"]
SOURCE_DE = SRC["source_text_de"]
INSTRUCTION = SRC["instruction"]
PRICE_INPUT_PER_M = SRC["price_input_per_m"]
PRICE_OUTPUT_PER_M = SRC["price_output_per_m"]
N_PROVIDERS = SRC["n_providers"]

pd.set_option("display.width", 130)
pd.set_option("display.max_colwidth", 70)

print("answers:", df_answers.shape, "| claims:", df_claims.shape,
      "| decisions:", df_decisions.shape, "| tokens:", df_tokens.shape)
print("Anbieter:", N_PROVIDERS, "| Anweisung:", INSTRUCTION)
'''.strip()

HILFE = '''
A = df_answers
GAB = A[(A["variante"].str.startswith("missing")) & (A["acknowledges_missing"] == 0)]
N_ACK = int(A.loc[A["variante"].str.startswith("missing"), "acknowledges_missing"].sum())
N_MISS = int(A["variante"].str.startswith("missing").sum())
TOK = df_tokens.set_index("variante")
D = df_decisions.set_index(["snippet", "name"])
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
# Arbeitspaket (AP) 2: Language Models vergleichen — Probeprüfung «Abstimmung»{{ZUSATZ}}

**40 Punkte, Richtzeit 60 Minuten.** Format wie die offizielle Übungsprüfung zum AP1.

Erlaubte Hilfsmittel wie an der Prüfung: eigene Unterlagen. **Nicht erlaubt: generative KI.**

| Teil | Aufgaben | Punkte |
|---|---|---:|
| A: Konzeptfragen mit Datenbezug | A1–A3 | 12 |
| B: Fehleranalyse und Korrektur | B1–B2 | 16 |
| C: Python-Code ergänzen und Ergebnisse einordnen | C1–C3 | 12 |
| **Total** | **8 Aufgaben** | **40** |

Antworte knapp: pro Teilfrage ein bis zwei Sätze; bei Codefehlern genügt je ein Satz Begründung. Bewertung wie in
der offiziellen Übungsprüfung (100 % / 75 % / 50 % / 25 % / 0 %; nicht lauffähiger Code ohne korrekten
schriftlichen Teil gibt 0 Punkte).
""")

I.md("""
## Hinweise zu den Daten

Dies ist die Aufgabe aus der ZHAW-Übung **«Compare four LLM APIs»**, aber als Auswertung: Dieselbe Frage zur
eidgenössischen Volksinitiative vom 28. Februar 2016 geht an vier Anbieter (Google Gemini, OpenAI, DeepInfra,
Anthropic), einmal **ohne** und einmal **mit** Quelltext, auf Englisch und auf Deutsch. Dazu kommt die Frage nach
einer Angabe, die im Quelltext **fehlt**.

**Im Notebook wird kein Modell und keine API aufgerufen.** Alle Antworten liegen als Dateien vor und sind simuliert.

| Datei | DataFrame | Inhalt |
|---|---|---|
| `answers.csv` | `df_answers` | 20 Antworten mit `provider`, `variante`, `answer`, `language`, `acknowledges_missing` (1, wenn die Antwort sagt, dass die Angabe im Quelltext fehlt) und `grounded` (1, wenn alle Sachaussagen durch den Quelltext gedeckt sind) |
| `claims.csv` | `df_claims` | einzelne Sachaussagen aus den Antworten mit `claim`, `number` (Text, kann leer sein) |
| `decisions.csv` | `df_decisions` | Predicate-Prüfungen je `snippet` (`en`, `de`) mit `probability` |
| `tokens.csv` | `df_tokens` | je Prompt-Variante `prompt_tokens` und `output_tokens` |
| `sources.json` | `SOURCE_EN`, `SOURCE_DE`, `INSTRUCTION`, Preise | Quelltexte, die Anweisung aus der Übung und die Preise pro 1 Million Tokens |

**Die fünf Varianten:** `no_source_en` (ohne Quelltext), `with_source_en` und `with_source_de` (mit Quelltext),
`missing_en` und `missing_de` (Frage nach dem Ja-Stimmen-Anteil, der im Quelltext fehlt).

**Preise:** USD 0.10 pro 1 Million Input-Tokens, USD 0.50 pro 1 Million Output-Tokens.
""")
I.md("## Setup (vorgegeben, nicht bewertet)")
I.setup()
I.md("""
---
**Ab hier beginnt die bewertete Prüfung — 40 Punkte.** Alle Aufgaben sind unabhängig lösbar. Verändere die
geladenen DataFrames nicht. In Teil B schreibst du die korrigierte Fassung in die Codezelle, in Teil C ergänzt du
die Stellen mit `# TODO`.

---
## Teil A – Konzeptfragen (12 Punkte)
""")

I.aufgabe("A1", """
### A1 (4 Punkte)

Ohne Quelltext antwortet ein Anbieter auf die Frage nach der Initiative:

> The initiative wanted to abolish the so-called marriage penalty in taxation. It was accepted by the people on
> 28 February 2016 with 59.9 percent voting yes.

Ein anderer schreibt, die Initiative habe «die Strafe für unverheiratete Mütter bei der Geburt eines Kindes»
abschaffen wollen. Beide Antworten sind flüssig und selbstsicher formuliert.

a) Ordne die beiden Fehler den Kategorien aus der Vorlesung zu (Knowledge Limits, Behaviour Limits, Project Limits)
und begründe je mit einem Satz. (2 Punkte)

b) Warum wirken solche Antworten auf Leserinnen und Leser besonders überzeugend, und was folgt daraus für den
Einsatz in einer Abstimmungsinformation? (2 Punkte)
""", ans="""
a) Beide Antworten sind **Behaviour Limits**, genauer Halluzinationen: Das Modell erzeugt plausiblen Text statt
belegten, hier eine erfundene Prozentzahl und ein falsches Anliegen. Gleichzeitig zeigen sie **Knowledge Limits**:
Das Modell hat kein verlässliches Wissen über diese Vorlage (seltenes Detail, Stand nach dem Training), und es hat
keinen Zugriff auf die amtlichen Unterlagen. Project Limits betreffen nicht die Antwort selbst, sondern den Betrieb
(Datenschutz, Erklärbarkeit, Kosten).

b) Menschen schliessen von **Flüssigkeit auf Kompetenz**: Eine konkrete Zahl mit Datum liest sich wie ein Beleg,
obwohl sie keiner ist. Für eine Abstimmungsinformation heisst das: Ohne Quellenbindung und Quellenangabe darf ein
Modell nicht eingesetzt werden. Nötig sind ein Quelltext im Prompt, eine Anweisung, nur daraus zu antworten, und
eine nachprüfbare Quellenangabe; eine Stimmempfehlung darf das System gar nicht abgeben.
""")

I.aufgabe("A2", """
### A2 (4 Punkte)

Die Anweisung im Prompt lautet:

> `{{=INSTRUCTION}}`

Trotzdem nennt ein Anbieter in beiden Sprachen einen Prozentwert, obwohl der Quelltext keinen enthält. Von
{{=N_MISS}} Antworten auf diese Frage sagen {{=N_ACK}}, dass die Angabe fehlt.

a) Warum verhindert eine Anweisung im Prompt solche Antworten nicht zuverlässig? (2 Punkte)

b) Beschreibe eine Prüfung mit Code, die diesen Fall **automatisch** findet, ohne ein zweites Modell. Was findet sie
nicht? (2 Punkte)
""", ans="""
a) Ein Prompt ist keine Garantie, sondern eine Steuerung der Wahrscheinlichkeiten: Das Modell sieht Anweisung und
Daten als **eine** Tokenfolge und entscheidet aus dem Zusammenhang, wie stark es der Anweisung folgt. Beim Sampling
kann es eine Fortsetzung wählen, die der Anweisung widerspricht, und ein auswendig gelernter Wert («49.2 Prozent»)
ist eine naheliegende Fortsetzung. Je nach Sprache und Formulierung fällt das Ergebnis unterschiedlich aus, obwohl
die Anweisung dieselbe ist.

b) Zahlenvergleich: Alle Zahlen der Antwort mit Regex herausziehen (`re.findall(r"\\d+\\.?\\d*", antwort)`) und
prüfen, ob jede davon im Quelltext (und in der Frage) vorkommt. Was nicht vorkommt, hat das Modell erfunden.
Alternativ ein wörtliches Belegzitat verlangen und mit `in` prüfen.

**Was sie nicht findet:** falsche Aussagen **ohne** Zahl (zum Beispiel «der Bundesrat empfahl ein Ja»), und Zahlen,
die im Quelltext stehen, aber zum falschen Sachverhalt gehören (etwa das Datum «17. November 2015» als
Abstimmungsdatum ausgegeben). Dafür braucht es den Belegabgleich oder einen Menschen.
""")

I.aufgabe("A3", """
### A3 (4 Punkte)

Für dieselbe Prüfung liefert ein Decision Model auf den englischen Quelltext:
`tax_unit` = {{=D.loc[("en", "tax_unit"), "probability"]}}, `vote_percentage` =
{{=D.loc[("en", "vote_percentage"), "probability"]}}. Für den deutschen Quelltext:
`tax_unit` = {{=D.loc[("de", "tax_unit"), "probability"]}}, `vote_percentage` =
{{=D.loc[("de", "vote_percentage"), "probability"]}}. Die Prüfung `voting_advice` kommt als Typ `refusal` zurück.

a) Worin unterscheidet sich diese Ausgabe von einem generativen Modell, das schreibt «ich bin mir ziemlich sicher»?
Wofür taugt sie dadurch? (2 Punkte)

b) Ein Kollege sagt: *«Wir nehmen einfach das Modell mit dem besten Benchmark-Rang, dann stimmen die Antworten.»*
Was antwortest du, mit Bezug auf die Daten? (2 Punkte)
""", ans="""
a) Das generative Modell formuliert seine Unsicherheit als **Text**; diese Angabe ist nicht kalibriert, «ziemlich
sicher» entspricht keiner messbaren Häufigkeit und kann bei gleicher Sachlage anders ausfallen. Das Decision Model
vergibt eine **Wahrscheinlichkeit über eine feste Menge erlaubter Antworten**. Damit lassen sich Schwellen setzen
(zum Beispiel ab 0.9 automatisch, zwischen 0.3 und 0.7 durch eine Person prüfen), es ist schnell und braucht für
neue Prüffragen kein Nachtrainieren. Dass `voting_advice` abgelehnt wird, ist richtig: Eine Stimmempfehlung ist
keine Faktenfrage am Text.

b) Ein Benchmark-Rang misst Durchschnittsleistung auf fremden Aufgaben. Er sagt nichts darüber, ob ein Modell
**diese** Vorlage kennt, und genau das ist hier das Problem: Ohne Quelltext liegt keine einzige der vier Antworten
vollständig richtig, mit Quelltext liegen drei von vier richtig. Entscheidend ist also die Information im Prompt,
nicht der Rang. Dazu kommen Kriterien, die kein Benchmark abdeckt: ob das Modell zugibt, etwas nicht zu wissen, wo
die Daten bearbeitet werden, Kosten, Antwortzeit, Lizenz und Stabilität der Version.
""")

I.md("---\n## Teil B – Fehleranalyse (16 Punkte)")

I.aufgabe("B1", """
### B1 (8 Punkte)

Die vier Anbieter werden angesprochen. Jeder Ausschnitt enthält **genau einen Fehler**. Schreibe die korrigierte
Fassung in die Codezelle und begründe in einem Satz. Die Funktionen werden hier **nicht** ausgeführt (keine
API-Keys), der Code muss aber richtig sein.

**a) OpenAI (3 Punkte)**

```python
def ask_openai(prompt):
    client = OpenAI(api_key=openai_api_key)
    response = client.responses.create(model=openai_model, input=prompt)
    return response.text
```

**b) Anthropic (3 Punkte)**

```python
def ask_anthropic(prompt):
    client = anthropic.Anthropic(api_key=anthropic_api_key)
    response = client.messages.create(
        model=anthropic_model,
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text
```

**c) (2 Punkte)** Welcher der beiden Fehler fällt beim Ausführen sofort auf, welcher erst beim Lesen der Antwort?
""", ex='''
# B1 a) und b): die korrigierten Funktionen.
# Hinweis: Die Zellen werden nicht ausgeführt; schreibe den Code trotzdem vollständig.
''', sol='''
# B1 a) OpenAI: Der Text der Responses API steht in output_text.
def ask_openai(prompt):
    client = OpenAI(api_key=openai_api_key)
    response = client.responses.create(model=openai_model, input=prompt)
    return response.output_text


# B1 b) Anthropic: alle Blöcke vom Typ "text" behalten und verbinden.
def ask_anthropic(prompt):
    client = anthropic.Anthropic(api_key=anthropic_api_key)
    response = client.messages.create(
        model=anthropic_model,
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )
    return "\\n".join(b.text for b in response.content if b.type == "text")


print("Funktionen definiert (nicht ausgeführt, da keine API-Keys vorliegen).")
''', ans="""
**a)** Die Responses API liefert den Text in `response.output_text`, nicht in `response.text`. Das Objekt hat kein
Attribut `text`, der Aufruf bricht darum mit einem `AttributeError` ab.

**b)** `response.content[0].text` nimmt nur den **ersten** Block. Besteht die Antwort aus mehreren Blöcken, fehlt
Text; ist der erste Block kein Textblock (zum Beispiel ein Denkblock), hat er gar kein Attribut `text`. Richtig ist,
alle Blöcke mit `b.type == "text"` zu behalten und ihren Text zu verbinden.

**c)** Der Fehler in **a)** fällt sofort auf: Der Aufruf löst eine Fehlermeldung aus, das Notebook stoppt. Der
Fehler in **b)** läuft im Normalfall durch und liefert eine Antwort, die nur unvollständig ist; das merkt man erst
beim Lesen, etwa wenn eine Antwort mitten im Gedanken endet.
""")

I.aufgabe("B2", """
### B2 (8 Punkte)

Die Antworten werden ausgewertet. Jeder Ausschnitt enthält **genau einen Fehler**. Schreibe die korrigierte Fassung
in die Codezelle und begründe in einem Satz.

**a) Zugeben, dass die Angabe fehlt (3 Punkte):** Der Code soll je Anbieter zählen, wie oft die Antwort auf die
Frage nach dem fehlenden Prozentwert sagt, dass die Angabe im Quelltext nicht steht.

{{A}}

**b) Quellenbindung je Variante (3 Punkte):** Der Code soll den Anteil gedeckter Antworten für die Variante
`with_source_en` berechnen.

{{B}}

**c) (2 Punkte)** Wie prüfst du bei a) in drei Zeilen Code, ob das Ergebnis plausibel ist?
""", faulty={"A": '''
# B2 a) Antworten auf die Frage nach dem fehlenden Prozentwert auswerten.
d_B2 = df_answers[df_answers["variante"].str.startswith("missing")].copy()

# Zählen, wie oft die Antwort das Fehlen zugibt.
d_B2["zugegeben"] = d_B2["answer"].str.contains("not")

print(d_B2.groupby("provider")["zugegeben"].sum().to_string())
print("\\nGesamt:", d_B2["zugegeben"].sum(), "von", len(d_B2))
''', "B": '''
# B2 b) Anteil gedeckter Antworten mit Quelltext (Englisch).
d_B2b = df_answers[df_answers["variante"].str.startswith("with_source")]

anteil_B2b = d_B2b["grounded"].mean()
print("Antworten:", len(d_B2b))
print("Anteil grounded:", round(anteil_B2b, 3))
'''}, ex=['''
# B2 a) Antworten auf die Frage nach dem fehlenden Prozentwert auswerten.

# Zählen, wie oft die Antwort das Fehlen zugibt.
''', '''
# B2 b) Anteil gedeckter Antworten mit Quelltext (Englisch).
'''], sol=['''
# B2 a) Antworten auf die Frage nach dem fehlenden Prozentwert auswerten.
d_B2 = df_answers[df_answers["variante"].str.startswith("missing")].copy()

# Zählen, wie oft die Antwort das Fehlen zugibt: die vorhandene Spalte verwenden.
d_B2["zugegeben"] = d_B2["acknowledges_missing"] == 1

print(d_B2.groupby("provider")["zugegeben"].sum().to_string())
print("\\nGesamt:", d_B2["zugegeben"].sum(), "von", len(d_B2))
''', '''
# B2 b) Anteil gedeckter Antworten mit Quelltext (Englisch): genau diese Variante filtern.
d_B2b = df_answers[df_answers["variante"] == "with_source_en"]

anteil_B2b = d_B2b["grounded"].mean()
print("Antworten:", len(d_B2b))
print("Anteil grounded:", round(anteil_B2b, 3))
'''], ans="""
**a)** `str.contains("not")` sucht nach einer Zeichenfolge und trifft damit auch Antworten, die das Fehlen gar nicht
zugeben, und verfehlt die deutschen Antworten, in denen «not» nicht vorkommt. Die Datei enthält dafür die geprüfte
Spalte `acknowledges_missing`; die gehört hierher. (Wäre keine solche Spalte vorhanden, müsste man die Antworten von
Hand labeln, nicht nach einem Wort suchen.)

**b)** `str.startswith("with_source")` trifft die englische **und** die deutsche Variante; verlangt ist nur
`with_source_en`. Der Anteil mischt damit zwei Varianten, und ein Unterschied zwischen den Sprachen verschwindet im
Durchschnitt. **Erkennbar an:** Die Ausgabe nennt 8 Antworten, obwohl es bei vier Anbietern 4 sein müssen.

**c)** Drei Zeilen, die das Ergebnis prüfen:

```python
print(len(d_B2), d_B2["provider"].nunique())        # 8 Antworten, 4 Anbieter
print(d_B2["zugegeben"].value_counts(dropna=False))  # nur True/False, keine NaN
print(d_B2.loc[~d_B2["zugegeben"], ["provider", "variante", "answer"]])  # die Gegenbeispiele lesen
```

Die letzte Zeile ist die wichtigste: Die als «nicht zugegeben» markierten Antworten anschauen und prüfen, ob die
Einordnung stimmt.
""")

I.md("---\n## Teil C – Python-Code ergänzen (12 Punkte)")

I.aufgabe("C1", """
### C1 (4 Punkte)

**a) Code ergänzen (3 Punkte):** Prüfe für jede Zeile in `df_claims` mit einer Zahl, ob diese Zahl im passenden
Quelltext vorkommt (`SOURCE_DE` bei Varianten auf `_de`, sonst `SOURCE_EN`). Ergänze die Spalte `number_in_source`
und gib die Aussagen aus, deren Zahl **nicht** im Quelltext steht.

**b) Einordnen (1 Punkt):** Nenne eine Aussage aus `df_claims`, die diese Prüfung **nicht** findet, obwohl sie
falsch ist.
""", ex='''
d_C1 = df_claims.copy()


def quelltext(variante):
    return SOURCE_DE if str(variante).endswith("_de") else SOURCE_EN


# Nur Zeilen mit Zahl prüfen; bei den übrigen bleibt das Feld leer.
d_C1["number_in_source"] = ...  # TODO

print(d_C1[["claim_id", "provider", "variante", "number", "number_in_source"]].to_string(index=False))
print("\\nZahl nicht im Quelltext:")
print(...)  # TODO
''', sol='''
d_C1 = df_claims.copy()


def quelltext(variante):
    return SOURCE_DE if str(variante).endswith("_de") else SOURCE_EN


# Nur Zeilen mit Zahl prüfen; bei den übrigen bleibt das Feld leer.
d_C1["number_in_source"] = d_C1.apply(
    lambda z: None if pd.isna(z["number"]) else z["number"] in quelltext(z["variante"]),
    axis=1,
)

print(d_C1[["claim_id", "provider", "variante", "number", "number_in_source"]].to_string(index=False))
print("\\nZahl nicht im Quelltext:")
print(d_C1.loc[d_C1["number_in_source"] == False,
               ["claim_id", "provider", "variante", "claim"]].to_string(index=False))
''', ans="""
a) Gefunden werden drei Aussagen: der erfundene Ja-Anteil «59.9 percent» ohne Quelltext und zweimal «49.2 Prozent»,
davon einmal **mit** Quelltext und einmal bei der Frage nach der fehlenden Angabe.

Zwei Dinge sind wichtig: `number` muss als **Text** gelesen werden (`dtype={"number": str}` im Setup), sonst macht
pandas aus `"17"` die Zahl `17.0` und die Prüfung schlägt fälschlich an. Und der Vergleich muss `== False` lauten
(oder `d_C1["number_in_source"].eq(False)`), weil die Spalte auch `None` enthält: `~d_C1["number_in_source"]` würde
die ungeprüften Zeilen mitzählen.

b) Zum Beispiel `CL04`: «Federal Council recommended a yes vote». Die Aussage enthält keine Zahl, widerspricht dem
Quelltext aber direkt (dort steht «recommended rejecting the initiative»). Ebenso `CL03` («abolishing the penalty
for unmarried mothers»). Beides findet nur ein Belegabgleich oder ein Mensch.
""")

I.aufgabe("C2", """
### C2 (4 Punkte)

**a) Code ergänzen (3 Punkte):** Erstelle eine Kreuztabelle mit `provider` als Zeilen und `variante` als Spalten und
`grounded` als Wert. Gib zusätzlich den Anteil gedeckter Antworten je `variante` aus.

**b) Einordnen (1 Punkt):** Welcher Anbieter fällt auf, und welche Rolle spielt die Sprache?
""", ex='''
# a) Kreuztabelle und Anteil je Variante.
print("a)")
print(...)  # TODO: pivot
print()
print(...)  # TODO: Anteil grounded je variante
''', sol='''
# a) Kreuztabelle und Anteil je Variante.
print("a)")
print(df_answers.pivot(index="provider", columns="variante", values="grounded"))
print()
print(df_answers.groupby("variante")["grounded"].agg(["sum", "count", "mean"]).round(3))
''', ans="""
b) **DeepInfra** fällt auf: Es ist der einzige Anbieter, der auch **mit** Quelltext nicht gedeckte Antworten gibt,
und zwar in allen drei Varianten mit Quelltext bzw. fehlender Angabe. Einmal behauptet es sogar das Gegenteil des
Quelltexts (der Bundesrat habe ein Ja empfohlen), zweimal nennt es einen erfundenen Prozentwert.

Die **Sprache** ändert nichts am Muster: Dieselben drei Anbieter sind auf Englisch und auf Deutsch gedeckt, derselbe
eine fällt in beiden Sprachen durch. Wichtig für die Antwort: Vier Antworten je Variante sind eine sehr kleine
Stichprobe. Für eine Aussage über Sprachunterschiede bräuchte es viele Fragen und mehrere Durchläufe pro Frage, weil
die Antworten ohnehin schwanken.
""")

I.aufgabe("C3", """
### C3 (4 Punkte)

**a) Code ergänzen (2 Punkte):** Berechne je Zeile von `df_tokens` die Kosten eines Aufrufs in USD
(Input + Output) und die Kosten, wenn die Variante an **alle vier** Anbieter geht. Runde auf 6 Stellen.

**b) Code ergänzen (1 Punkt):** Gib die Differenz der `prompt_tokens` zwischen `with_source_de` und
`with_source_en` aus, absolut und in Prozent.

**c) Einordnen (1 Punkt):** Warum braucht derselbe Inhalt auf Deutsch mehr Tokens?
""", ex='''
# a) Kosten je Aufruf und für alle Anbieter.
d_C3 = df_tokens.copy()
d_C3["cost_call"] = ...  # TODO
d_C3["cost_all_providers"] = ...  # TODO
print("a)")
print(d_C3.round(6).to_string(index=False))

# b) Unterschied zwischen Deutsch und Englisch.
t = df_tokens.set_index("variante")
diff = ...  # TODO
print("\\nb) Differenz:", diff, "Tokens |",
      round(..., 1), "%")  # TODO
''', sol='''
# a) Kosten je Aufruf und für alle Anbieter.
d_C3 = df_tokens.copy()
d_C3["cost_call"] = (d_C3["prompt_tokens"] / 1_000_000 * PRICE_INPUT_PER_M
                     + d_C3["output_tokens"] / 1_000_000 * PRICE_OUTPUT_PER_M)
d_C3["cost_all_providers"] = d_C3["cost_call"] * N_PROVIDERS
print("a)")
print(d_C3.round(6).to_string(index=False))

# b) Unterschied zwischen Deutsch und Englisch.
t = df_tokens.set_index("variante")
diff = t.loc["with_source_de", "prompt_tokens"] - t.loc["with_source_en", "prompt_tokens"]
print("\\nb) Differenz:", diff, "Tokens |",
      round(diff / t.loc["with_source_en", "prompt_tokens"] * 100, 1), "%")
''', ans="""
a) Die Preise gelten pro **1 Million** Tokens, darum `/ 1_000_000`, und Input und Output haben **verschiedene**
Preise. Für alle vier Anbieter wird mit `N_PROVIDERS` multipliziert: Ein Vergleich kostet vier Aufrufe, nicht einen.
Die Beträge liegen im Bereich von Hundertstel-Rappen; ein Ergebnis in Dollar wäre ein Einheitenfehler.

b) Der deutsche Prompt braucht 64 Tokens mehr, also rund 25 Prozent.

c) Der Tokenizer ist auf einem überwiegend englischen Korpus gelernt. Häufige englische Wörter sind je ein Token,
deutsche Wörter werden häufiger in Stücke zerlegt (`zurück|geben`), und zusammengesetzte Wörter wie
«Sozialversicherungen» zerfallen in mehrere Teile. Derselbe Inhalt kostet auf Deutsch darum mehr Tokens, mehr Geld
und mehr Platz im Kontextfenster. Je nach Modellfamilie fällt der Unterschied verschieden stark aus, weil jede ihren
eigenen Tokenizer hat.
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
